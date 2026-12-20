import gc
import logging

from model import CausalDiffusion
from utils.dataset import cycle, LatentLMDBDataset
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
import numpy as np
import torch
import wandb
import time
import os
import math
from einops import rearrange
from utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from pipeline import (
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
)

class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        self.model = CausalDiffusion(config, device=self.device)
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        dataset = LatentLMDBDataset(config.data_path, max_pair=int(1e8))
       
        self.dataset = dataset
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8)

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
                fixed = {}
                for k, v in state_dict.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            elif "generator_ema" in state_dict:
                gen_sd = state_dict["generator_ema"]
                fixed = {}
                for k, v in gen_sd.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            self.model.generator.load_state_dict(state_dict, strict=True)

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm = 10.0
        self.previous_time = None
        self.delta_mean = None
        self.rtf_ema_ratio = getattr(self.config, "rtf_ema_ratio", 0.9) 
        self.eval_interval = getattr(self.config, "eval_interval", 0)      # 0 => disable
        self.eval_frames = getattr(self.config, "eval_num_output_frames", 21)
        self.eval_init = getattr(self.config, "eval_num_init_frames", 3)
        self.rtf_single_gpu_batch = getattr(self.config, "rtf_single_gpu_batch", 1)
        self.given_first_chunk = getattr(self.config, "given_first_chunk", True)
        # eval prompts (training-time visualization)
        self.eval_prompt_path = getattr(self.config, "eval_prompt_path", "prompts/demos.txt")
        self.eval_num_prompts = getattr(self.config, "eval_num_prompts", 8)
        self.eval_fps = getattr(self.config, "eval_fps", 16)
        self.eval_seed = getattr(self.config, "eval_seed", 42)
        self.eval_prompts = None
        if self.eval_interval:
            self.pipeline = CausalDiffusionInferencePipeline(config, device=self.device)
            self.pipeline.generator = self.model.generator
            self.pipeline.text_encoder = self.model.text_encoder
            # share VAE with the trainer model to save memory and ensure it is on the right device
            self.pipeline.vae = self.model.vae
            # load eval prompts (one prompt per line)
            if os.path.isfile(self.eval_prompt_path):
                with open(self.eval_prompt_path, encoding="utf-8") as f:
                    all_prompts = [line.rstrip() for line in f if line.strip()]
                self.eval_prompts = all_prompts[: self.eval_num_prompts]
                if self.is_main_process:
                    print(f"[Eval] Loaded {len(self.eval_prompts)} prompts from {self.eval_prompt_path}")
            else:
                if self.is_main_process:
                    print(f"[Eval] Prompt file not found: {self.eval_prompt_path}, eval disabled.")
                self.eval_interval = 0

    @torch.no_grad()
    def evaluate(self):
        """训练时 eval：每张卡推理 1 条 prompt，gather 到主进程后写入 wandb。
        默认期望 world_size >= eval_num_prompts(=8)，每个 rank 处理一条。
        若 world_size 小于 prompt 数量，超出的 prompt 会被忽略。
        """
        if not self.eval_interval or self.eval_prompts is None:
            return

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        num_prompts = min(len(self.eval_prompts), world_size)

        if self.is_main_process:
            print(f"[Eval] Step {self.step}: generating {num_prompts} videos across {world_size} GPUs")

        # 切到 eval 模式
        self.model.generator.eval()
        if hasattr(self.model, "text_encoder"):
            self.model.text_encoder.eval()

        # 当前 rank 处理的 prompt（rank >= num_prompts 时不参与，但仍需要参与 gather）
        my_prompt = self.eval_prompts[rank] if rank < num_prompts else self.eval_prompts[0]

        # 构造 noise（与训练时 image_or_video_shape 一致，但 batch=1）
        shape = list(self.config.image_or_video_shape)
        shape[0] = 1
        gen = torch.Generator(device=self.device).manual_seed(self.eval_seed + rank)
        noise = torch.randn(shape, device=self.device, dtype=self.dtype, generator=gen)

        # 推理
        try:
            video, _ = self.pipeline.inference(
                noise=noise,
                text_prompts=[my_prompt],
                return_latents=True,
                initial_latent=None,
            )
            # video: [1, T, C, H, W] in [0, 1]，保留在 GPU 上以便 NCCL all_gather
            video = video[0].float().clamp(0, 1)
            # 清理 VAE cache
            try:
                self.pipeline.vae.model.clear_cache()
            except Exception:
                pass
        except Exception as e:
            print(f"[Eval][Rank {rank}] inference failed: {e}")
            video = torch.zeros(1, 3, 64, 64, device=self.device)

        # 转成 uint8 (T, C, H, W)，wandb.Video 期望该格式
        # NCCL 后端要求集合通信的张量在 GPU 上，因此先在 GPU 上聚合再搬到 CPU
        video_uint8 = (video * 255.0).to(torch.uint8).contiguous()

        # 优化：只把数据 gather 到 rank 0，避免在每个 rank 上分配 world_size 份 buffer
        # （相比 all_gather，可显著减少非主进程的显存与跨节点带宽消耗）
        if dist.is_initialized() and world_size > 1:
            if self.is_main_process:
                gathered = [torch.empty_like(video_uint8) for _ in range(world_size)]
                dist.gather(video_uint8, gather_list=gathered, dst=0)
            else:
                # 非主进程不分配接收 buffer，仅发送
                dist.gather(video_uint8, gather_list=None, dst=0)
                gathered = None
        else:
            gathered = [video_uint8]

        # 主进程写入 wandb
        # 注意：wandb.Video 直接接收 numpy 时需要 moviepy；这里改为先用 torchvision 写本地 mp4，
        # 再以文件路径上传，避免额外依赖。
        if self.is_main_process and not self.disable_wandb:
            from torchvision.io import write_video
            eval_video_dir = os.path.join(self.output_path, "eval_videos", f"step_{self.step:07d}")
            os.makedirs(eval_video_dir, exist_ok=True)

            log_dict = {}
            for i in range(num_prompts):
                vid = gathered[i].cpu()  # (T, C, H, W) uint8
                # write_video 期望 (T, H, W, C) uint8
                vid_thwc = vid.permute(0, 2, 3, 1).contiguous()
                caption = self.eval_prompts[i]
                short_caption = caption[:200]
                video_path = os.path.join(eval_video_dir, f"video_{i:02d}.mp4")
                try:
                    write_video(video_path, vid_thwc, fps=self.eval_fps)
                    log_dict[f"eval/video_{i:02d}"] = wandb.Video(
                        video_path, fps=self.eval_fps, format="mp4", caption=short_caption
                    )
                except Exception as e:
                    print(f"[Eval] failed to write/log video {i}: {e}")
            if log_dict:
                wandb.log(log_dict, step=self.step)
                print(f"[Eval] Step {self.step}: logged {len(log_dict)} videos to wandb (saved to {eval_video_dir})")

        # 切回训练模式
        self.model.generator.train()
        torch.cuda.empty_cache()
        barrier()
            
    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)

        if self.config.ema_start_step < self.step:
            state_dict = {
                "generator": generator_state_dict,
                "generator_ema": self.generator_ema.full_state_dict(self.model.generator),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
            }

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def train_one_step(self, batch):
        self.log_iters = 1

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if not self.config.load_raw_video:  # precomputed latent
            clean_latent = batch["clean_latent"].to(
                device=self.device, dtype=self.dtype)
        else:  # encode raw video to latent
            frames = batch["frames"].to(
                device=self.device, dtype=self.dtype)
           
            with torch.no_grad():
                clean_latent = self.model.vae.encode_to_latent(
                    frames).to(device=self.device, dtype=self.dtype)
        image_latent = clean_latent[:, 0:1, ]

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts) 
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

        # Step 3: Train the generator
        generator_loss, log_dict = self.model.generator_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent
        )
        self.generator_optimizer.zero_grad()
        generator_loss.backward()
        generator_grad_norm = self.model.generator.clip_grad_norm_(
            self.max_grad_norm)
        self.generator_optimizer.step()

        # Increment the step since we finished gradient update
        self.step += 1

        wandb_loss_dict = {
            "generator_loss": generator_loss.item(),
            "generator_grad_norm": generator_grad_norm.item(),
        }

        # Step 4: Logging
        if self.is_main_process:
            if not self.disable_wandb:
                wandb.log(wandb_loss_dict, step=self.step)

        if self.step % self.config.gc_interval == 0:
            if dist.get_rank() == 0:
                logging.info("DistGarbageCollector: Running GC.")
            gc.collect()


    def train(self):

        while True:
            batch = next(self.dataloader)
            self.train_one_step(batch)
                
            if (not self.config.no_save) and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            if self.eval_interval and self.step % self.eval_interval == 0:
                torch.cuda.empty_cache()
                self.evaluate()
                torch.cuda.empty_cache()

            barrier()
            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time
