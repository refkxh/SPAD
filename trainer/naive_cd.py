import gc
import logging
from utils.dataset import cycle
from utils.dataset import LatentLMDBDataset
from utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import (
    set_seed,
    merge_dict_list
)
import torch.distributed as dist
from omegaconf import OmegaConf
import torch
import wandb
import time
import os
from model import NaiveConsistency
from pipeline import CausalInferencePipeline
from utils.wan_wrapper import WanVAEWrapper



class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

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
        self.model = NaiveConsistency(config, device=self.device)

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=True
        )
        
        self.model.generator_ema = fsdp_wrap(
            self.model.generator_ema,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=True
        )

        self.model.teacher = fsdp_wrap(
            self.model.teacher,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            cpu_offload=True
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=True
        )

        
        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
 
        dataset = LatentLMDBDataset(
            config.data_path, max_pair=int(1e8))
        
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
        # 7. Load the causal diffusion model as the teacher model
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
                
                
            self.model.generator.load_state_dict(
                state_dict, strict=True
            )
            self.model.teacher.load_state_dict(
                state_dict, strict=True
            )

        #############################################################################################################
        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

        ##############################################################################################################
        # 8. (Optional) Setup training-time validation / video sampling
        # 复用 diffusion trainer 的 evaluate() 流程：每 eval_interval 步推理 eval_num_prompts 条
        # prompt 并写入 wandb。CD 模型使用少步 (denoising_step_list) 推理 + EMA 权重。
        self.eval_interval = getattr(self.config, "eval_interval", 0)  # 0 => disable
        self.eval_prompt_path = getattr(self.config, "eval_prompt_path", "prompts/demos.txt")
        self.eval_num_prompts = getattr(self.config, "eval_num_prompts", 8)
        self.eval_fps = getattr(self.config, "eval_fps", 16)
        self.eval_seed = getattr(self.config, "eval_seed", 42)
        self.eval_prompts = None
        self.eval_pipeline = None
        self.eval_vae = None
        if self.eval_interval:
            # CD 推理需要少步 schedule（denoising_step_list），且使用 EMA 权重的 generator。
            # 这里使用一个独立的、未被 FSDP 包裹的 WanVAEWrapper 来做 latent->pixel 解码。
            self.eval_vae = WanVAEWrapper().to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32
            )
            self.eval_vae.requires_grad_(False)
            # 与 diffusion trainer 一致：先用 config 让 pipeline 自行创建一个临时 generator
            # （仅用于读取 scheduler / local_attn_size 等元信息），随后覆盖为 FSDP-wrapped
            # 的 self.model.generator_ema 来真正承担推理计算。这样可以避免在 __init__ 阶段
            # 直接对 FSDP-wrapped 模块做 .model.xxx 属性访问。
            self.eval_pipeline = CausalInferencePipeline(
                config,
                device=self.device,
                vae=self.eval_vae,
            )
            # 释放 pipeline 内部刚刚创建的临时 generator/text_encoder，改用 trainer 中已存在的
            # FSDP-wrapped 版本（推理时使用 EMA 权重）。
            del self.eval_pipeline.generator
            del self.eval_pipeline.text_encoder
            self.eval_pipeline.generator = self.model.generator_ema
            self.eval_pipeline.text_encoder = self.model.text_encoder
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

        与 diffusion trainer 的差异：
          1. 这里用的是 CausalInferencePipeline（少步推理），对应 CD 模型；
          2. 推理使用 EMA 权重的 generator（self.model.generator_ema），
             其权重在每次 generator_loss 中通过 ema_model.copy_to(...) 同步。
        """
        if not self.eval_interval or self.eval_prompts is None:
            return

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        num_prompts = min(len(self.eval_prompts), world_size)

        if self.is_main_process:
            print(f"[Eval] Step {self.step}: generating {num_prompts} videos across {world_size} GPUs")

        # 在评估前把训练 EMA 权重同步到 self.model.generator_ema（也是 pipeline 使用的 generator）。
        # 这一步在每次 generator_loss 中也会做一次，但训练循环最后一次 forward 之后到 evaluate
        # 之间 generator 已被更新，因此这里再显式 copy 一次以保证 eval 使用的是最新 EMA。
        if self.generator_ema is not None:
            self.generator_ema.copy_to(self.model.generator_ema)

        # 切到 eval 模式
        self.model.generator_ema.eval()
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
            video, _ = self.eval_pipeline.inference(
                noise=noise,
                text_prompts=[my_prompt],
                return_latents=True,
                initial_latent=None,
            )
            # video: [1, T, C, H, W] in [0, 1]，保留在 GPU 上以便 NCCL all_gather
            video = video[0].float().clamp(0, 1)
            # 清理 VAE cache
            try:
                self.eval_vae.model.clear_cache()
            except Exception:
                pass
        except Exception as e:
            print(f"[Eval][Rank {rank}] inference failed: {e}")
            video = torch.zeros(1, 3, 64, 64, device=self.device)

        # 转成 uint8 (T, C, H, W)，wandb.Video 期望该格式
        # NCCL 后端要求 all_gather 的张量在 GPU 上，因此先在 GPU 上聚合再搬到 CPU
        video_uint8 = (video * 255.0).to(torch.uint8).contiguous()

        # 各 rank 形状一致，直接 all_gather（在 GPU 上完成）
        gathered = None
        if dist.is_initialized() and world_size > 1:
            gathered_list = [torch.zeros_like(video_uint8) for _ in range(world_size)]
            dist.all_gather(gathered_list, video_uint8)
            gathered = gathered_list
        else:
            gathered = [video_uint8]

        # 主进程写入 wandb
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
        self.model.generator_ema.train()
        torch.cuda.empty_cache()
        barrier()

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)

        if self.config.ema_start_step < self.step:
            state_dict = {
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

            
    def fwdbwd_one_step(self, batch, clean_latent=None):
        self.model.eval()

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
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

        # Step 3: Store gradients for the generator (if training the generator)
        generator_loss, generator_log_dict = self.model.generator_loss(
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            ema_model = self.generator_ema
        )
        generator_loss.backward()
        generator_grad_norm = self.model.generator.clip_grad_norm_(
            self.max_grad_norm_generator)

        generator_log_dict.update({"generator_loss": generator_loss,
                                    "generator_grad_norm": generator_grad_norm})

        return generator_log_dict
        

   

    def train(self):
        start_step = self.step

        while True:

            self.generator_optimizer.zero_grad(set_to_none=True)

            batch = next(self.dataloader)
            generator_log_dict = self.fwdbwd_one_step(batch, clean_latent=batch["clean_latent"])
            

            self.generator_optimizer.step()
            if self.generator_ema is not None:
                self.generator_ema.update(self.model.generator)
            
              

            # Increment the step since we finished gradient update
            self.step += 1

           
            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Validation: 周期性地用 EMA generator 做少步推理并写入 wandb
            if self.eval_interval and self.step % self.eval_interval == 0:
                torch.cuda.empty_cache()
                self.evaluate()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                wandb_loss_dict = {}
                wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item()
                        }
                    )

              

                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time
