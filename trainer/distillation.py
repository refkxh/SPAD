import gc
import logging
from utils.dataset import cycle
from utils.dataset import TextDataset
from utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from omegaconf import OmegaConf
from model import DMD
from pipeline import CausalInferencePipeline
import torch
import wandb
import time
import os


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
        if config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        # ----------------------------------------------------------------
        # ConfHead lives OUTSIDE FSDP (S3+ adaptive-denoising fix).
        # Reason: ConfHead is tiny (~37k params); under `size`-based wrap
        # (min_num_params=5e7) it gets absorbed into the root FSDP unit.
        # Combined with `WanDiffusionWrapper.forward` invoking ConfHead
        # under `torch.enable_grad()` *inside* an outer `torch.no_grad()`
        # context (the trajectory inner loop), FSDP's backward reduce-
        # scatter hooks never fire for ConfHead's flat slice, so its
        # `.grad` stays `None` even though the autograd graph is intact.
        # The cleanest fix is to keep ConfHead as a plain nn.Module on
        # each rank: full replicas (not sharded), grads accumulated by
        # vanilla autograd, then manually all-reduced before optimizer
        # step. EMA, eval, save/load all transparently follow because
        # we monkey-patch ConfHead back onto `generator.module.conf_head`
        # *after* FSDP wrap, so `WanDiffusionWrapper.forward(...)`'s
        # `self.conf_head(...)` call still resolves correctly.
        # ----------------------------------------------------------------
        self.conf_head = None
        if getattr(self.model.generator, "conf_head", None) is not None:
            self.conf_head = self.model.generator.conf_head
            # Detach from the wrapper's submodule registry so FSDP does
            # not see / shard its parameters during wrap.
            del self.model.generator.conf_head
            # Move to current device with the same dtype the rest of the
            # generator backbone will use (mixed_precision uses bf16 cast
            # inside FSDP, but ConfHead lives outside — keep it in fp32
            # for stable optimizer steps; the wrapper casts inputs as
            # needed inside ConfHead.forward already).
            self.conf_head = self.conf_head.to(device=self.device, dtype=torch.float32)
            self.conf_head.requires_grad_(True)

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=False
        )

        # Re-attach ConfHead onto the unwrapped inner module so that
        # `WanDiffusionWrapper.forward(...)` (called inside FSDP's forward
        # stack) can still find `self.conf_head`. After FSDP wrap, the
        # original wrapper is at `self.model.generator.module`.
        if self.conf_head is not None:
            self.model.generator.module.conf_head = self.conf_head
            # `enable_conf_head` flag (read in wrapper.forward) is still
            # True from before wrap; nothing else to flip.

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        # Generator optimizer: split parameters into two groups so that the
        # tiny ConfHead MLP (when present) can use a much larger learning rate
        # than the main transformer backbone. ConfHead is parameter-light and
        # operates in a different optimization regime: under the tight DMD
        # budget (~1000 steps before dynamics degrade) it cannot escape its
        # init-trick bias under the backbone lr. We therefore multiply its lr
        # by `conf_loss.conf_head_lr_mult` (default 1.0 = no change) and
        # disable weight_decay so AdamW does not pull its bias back toward 0.
        #
        # NOTE (S3 fix): ConfHead now lives OUTSIDE FSDP (see comment above
        # at the wrap site). So `self.model.generator.named_parameters()`
        # no longer enumerates ConfHead params after wrap; we must pull
        # them from `self.conf_head` directly. The split here is a pure
        # source-of-truth change; behaviour-wise it is identical when
        # ConfHead is disabled (self.conf_head is None).
        #
        # NOTE (S4-β v2.2): ConfHead now receives gradients on EVERY outer
        # step (generator step + critic step both backward into ConfHead via
        # `_conf_loss_critic`). Effective grad frequency rises from
        # `1 / dfake_gen_update_ratio` (pre-v2.2) to `1.0` (every step).
        # The recommended yaml value of `conf_head_lr_mult` is therefore
        # roughly the v2.1 value divided by `dfake_gen_update_ratio` to keep
        # the per-outer-iter integrated update of ConfHead approximately
        # unchanged. See the conf_head_lr_mult comment block in
        # `causal_forcing_dmd_framewise_tempprune_mergeddata_conforc_lr1e-4.yaml`.
        conf_loss_cfg = getattr(config, "conf_loss", None)
        conf_head_lr_mult = float(getattr(conf_loss_cfg, "conf_head_lr_mult", 1.0)) if conf_loss_cfg is not None else 1.0

        # ----------------------------------------------------------------
        # S4-β v2.3 FIX (bug found 2026-07-15): ConfHead now has its OWN
        # dedicated optimizer (`self.conf_optimizer`) instead of being a
        # second param-group on `generator_optimizer`.
        #
        # Why: `generator_optimizer` is ONLY `.step()`-ed on generator iters.
        # On critic iters the code does `_conf_loss_critic.backward()`
        # (accumulating ConfHead grads) but then only calls
        # `critic_optimizer.step()` (fake_score only), so the critic-step
        # ConfHead grads were NEVER applied — and got wiped by the next
        # generator step's `generator_optimizer.zero_grad`. Net effect: the
        # "train ConfHead on the critic step too" (v2.2) intent was a no-op.
        # A dedicated optimizer lets us `.step()` ConfHead on BOTH the
        # generator and critic iterations (mirrors the correct
        # `long_video/trainer/distillation.py`).
        #
        # Switch: `conf_loss.train_conf_on_critic` (default True = fixed
        # behavior). Set False to revert to the old behavior where ConfHead
        # is updated on the generator step ONLY.
        # ----------------------------------------------------------------
        self.train_conf_on_critic = bool(
            getattr(conf_loss_cfg, "train_conf_on_critic", True)
        ) if conf_loss_cfg is not None else True

        # Backbone group only — ConfHead params are excluded (by id) and
        # optimised separately by `self.conf_optimizer` below. Exclusion is
        # required because ConfHead is monkey-patched back onto
        # `generator.module.conf_head` after FSDP wrap, so
        # `self.model.generator.named_parameters()` recurses into it and
        # would otherwise double-list its params.
        conf_head_params = []
        if self.conf_head is not None:
            conf_head_params = [p for p in self.conf_head.parameters() if p.requires_grad]
        conf_head_param_ids = {id(p) for p in conf_head_params}
        backbone_params = []
        for name, param in self.model.generator.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in conf_head_param_ids:
                continue
            backbone_params.append(param)
        self.generator_optimizer = torch.optim.AdamW(
            backbone_params,
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Dedicated ConfHead optimizer: separate lr (× conf_head_lr_mult) and
        # no weight_decay (so AdamW does not pull the init-trick bias back
        # toward 0). None when ConfHead is disabled / has no trainable params.
        self.conf_optimizer = None
        if len(conf_head_params) > 0:
            self.conf_optimizer = torch.optim.AdamW(
                conf_head_params,
                lr=config.lr * conf_head_lr_mult,
                betas=(config.beta1, config.beta2),
                weight_decay=0.0,
            )

        # Step 3: Initialize the dataloader
        dataset = TextDataset(config.data_path)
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
        # When False, the ConfHead is excluded from the EMA shadow and the
        # live ConfHead is used at eval/inference instead. Recommended when
        # ConfHead is trained from scratch with a large lr multiplier, where
        # the slow backbone-shared EMA decay badly lags the fast-moving head.
        self.ema_conf_head = bool(getattr(config, "ema_conf_head", True))
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight} (ema_conf_head={self.ema_conf_head})")
            self.generator_ema = EMA_FSDP(
                self.model.generator, decay=ema_weight,
                ema_conf_head=self.ema_conf_head,
            )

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
            # Adaptive denoising: when enabled, the generator wrapper has an
            # extra `conf_head.*` sub-module that does NOT exist in the CD-stage
            # ckpt. Use strict=False so missing conf_head params fall back to
            # their init-trick values (sigmoid bias ≈ 0.25). Unexpected keys
            # would still indicate a real mismatch and should be surfaced.
            adaptive_cfg = getattr(config, "adaptive_denoising", None)
            adaptive_enabled = bool(getattr(adaptive_cfg, "enabled", False)) if adaptive_cfg is not None else False
            load_strict = not adaptive_enabled
            missing_keys, unexpected_keys = self.model.generator.load_state_dict(
                state_dict, strict=load_strict
            )
            if not load_strict:
                # Filter to what's actually expected to be missing (conf_head.*).
                conf_missing = [k for k in missing_keys if "conf_head" in k]
                other_missing = [k for k in missing_keys if "conf_head" not in k]
                if self.is_main_process:
                    if conf_missing:
                        print(f"[ckpt] {len(conf_missing)} conf_head params absent in ckpt → using init-trick defaults.")
                    if other_missing:
                        print(f"[ckpt][WARN] unexpected missing keys (non-conf_head): {other_missing[:8]}{'...' if len(other_missing) > 8 else ''}")
                    if unexpected_keys:
                        print(f"[ckpt][WARN] unexpected keys in ckpt: {unexpected_keys[:8]}{'...' if len(unexpected_keys) > 8 else ''}")

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

        ##############################################################################################################
        # 8. (Optional) Setup training-time validation / video sampling
        # 与 ar_diffusion / causal_cd 训练流程保持一致：每 eval_interval 步推理 eval_num_prompts
        # 条 prompt 并写入 wandb。DMD 是少步模型（依赖 denoising_step_list），所以使用
        # CausalInferencePipeline。pipeline 持有的 generator 引用就是 self.model.generator —
        # `evaluate()` 在调用前会临时把 EMA shadow swap 到 live generator，推理后还原（具体
        # 实现见 evaluate() 内的 try/finally 块），从而与离线 `--use_ema` 推理结果对齐。
        self.eval_interval = getattr(self.config, "eval_interval", 0)  # 0 => disable
        self.eval_prompt_path = getattr(self.config, "eval_prompt_path", "prompts/demos.txt")
        self.eval_num_prompts = getattr(self.config, "eval_num_prompts", 8)
        self.eval_fps = getattr(self.config, "eval_fps", 16)
        self.eval_seed = getattr(self.config, "eval_seed", 42)
        self.eval_prompts = None
        self.eval_pipeline = None
        if self.eval_interval:
            # 构造 pipeline；vae 复用 self.model.vae（DMD 模型自带 vae，且若 no_visualize=False
            # 已搬到正确设备和 dtype 上）。__init__ 阶段 pipeline 会自行创建一个临时 generator/
            # text_encoder 以读取 scheduler 等元信息，随后用 trainer 中已 fsdp_wrap 的版本覆盖。
            self.eval_pipeline = CausalInferencePipeline(
                config,
                device=self.device,
                vae=self.model.vae,
            )
            del self.eval_pipeline.generator
            del self.eval_pipeline.text_encoder
            self.eval_pipeline.generator = self.model.generator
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
    def _run_eval_inference(self, tag: str, num_prompts: int, world_size: int, rank: int):
        """执行一次推理 + all_gather + wandb log，使用 generator 当前 live 权重。

        调用方负责在调用前后做权重 swap（EMA / live）。`tag` 用作 wandb key 前缀和
        本地保存子目录后缀，必须在 ``{"live", "ema"}`` 之中（也允许其它值，仅作为标签）。

        - 各 rank 跑一条 prompt（rank >= num_prompts 的 rank 跑 prompts[0] 占位，仍参与 gather）
        - 使用相同的 ``self.eval_seed + rank`` 构造 noise，使得 live / ema 两次推理结果
          可在像素级对齐，便于直接比较。
        """
        # 当前 rank 处理的 prompt（rank >= num_prompts 时不参与，但仍需要参与 gather）
        my_prompt = self.eval_prompts[rank] if rank < num_prompts else self.eval_prompts[0]

        # 构造 noise（与训练时 image_or_video_shape 一致，但 batch=1）。注意：seed 仅依赖
        # rank 与 self.eval_seed，不依赖 tag —— 这样 live / ema 两次推理使用相同 noise，
        # 像素级可比。
        shape = list(self.config.image_or_video_shape)
        shape[0] = 1
        gen = torch.Generator(device=self.device).manual_seed(self.eval_seed + rank)
        noise = torch.randn(shape, device=self.device, dtype=self.dtype, generator=gen)

        # ----- 关键 1：强制 fixed-schedule 推理（关闭 use_conf_exit） -----
        # `eval_pipeline` 若 `use_conf_exit=True`，会在不同 rank 上跑出不同
        # 步数的 inner loop（每 rank prompt → ConfHead 输出 c 不同 →
        # snap-floor 决策不同 → `_block_nfe` 不同 → 各 rank 调用 generator
        # forward 的次数不同 → FSDP forward 触发的 NCCL collective 数量不
        # 一致 → collective 顺序错位 → NCCL timeout）。
        # 修复：evaluate 时把 pipeline 的 use_conf_exit 临时置 False，走
        # fixed-schedule（每 block 严格 4 步，与 denoising_step_list 等长），
        # 所有 rank 的 inner-loop 步数完全一致，FSDP 正常 forward 的 collective
        # 自然对齐。training-time eval 的目的是看视频质量趋势，不是验证
        # conf-snap 推理路径，所以这个折中是安全的；离线推理（inference.py）
        # 仍走完整的 conf-driven 路径。
        #
        # ----- 关键 2：绝不要用 FSDP.summon_full_params 包裹推理 forward -----
        # 旧实现把 inference 包在 `summon_full_params` 里（为规避上面那种
        # collective 错位）。但在 `use_orig_params=True` 下，于 summon 上下文
        # 内跑完整 inference forward，退出时会把 generator 的 orig-param 视图
        # 与 FSDP FlatParameter **解绑**：此后每次 optimizer.step() 写到的是
        # 脱离 FlatParameter 的副本，而前向/保存读的 FlatParameter 永不更新
        # → 第一次 eval 之后训练静默冻结（在 OPSD trainer 实测确认；writeback=
        # True 也修不好）。正确做法（与 trainer/diffusion.py、trainer/naive_cd.py
        # 一致）是直接调 `eval_pipeline.inference()` 走 FSDP 正常 forward：它逐
        # FSDP 单元 all-gather + 退出时自动 reshard，设计上可反复调用且不干扰
        # 训练。collective 对齐已由上面的 fixed-schedule（步数一致）保证；
        # text_encoder 虽各 rank prompt 长度不同，但 FSDP collective 数量只取决
        # 于 FSDP 单元个数（与序列长度无关），所以不会错位。
        prev_use_conf_exit = getattr(self.eval_pipeline, "use_conf_exit", False)
        self.eval_pipeline.use_conf_exit = False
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
                self.model.vae.model.clear_cache()
            except Exception:
                pass
            _eval_failed = False
        except Exception as e:
            print(f"[Eval][{tag}][Rank {rank}] inference failed: {e}")
            # IMPORTANT: keep this fallback shape identical to the
            # normal-path video shape so the subsequent all_gather
            # does not deadlock with rank-shape mismatch.
            _shape_cfg = list(self.config.image_or_video_shape)
            _T_lat = int(_shape_cfg[1])
            _H_lat = int(_shape_cfg[3])
            _W_lat = int(_shape_cfg[4])
            _T_pix = (_T_lat - 1) * 4 + 1
            _H_pix = _H_lat * 8
            _W_pix = _W_lat * 8
            video = torch.zeros(_T_pix, 3, _H_pix, _W_pix, device=self.device)
            _eval_failed = True
        finally:
            # Restore use_conf_exit so that any other code path (e.g. an
            # offline inference path that happens to share this pipeline
            # instance) is not affected by the eval-time override.
            self.eval_pipeline.use_conf_exit = prev_use_conf_exit

        # ----- 关键 3：异常隔离 barrier -----
        # 若某 rank 在 try 块内异常被 except 接住（典型情况：CUDA OOM、
        # FSDP 内部异常等），它已经走完 finally，但其他 rank 仍在 ctx 内。
        # 在 all_gather 之前插入一次 barrier，确保所有 rank 都退出 ctx 并
        # 完成异常恢复路径，时序对齐到同一点；这样即使个别 rank 失败也
        # 不会与正常 rank 在 NCCL stream 上错位。barrier 本身是 collective
        # 但它对所有 rank 来说是相同的、确定性的一次入队，没有错位风险。
        if dist.is_initialized() and world_size > 1:
            try:
                dist.barrier()
            except Exception as _be:
                print(f"[Eval][{tag}][Rank {rank}] post-inference barrier failed: {_be}")

        # 转成 uint8 (T, C, H, W)，wandb.Video 期望该格式
        # NCCL 后端要求 all_gather 的张量在 GPU 上，因此先在 GPU 上聚合再搬到 CPU
        video_uint8 = (video * 255.0).to(torch.uint8).contiguous()

        # 各 rank 形状一致，直接 all_gather（在 GPU 上完成）
        if dist.is_initialized() and world_size > 1:
            gathered_list = [torch.zeros_like(video_uint8) for _ in range(world_size)]
            dist.all_gather(gathered_list, video_uint8)
            gathered = gathered_list
        else:
            gathered = [video_uint8]

        # 释放当前 rank 的 GPU 视频显存（gather 列表已在 list 中独立持有）
        del video, video_uint8
        torch.cuda.empty_cache()

        # 主进程写入 wandb
        if self.is_main_process and not self.disable_wandb:
            from torchvision.io import write_video
            eval_video_dir = os.path.join(
                self.output_path, "eval_videos", f"step_{self.step:07d}", tag
            )
            os.makedirs(eval_video_dir, exist_ok=True)

            # wandb key 命名约定：
              # - tag == "ema"  → `eval/video_<i>`       （与历史 EMA 看板对齐，沿用旧 key）
              # - tag == "live" → `eval_live/video_<i>`  （新建独立面板，与 EMA 分离）
              # - 其它 tag      → `eval_<tag>/video_<i>` （兜底命名，理论上不会触发）
            if tag == "ema":
                wandb_key_prefix = "eval"
            elif tag == "live":
                wandb_key_prefix = "eval_live"
            else:
                wandb_key_prefix = f"eval_{tag}"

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
                    log_dict[f"{wandb_key_prefix}/video_{i:02d}"] = wandb.Video(
                        video_path, fps=self.eval_fps, format="mp4", caption=short_caption
                    )
                except Exception as e:
                    print(f"[Eval][{tag}] failed to write/log video {i}: {e}")
            if log_dict:
                wandb.log(log_dict, step=self.step)
                print(f"[Eval][{tag}] Step {self.step}: logged {len(log_dict)} videos to wandb "
                      f"(saved to {eval_video_dir})")

        # 显式释放 gather 列表占用的 GPU 显存
        del gathered
        torch.cuda.empty_cache()

    @torch.no_grad()
    def evaluate(self):
        """训练时 eval：每张卡推理 1 条 prompt，gather 到主进程后写入 wandb。

        默认期望 world_size >= eval_num_prompts(=8)，每个 rank 处理一条；若 world_size 小于
        prompt 数量，超出的 prompt 会被忽略。

        DMD 是少步模型，使用 CausalInferencePipeline 做推理。为了同时观察 EMA 与
        非 EMA 的视频质量差异（用于排查训练时 eval 与离线 ``--use_ema`` 推理的画质
        gap），本函数会**串行执行两次推理**：

          1) **live**：使用当前 generator 的 live 权重（即正在训练的权重）。这一份
             与离线 ``inference.py`` 不带 ``--use_ema`` 时一致，用作质量比较的基线。
          2) **ema** （可选，仅当 EMA 已启用时）：备份 live 权重到 CPU → 把 EMA
             shadow 拷贝到 live → 推理 → 还原 live 权重。这一份与离线 ``--use_ema``
             推理对齐，是模型最终交付的版本。

        两次推理使用相同 ``noise`` 与相同 ``prompt``（依赖于 ``self.eval_seed +
        rank``，不依赖 tag），因此结果像素级可比。

        wandb key：
          - ``eval_live/video_<i>``                （非 EMA 视频，新面板，便于与 EMA 对比）
          - ``eval/video_<i>``  （仅 EMA 启用时）   （与历史 EMA 看板对齐）
        本地保存：
          - ``<logdir>/eval_videos/step_<step>/live/video_<i>.mp4``
          - ``<logdir>/eval_videos/step_<step>/ema/video_<i>.mp4``
        """
        if not self.eval_interval or self.eval_prompts is None:
            return

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        num_prompts = min(len(self.eval_prompts), world_size)

        if self.is_main_process:
            print(f"[Eval] Step {self.step}: generating {num_prompts} videos across {world_size} GPUs "
                  f"(live{' + ema' if self.generator_ema is not None else ''})")

        # 切到 eval 模式（两次推理共用，结尾再切回 train）
        self.model.generator.eval()
        if hasattr(self.model, "text_encoder"):
            self.model.text_encoder.eval()

        # ===== Pass 1: live (non-EMA) generator =====
        # generator 此刻就是 live 权重，直接推理；不需要任何 swap。
        if self.is_main_process:
            print(f"[Eval] Pass 1/2: running with live (non-EMA) weights ...")
        self._run_eval_inference(tag="live", num_prompts=num_prompts,
                                 world_size=world_size, rank=rank)

        # ===== Pass 2: EMA generator (仅当 EMA 启用时) =====
        if self.generator_ema is not None:
            if self.is_main_process:
                print(f"[Eval] Pass 2/2: running with EMA weights ...")
            # ----------------------------------------------------------------
            # CRITICAL — fp32-master backup/restore.
            #
            # The previous implementation backed up live weights via a plain
            # ``module.named_parameters()`` walk and then restored them with
            # ``p.data.copy_(...)``. Under ``mixed_precision=True``, FSDP
            # exposes the bf16 *compute view* there, not the fp32 master.
            # That meant every eval cycle (every ``eval_interval`` steps)
            # silently forced the fp32 master shards back onto the bf16
            # grid: ``fp32 → bf16 (backup) → fp32 (restore)`` is a lossy
            # round-trip that wipes any sub-ULP fp32 progress accumulated
            # since the previous eval. With ``lr=2e-6`` the per-step weight
            # update is ~2e-6, which is below the bf16 ULP for typical
            # weight magnitudes (~|w|·7.8e-3); 250 steps of fp32 master
            # progress per eval interval was being repeatedly clipped away
            # by this round-trip, manifesting as "frozen" backbone EMA in
            # ``ema_check_report.json`` after the first save (see
            # ``confconv_v2p5_fixema`` run, where backbone alive_ratio
            # collapses from 825/825 at step 250→500 to 0/825 from 500
            # onwards — i.e. starting after the first eval).
            #
            # The fix is to backup / restore through the FSDP
            # FULL_STATE_DICT path, which preserves fp32 master precision
            # regardless of the MixedPrecision policy in effect.
            # ConfHead lives outside FSDP and is already fp32, so the
            # plain replicated copy round-trip is safe; we keep it on a
            # separate path to avoid recursing into it via the FSDP
            # state-dict (which would also include it but materialise an
            # extra fp32 tensor unnecessarily).
            # ----------------------------------------------------------------
            from torch.distributed.fsdp import (
                FullStateDictConfig,
                FullyShardedDataParallel as FSDP,
                StateDictType,
            )
            _full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)

            # 1) Backup backbone via FSDP full state-dict (fp32 master).
            with FSDP.state_dict_type(self.model.generator,
                                       StateDictType.FULL_STATE_DICT, _full_cfg):
                live_backup_backbone = {
                    k: v.detach().to(dtype=torch.float32, device="cpu", copy=True)
                    for k, v in self.model.generator.state_dict().items()
                    if torch.is_tensor(v)
                }

            # 2) Backup ConfHead (plain fp32 replica).
            live_backup_conf = None
            _conf_head = getattr(self.model.generator.module, "conf_head", None)
            if _conf_head is not None:
                live_backup_conf = {
                    k: v.detach().clone().cpu()
                    for k, v in _conf_head.state_dict().items()
                }

            # Swap EMA shadow into live generator (also fp32-master-safe;
            # EMA_FSDP.copy_to writes through FULL_STATE_DICT load path).
            self.generator_ema.copy_to(self.model.generator)
            if self.is_main_process:
                print(f"[Eval] Using EMA weights for inference (swap-out done).")

            try:
                self._run_eval_inference(tag="ema", num_prompts=num_prompts,
                                         world_size=world_size, rank=rank)
            finally:
                # ----- Swap back: restore live weights via fp32 master path -----
                with FSDP.state_dict_type(self.model.generator,
                                           StateDictType.FULL_STATE_DICT, _full_cfg):
                    target_sd = self.model.generator.state_dict()
                    for k, v in target_sd.items():
                        if torch.is_tensor(v) and k in live_backup_backbone:
                            target_sd[k] = live_backup_backbone[k].to(dtype=v.dtype)
                    self.model.generator.load_state_dict(target_sd, strict=False)

                # Restore ConfHead (plain fp32 replica).
                if _conf_head is not None and live_backup_conf is not None:
                    head_sd = _conf_head.state_dict()
                    for k in list(head_sd.keys()):
                        if k in live_backup_conf:
                            head_sd[k] = live_backup_conf[k].to(dtype=head_sd[k].dtype)
                    _conf_head.load_state_dict(head_sd, strict=False)

                live_backup_backbone = None  # release CPU buffer
                live_backup_conf = None
                if self.is_main_process:
                    print(f"[Eval] Restored live generator weights (swap-in done, fp32 master).")

        # 切回训练模式
        self.model.generator.train()
        torch.cuda.empty_cache()
        barrier()

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        if self.config.ema_start_step < self.step and self.generator_ema is not None:
            # After EMA has started, save BOTH the live and the EMA weights so
            # downstream (inference.py) can pick either via `--use_ema`. The
            # live `generator_state_dict` is already gathered above; the EMA
            # snapshot is gathered here. Both are collective ops already run on
            # every rank.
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

    def save_critic(self):
        print("Start gathering distributed model states...")
        
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        
        state_dict = critic_state_dict

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))
            
    def fwdbwd_one_step(self, batch, train_generator, clean_latent=None):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if self.config.i2v:
            # clean_latent = None #original code here
            image_latent = batch["ode_latent"][:, -1][:, 0:1, ].to(
                device=self.device, dtype=self.dtype)
        else:
            # clean_latent = None #original code here
            image_latent = None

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
        if train_generator:
            generator_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if self.config.i2v else None,
                step=self.step,
            )
           
            generator_loss.backward()

            # ---- ConfHead grad cross-rank synchronization ----
            # ConfHead lives outside FSDP (see __init__): each rank holds a
            # full replica and accumulates a *local* grad via vanilla
            # autograd. To keep optimizer steps consistent across ranks we
            # average grads with all_reduce(SUM) / world_size. This mirrors
            # what FSDP / DDP would do internally.
            if dist.is_initialized() and self.conf_head is not None:
                _world = dist.get_world_size()
                if _world > 1:
                    for _p in self.conf_head.parameters():
                        if _p.grad is not None:
                            dist.all_reduce(_p.grad, op=dist.ReduceOp.SUM)
                            _p.grad.div_(_world)

            # ---- ConfHead-specific grad norm ----
            # Computed BEFORE clip_grad_norm_ on the FSDP backbone (which
            # does not include ConfHead anymore). We read directly from
            # `self.conf_head` which holds the unsharded full replica.
            # `conf_grad_norm` is the L2 norm of all ConfHead grads; this
            # is the single primary signal for ConfHead grad health.
            conf_grad_sq = torch.zeros((), device=generator_loss.device)
            if self.conf_head is not None:
                for _p in self.conf_head.parameters():
                    if _p.grad is not None:
                        conf_grad_sq = conf_grad_sq + _p.grad.detach().float().pow(2).sum()
            conf_grad_norm = conf_grad_sq.sqrt()

            # Clip ConfHead grad separately (its raw norm is on a
            # different scale than the backbone). Reuse the same threshold
            # as the backbone for now; can be exposed as a config knob if
            # needed later. Only meaningful when ConfHead actually received
            # gradients this iter (conf_grad_norm > 0).
            if self.conf_head is not None and float(conf_grad_norm) > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.conf_head.parameters(),
                    self.max_grad_norm_generator,
                )

            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm,
                                       "conf_grad_norm": conf_grad_norm})

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if self.config.i2v else None,
            step=self.step,
        )

        # ----- S4-β v2.2: ConfHead backward on critic-step rollout -----
        # The critic_loss returned a private key `_conf_loss_critic` (a scalar
        # tensor with grad ONLY to ConfHead params). We backward it BEFORE
        # `critic_loss.backward()` so:
        #   1) ConfHead grads are accumulated alongside critic-side grads
        #      (vanilla autograd handles this since ConfHead lives outside
        #      FSDP), and
        #   2) the autograd graph anchored at `pred_x0.detach()` is freed
        #      independently from the critic graph, with no risk of
        #      double-backward.
        # Note: `_conf_loss_critic` is None / absent when conf_loss is
        # disabled, the buffer was empty, or step is in warmup.
        _conf_loss_critic = critic_log_dict.pop("_conf_loss_critic", None)
        if _conf_loss_critic is not None:
            _conf_loss_critic.backward()

        critic_loss.backward()

        # ----- ConfHead grad cross-rank sync (critic step path) -----
        # Mirror the generator-step sync: average grads with all_reduce(SUM)
        # / world_size so ConfHead optimizer sees identical grads across
        # ranks. We only sync when ConfHead actually accumulated grads on
        # this critic step (i.e. _conf_loss_critic was backwarded).
        if (
            _conf_loss_critic is not None
            and dist.is_initialized()
            and self.conf_head is not None
        ):
            _world = dist.get_world_size()
            if _world > 1:
                for _p in self.conf_head.parameters():
                    if _p.grad is not None:
                        dist.all_reduce(_p.grad, op=dist.ReduceOp.SUM)
                        _p.grad.div_(_world)

        # ----- ConfHead-specific grad norm + clipping (critic step) -----
        # Compute and clip BEFORE the critic backbone clip. We log
        # `conf_grad_norm_critic` so wandb can show generator-step vs
        # critic-step grad magnitudes side by side.
        conf_grad_sq_critic = torch.zeros((), device=critic_loss.device)
        if self.conf_head is not None and _conf_loss_critic is not None:
            for _p in self.conf_head.parameters():
                if _p.grad is not None:
                    conf_grad_sq_critic = conf_grad_sq_critic + _p.grad.detach().float().pow(2).sum()
        conf_grad_norm_critic = conf_grad_sq_critic.sqrt()
        if (
            self.conf_head is not None
            and _conf_loss_critic is not None
            and float(conf_grad_norm_critic) > 0.0
        ):
            torch.nn.utils.clip_grad_norm_(
                self.conf_head.parameters(),
                self.max_grad_norm_generator,
            )

        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm,
                                "conf_grad_norm_critic": conf_grad_norm_critic})

        return critic_log_dict


    def train(self):
        start_step = self.step
       
        while True:
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # Train the generator
            if TRAIN_GENERATOR:
                self.generator_optimizer.zero_grad(set_to_none=True)
                # ConfHead has its own optimizer (it lives outside FSDP).
                # Always zero + step it on the generator iter.
                if self.conf_optimizer is not None:
                    self.conf_optimizer.zero_grad(set_to_none=True)

                batch = next(self.dataloader)
                generator_log_dict = self.fwdbwd_one_step(batch, True)

                self.generator_optimizer.step()
                if self.conf_optimizer is not None:
                    self.conf_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)

            # Train the critic
            self.critic_optimizer.zero_grad(set_to_none=True)
            # ConfHead on the critic iter. We must zero its grads here
            # regardless of the switch, because `critic_optimizer.zero_grad`
            # does NOT touch ConfHead — otherwise residue from the generator
            # step would leak into the critic-step grad norm / update.
            if self.conf_optimizer is not None:
                self.conf_optimizer.zero_grad(set_to_none=True)
            batch = next(self.dataloader)
            critic_log_dict = self.fwdbwd_one_step(batch, False)

            self.critic_optimizer.step()
            # Apply the critic-step ConfHead grads ONLY when the switch is on
            # (default). When off, ConfHead is trained on the generator step
            # only (pre-2026-07-15 behavior); the grads accumulated here are
            # simply not applied and get cleared on the next zero_grad.
            if self.conf_optimizer is not None and self.train_conf_on_critic:
                self.conf_optimizer.step()

            # Increment the step since we finished gradient update
            self.step += 1

            # Create EMA params (if not already created)
            if (self.step >= self.config.ema_start_step) and \
                    (self.generator_ema is None) and (self.config.ema_weight > 0):
                self.generator_ema = EMA_FSDP(
                    self.model.generator, decay=self.config.ema_weight,
                    ema_conf_head=self.ema_conf_head,
                )

            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Validation: 周期性地用 generator 做少步推理并写入 wandb
            if self.eval_interval and self.step % self.eval_interval == 0:
                torch.cuda.empty_cache()
                self.evaluate()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )
                    # Optional conf-loss diagnostics (S3 / S4-α / S4-β v2.1+).
                    # Keys are only present when conf_loss.enabled in the
                    # config, so use `.get` defensively to keep backward
                    # compatibility.
                    #
                    # ----- wandb cleanup (post-S4-β v2.2) -----
                    # Fine-grained per-bin histogram / quantile stats are
                    # NOT forwarded to wandb because they bloat the chart
                    # count to several hundred. Instead, only the
                    # "must-keep" health-signal scalars below go to
                    # wandb, and the full distribution payload is dumped
                    # to a per-step jsonl file under
                    # `<output_path>/conf_dist_stats.jsonl` (main rank
                    # only). This keeps wandb readable while preserving
                    # all data needed for offline ConfHead modulation
                    # design.
                    _conf_dist_prefixes = (
                        "conf_target_oracle_",
                        "conf_pred_oracle_",
                        "conf_oracle_delta_",
                    )
                    # Conf detail collector: gen-step entries go here and
                    # are flushed to jsonl below. Keys mirror those that
                    # used to land in wandb; here we just put them in a
                    # separate dict so they bypass wandb.log.
                    conf_detail_log = {}
                    for k in (
                        # v2.3 pure-oracle core metrics
                        "conf_loss", "conf_loss_active",
                        "conf_pred_mean", "conf_target_mean", "conf_num_steps",
                        "conf_loss_oracle",
                        "conf_oracle_delta_mean",
                        # ConfHead grad health (single primary signal)
                        "conf_grad_norm",
                    ):
                        v = generator_log_dict.get(k, None)
                        if v is None:
                            continue
                        if torch.is_tensor(v):
                            wandb_loss_dict[k] = v.float().mean().item()
                        else:
                            wandb_loss_dict[k] = float(v)
                    # Detail-only keys: per-bin histogram + per-quantile
                    # stats. Route them to the local jsonl payload
                    # instead of wandb.
                    for k, v in generator_log_dict.items():
                        if not any(k.startswith(p) for p in _conf_dist_prefixes):
                            continue
                        if k in wandb_loss_dict:
                            continue  # already kept as a must-keep scalar
                        if torch.is_tensor(v):
                            conf_detail_log[k] = v.float().mean().item()
                        else:
                            conf_detail_log[k] = float(v)

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )
                # ----- S4-β v2.2: critic-step ConfHead diagnostics -----
                # critic_loss stashes its conf metrics under keys prefixed
                # with `critic_` (see dmd.py: `critic_log_dict[f"critic_{k}"]
                # = v`). Same wandb-cleanup policy as the generator-step
                # block: only the must-keep health signals stay in wandb,
                # everything else is routed to the local jsonl.
                _conf_critic_explicit = (
                    "conf_loss_critic", "conf_loss_critic_active",
                    "conf_grad_norm_critic",
                )
                # Use the same conf_detail_log if it was created above
                # (TRAIN_GENERATOR branch); otherwise create a fresh dict
                # here for critic-only iters (which dominate at
                # dfake_gen_update_ratio>1).
                conf_detail_log = locals().get("conf_detail_log", None)
                if conf_detail_log is None:
                    conf_detail_log = {}
                for k in _conf_critic_explicit:
                    v = critic_log_dict.get(k, None)
                    if v is None:
                        continue
                    if torch.is_tensor(v):
                        wandb_loss_dict[k] = v.float().mean().item()
                    else:
                        wandb_loss_dict[k] = float(v)
                # Detail-only keys (critic-side dist-stats + critic-side
                # legacy summary scalars). Route to local jsonl so wandb
                # only shows the must-keep critic_* scalars above.
                _conf_critic_dist_prefixes = tuple(
                    "critic_" + p for p in _conf_dist_prefixes
                )
                for k, v in critic_log_dict.items():
                    if k in wandb_loss_dict:
                        continue
                    if not (
                        any(k.startswith(p) for p in _conf_critic_dist_prefixes)
                        or k.startswith("critic_conf_")
                    ):
                        continue
                    if torch.is_tensor(v):
                        conf_detail_log[k] = v.float().mean().item()
                    else:
                        conf_detail_log[k] = float(v)

                # ----- Flush conf detail payload to local jsonl -----
                # Only main rank writes; the file is append-only so no
                # rotation is needed. We always include `step` so the
                # file can be re-aligned with wandb timestamps offline.
                if (
                    self.is_main_process
                    and len(conf_detail_log) > 0
                ):
                    try:
                        import json as _json
                        conf_detail_path = os.path.join(
                            self.output_path, "conf_dist_stats.jsonl"
                        )
                        os.makedirs(self.output_path, exist_ok=True)
                        entry = {"step": int(self.step)}
                        # Sort keys so jsonl rows are stable / diffable.
                        for _k in sorted(conf_detail_log.keys()):
                            entry[_k] = conf_detail_log[_k]
                        with open(conf_detail_path, "a") as _f:
                            _f.write(_json.dumps(entry, ensure_ascii=False) + "\n")
                    except Exception as _e:
                        # Diagnostics-only path; never let it break
                        # training even if disk is full / path is bad.
                        print(f"[conf-detail] WARN: failed to flush jsonl: {_e}")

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
