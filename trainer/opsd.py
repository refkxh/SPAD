"""On-Policy Self-Distillation (OPSD / D-OPSD) trainer.

Pure self-distillation post-training of a temporally-pruned few-step causal
student against a frozen un-pruned teacher (see model/opsd.py). Single
generator optimizer, no critic / DMD. EMA + periodic few-step video eval.
"""

import gc
import logging
import os
import time

import torch
import torch.distributed as dist
import wandb
from omegaconf import OmegaConf

from model import OPSD
from pipeline import CausalInferencePipeline
from utils.dataset import TextDataset, cycle
from utils.distributed import EMA_FSDP, barrier, fsdp_state_dict, fsdp_wrap, launch_distributed_job
from utils.misc import set_seed


def _strip_fsdp_prefix(state_dict):
    fixed = {}
    for k, v in state_dict.items():
        if k.startswith("model._fsdp_wrapped_module."):
            k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
        fixed[k] = v
    return fixed


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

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
                dir=config.wandb_save_dir,
            )

        self.output_path = config.logdir

        # Step 2: model
        self.model = OPSD(config, device=self.device)

        # Step 2b: load the pretrained checkpoint into the PLAIN (un-wrapped)
        # student + teacher BEFORE fsdp_wrap.
        #
        # WHY BEFORE WRAP: loading a full state_dict into an ALREADY-FSDP-wrapped
        # module (use_orig_params=True + MixedPrecision(bf16)) does NOT
        # faithfully repopulate the fp32 master shards, so a save()->reload
        # round-trip silently degrades (confirmed: step-0 eval after reloading a
        # checkpoint is worse than the live eval that produced it). Loading into
        # the plain nn.Module here mirrors the verified-correct offline-inference
        # load path (inference.py builds a plain WanDiffusionWrapper, loads, then
        # casts to bf16).
        def _extract_sd(_ckpt):
            if "generator" in _ckpt:
                return _strip_fsdp_prefix(_ckpt["generator"])
            if "model" in _ckpt:
                return _ckpt["model"]
            if "generator_ema" in _ckpt:
                return _strip_fsdp_prefix(_ckpt["generator_ema"])
            return _ckpt

        # Adaptive denoising / ConfHead: when enabled the student wrapper has an
        # extra `conf_head.*` sub-module that does NOT exist in the CD/DMD-stage
        # ckpt. Load the backbone with strict=False so the missing conf_head
        # params fall back to their init-trick defaults (a resume OPSD ckpt that
        # DOES carry conf_head keys loads them directly). The teacher never has
        # a conf_head, so we strip any conf_head keys before loading it.
        adaptive_cfg = getattr(config, "adaptive_denoising", None)
        self.adaptive_enabled = bool(getattr(adaptive_cfg, "enabled", False)) if adaptive_cfg is not None else False

        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained checkpoint from {config.generator_ckpt}")
            state_dict = _extract_sd(torch.load(config.generator_ckpt, map_location="cpu"))
            load_strict = not self.adaptive_enabled
            missing_keys, unexpected_keys = self.model.generator.load_state_dict(
                state_dict, strict=load_strict)
            if self.is_main_process and not load_strict:
                conf_missing = [k for k in missing_keys if "conf_head" in k]
                other_missing = [k for k in missing_keys if "conf_head" not in k]
                if conf_missing:
                    print(f"[ckpt] {len(conf_missing)} conf_head params absent in ckpt → using init-trick defaults.")
                if other_missing:
                    print(f"[ckpt][WARN] unexpected missing keys (non-conf_head): {other_missing[:8]}")
                if unexpected_keys:
                    print(f"[ckpt][WARN] unexpected keys in ckpt: {unexpected_keys[:8]}")
            # Teacher: by default initialise from the SAME checkpoint (correct
            # when generator_ckpt is the original un-pruned DMD teacher). When
            # `teacher_ckpt` is provided (e.g. generator_ckpt is a *student*
            # checkpoint used for resume/eval), load the teacher from the
            # original full-attention DMD checkpoint so the distillation target
            # stays correct.
            teacher_ckpt_path = getattr(config, "teacher_ckpt", None)
            if teacher_ckpt_path:
                print(f"Loading teacher checkpoint from {teacher_ckpt_path}")
                teacher_state_dict = _extract_sd(torch.load(teacher_ckpt_path, map_location="cpu"))
            else:
                teacher_state_dict = state_dict
            # The teacher has no conf_head; drop any conf_head.* keys so the
            # strict load does not flag them as unexpected.
            teacher_state_dict = {k: v for k, v in teacher_state_dict.items() if "conf_head" not in k}
            self.model.teacher.load_state_dict(teacher_state_dict, strict=True)
            if self.is_main_process:
                print("[ckpt] loaded into student + teacher BEFORE fsdp_wrap "
                      f"(teacher_ckpt={'set' if teacher_ckpt_path else 'same as generator'}).")

        # ----------------------------------------------------------------
        # ConfHead lives OUTSIDE FSDP (adaptive-denoising fix, ported from
        # trainer/distillation.py). The head is tiny (~130k params); under the
        # `size`-based wrap it would be absorbed into the root FSDP unit, and
        # because `WanDiffusionWrapper.forward` invokes it under
        # `torch.enable_grad()` inside an outer `torch.no_grad()` (the trajectory
        # inner loop), FSDP's backward reduce-scatter hooks never fire for its
        # flat slice -> its `.grad` stays None. The fix: keep ConfHead as a plain
        # fp32 replica on each rank (grads accumulated by vanilla autograd, then
        # manually all-reduced), and monkey-patch it back onto
        # `generator.module.conf_head` AFTER FSDP wrap so the wrapper's
        # `self.conf_head(...)` call still resolves.
        # ----------------------------------------------------------------
        self.conf_head = None
        if getattr(self.model.generator, "conf_head", None) is not None:
            self.conf_head = self.model.generator.conf_head
            del self.model.generator.conf_head
            self.conf_head = self.conf_head.to(device=self.device, dtype=torch.float32)
            self.conf_head.requires_grad_(True)

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=False,
        )

        # Re-attach ConfHead onto the unwrapped inner module so the wrapper's
        # forward (called inside FSDP's forward stack) still finds
        # `self.conf_head`. After wrap the original wrapper is at
        # `self.model.generator.module`.
        if self.conf_head is not None:
            self.model.generator.module.conf_head = self.conf_head

        teacher_wrap_strategy = getattr(
            config, "real_score_fsdp_wrap_strategy", config.generator_fsdp_wrap_strategy)
        self.model.teacher = fsdp_wrap(
            self.model.teacher,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=teacher_wrap_strategy,
            cpu_offload=False,
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False),
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=self.dtype)

        # Generator optimizer: split into a backbone group and a (much higher
        # lr) ConfHead group. ConfHead is parameter-light and trained from
        # ~init, so it benefits from a larger lr (`conf_loss.conf_head_lr_mult`)
        # and no weight decay (so AdamW does not pull its init bias toward 0).
        # ConfHead lives OUTSIDE FSDP, so we pull its params from
        # `self.conf_head` directly; we exclude them (by id) from the backbone
        # group because the monkey-patch makes `generator.named_parameters()`
        # recurse into ConfHead too.
        conf_loss_cfg = getattr(config, "conf_loss", None)
        conf_head_lr_mult = float(getattr(conf_loss_cfg, "conf_head_lr_mult", 1.0)) if conf_loss_cfg is not None else 1.0
        conf_head_params = []
        if self.conf_head is not None:
            conf_head_params = [p for p in self.conf_head.parameters() if p.requires_grad]
        conf_head_param_ids = {id(p) for p in conf_head_params}
        backbone_params = [
            p for p in self.model.generator.parameters()
            if p.requires_grad and id(p) not in conf_head_param_ids
        ]
        gen_param_groups = [
            {"params": backbone_params, "lr": config.lr, "weight_decay": config.weight_decay},
        ]
        if len(conf_head_params) > 0:
            gen_param_groups.append({
                "params": conf_head_params,
                "lr": config.lr * conf_head_lr_mult,
                "weight_decay": 0.0,
            })
        self.generator_optimizer = torch.optim.AdamW(
            gen_param_groups,
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
        )

        # Step 3: dataloader (text prompts, same as DMD)
        dataset = TextDataset(config.data_path)
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=config.batch_size, sampler=sampler, num_workers=8)
        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        # Step 6: EMA
        ema_weight = config.ema_weight
        # When False, the ConfHead is excluded from the EMA shadow and the live
        # ConfHead is used at eval/inference instead (recommended when ConfHead
        # is trained from ~init with a large lr multiplier, where the slow
        # backbone-shared EMA decay badly lags the fast-moving head).
        self.ema_conf_head = bool(getattr(config, "ema_conf_head", True))
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight} (ema_conf_head={self.ema_conf_head})")
            self.generator_ema = EMA_FSDP(
                self.model.generator, decay=ema_weight,
                ema_conf_head=self.ema_conf_head,
            )

        # Step 7: checkpoint loading moved to Step 2b (BEFORE fsdp_wrap) — see
        # above. Loading after FSDP wrap silently corrupted the fp32 master and
        # broke the save/reload round-trip.

        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.previous_time = None

        # Step 8: optional eval (few-step student inference)
        self.eval_interval = getattr(self.config, "eval_interval", 0)
        self.eval_prompt_path = getattr(self.config, "eval_prompt_path", "prompts/demos.txt")
        self.eval_num_prompts = getattr(self.config, "eval_num_prompts", 8)
        self.eval_fps = getattr(self.config, "eval_fps", 16)
        self.eval_seed = getattr(self.config, "eval_seed", 42)
        self.eval_prompts = None
        self.eval_pipeline = None
        if self.eval_interval:
            self.eval_pipeline = CausalInferencePipeline(
                config, device=self.device, vae=self.model.vae)
            del self.eval_pipeline.generator
            del self.eval_pipeline.text_encoder
            self.eval_pipeline.generator = self.model.generator
            self.eval_pipeline.text_encoder = self.model.text_encoder

            # ----------------------------------------------------------------
            # CRITICAL (FSDP collective alignment): force the TRAINING-TIME eval
            # onto the FIXED denoising schedule, even when the config enables
            # `adaptive_denoising.use_conf_exit` for offline inference.
            #
            # Conf-driven adaptive denoising picks a CONTENT-DEPENDENT, variable
            # number of denoising steps per block (t_next = snap_floor((1-α·c)·t)).
            # During training eval, every rank runs a DIFFERENT prompt, so the
            # ConfHead's per-prompt confidence makes each rank issue a DIFFERENT
            # number of generator forwards — and since the eval generator is the
            # live FSDP-wrapped module, each forward triggers an FSDP all-gather.
            # Mismatched all-gather counts across ranks desync the process group
            # and hang until the NCCL watchdog kills it with an `_ALLGATHER_BASE`
            # collective-timeout (observed in training). The fixed schedule runs
            # an identical number of forwards on every rank, keeping collectives
            # aligned. ConfHead is still trained (oracle loss) and still used by
            # the SEPARATE offline `inference.py` process (which honours the
            # config's `use_conf_exit`).
            if getattr(self.eval_pipeline, "use_conf_exit", False):
                self.eval_pipeline.use_conf_exit = False
                if self.is_main_process:
                    print("[Eval] adaptive_denoising.use_conf_exit forced OFF for "
                          "training-time eval (FSDP collective alignment); offline "
                          "inference still honours the config.")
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

    # ------------------------------------------------------------------
    def _run_eval_inference(self, tag: str, num_prompts: int, world_size: int, rank: int):
        """One few-step student inference pass + all_gather + wandb log, using
        the generator's CURRENT live weights.

        The caller is responsible for any weight swap (EMA / live) around this
        call. `tag` is used as the wandb key prefix and the local-save
        sub-directory suffix; it should be in {"live", "ema"} (other values are
        accepted as plain labels).

        - each rank runs one prompt (ranks >= num_prompts run prompts[0] as a
          placeholder but still participate in the gather);
        - the noise seed depends only on `self.eval_seed + rank` (NOT on tag),
          so the live / ema passes use identical noise and are pixel-comparable.
        """
        my_prompt = self.eval_prompts[rank] if rank < num_prompts else self.eval_prompts[0]
        shape = list(self.config.image_or_video_shape)
        shape[0] = 1
        gen = torch.Generator(device=self.device).manual_seed(self.eval_seed + rank)
        noise = torch.randn(shape, device=self.device, dtype=self.dtype, generator=gen)

        try:
            # CRITICAL: do NOT wrap this inference in FSDP.summon_full_params.
            #
            # The two trainers whose training-time eval works correctly —
            # trainer/diffusion.py (AR) and trainer/naive_cd.py (CD) — both run
            # eval by calling eval_pipeline.inference() DIRECTLY on the
            # FSDP-wrapped generator, i.e. through the normal FSDP forward path
            # (per-FSDP-unit all-gather + automatic re-shard on exit). That path
            # is designed to be called repeatedly and does NOT disturb training.
            #
            # The old OPSD/DMD code instead ran the full inference *inside* a
            # `summon_full_params` context. Under use_orig_params that left the
            # generator's orig-param views DETACHED from the FlatParameter on
            # exit, so every subsequent optimizer.step() wrote to orphaned copies
            # while the FlatParameter (used by the next forward + save) stayed
            # frozen -> training silently stopped after the FIRST eval (this was
            # proven: eval_interval=1 froze the saved weights; `eval` off kept
            # them updating; step-check2 showed fsdp_state_dict delta==0 only when
            # eval ran). writeback=True did NOT fix it; removing summon entirely
            # (matching diffusion/naive_cd) does.
            video, _ = self.eval_pipeline.inference(
                noise=noise, text_prompts=[my_prompt],
                return_latents=True, initial_latent=None,
            )
            video = video[0].float().clamp(0, 1)
            try:
                self.model.vae.model.clear_cache()
            except Exception:
                pass
        except Exception as e:
            print(f"[Eval][{tag}][Rank {rank}] inference failed: {e}")
            _shape = list(self.config.image_or_video_shape)
            _T_pix = (int(_shape[1]) - 1) * 4 + 1
            video = torch.zeros(_T_pix, 3, int(_shape[3]) * 8, int(_shape[4]) * 8, device=self.device)

        if dist.is_initialized() and world_size > 1:
            try:
                dist.barrier()
            except Exception as _be:
                print(f"[Eval][{tag}][Rank {rank}] post-inference barrier failed: {_be}")

        video_uint8 = (video * 255.0).to(torch.uint8).contiguous()
        if dist.is_initialized() and world_size > 1:
            gathered = [torch.zeros_like(video_uint8) for _ in range(world_size)]
            dist.all_gather(gathered, video_uint8)
        else:
            gathered = [video_uint8]
        del video, video_uint8
        torch.cuda.empty_cache()

        if self.is_main_process and not self.disable_wandb:
            from torchvision.io import write_video
            eval_video_dir = os.path.join(
                self.output_path, "eval_videos", f"step_{self.step:07d}", tag)
            os.makedirs(eval_video_dir, exist_ok=True)
            # wandb key prefix: "ema" -> eval/ (aligned with the historical EMA
            # board), "live" -> eval_live/ (separate panel), else eval_<tag>/.
            if tag == "ema":
                wandb_key_prefix = "eval"
            elif tag == "live":
                wandb_key_prefix = "eval_live"
            else:
                wandb_key_prefix = f"eval_{tag}"
            log_dict = {}
            for i in range(num_prompts):
                vid = gathered[i].cpu().permute(0, 2, 3, 1).contiguous()
                caption = self.eval_prompts[i][:200]
                video_path = os.path.join(eval_video_dir, f"video_{i:02d}.mp4")
                try:
                    write_video(video_path, vid, fps=self.eval_fps)
                    log_dict[f"{wandb_key_prefix}/video_{i:02d}"] = wandb.Video(
                        video_path, fps=self.eval_fps, format="mp4", caption=caption)
                except Exception as e:
                    print(f"[Eval][{tag}] failed to write/log video {i}: {e}")
            if log_dict:
                wandb.log(log_dict, step=self.step)
                print(f"[Eval][{tag}] Step {self.step}: logged {len(log_dict)} videos "
                      f"(saved to {eval_video_dir})")

        del gathered
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self):
        """Few-step student inference; gather + log to wandb.

        Runs TWO sequential passes (mirrors the DMD trainer) so the live and
        the EMA student can be compared side by side:
          1) live: the current (training) generator weights -> wandb `eval_live/`.
          2) ema  (only when EMA is enabled): backup live (fp32 master) ->
             copy the EMA shadow into live -> infer -> restore live ->
             wandb `eval/`.
        Both passes share the same noise / prompt (seed = eval_seed + rank), so
        the videos are pixel-comparable. All ranks run an identical
        fixed-schedule inference, so FSDP/NCCL collectives stay aligned.
        """
        if not self.eval_interval or self.eval_prompts is None:
            return

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        num_prompts = min(len(self.eval_prompts), world_size)

        if self.is_main_process:
            print(f"[Eval] Step {self.step}: generating {num_prompts} videos across {world_size} GPUs "
                  f"(live{' + ema' if self.generator_ema is not None else ''})")

        self.model.generator.eval()
        if hasattr(self.model, "text_encoder"):
            self.model.text_encoder.eval()

        # ===== Pass 1: live (non-EMA) generator =====
        if self.is_main_process:
            print("[Eval] Pass 1/2: running with live (non-EMA) weights ...")
        self._run_eval_inference(tag="live", num_prompts=num_prompts,
                                 world_size=world_size, rank=rank)

        # ===== Pass 2: EMA generator (only when EMA is enabled) =====
        if self.generator_ema is not None:
            if self.is_main_process:
                print("[Eval] Pass 2/2: running with EMA weights ...")
            # Backup / swap / restore through the FSDP FULL_STATE_DICT path so
            # the fp32 master is preserved (a plain bf16 compute-view round-trip
            # would wipe the sub-ULP fp32 progress under MixedPrecision; see the
            # long note in trainer/distillation.py::evaluate). The (FSDP-external)
            # ConfHead is backed up / restored separately as a plain fp32 replica.
            from torch.distributed.fsdp import (
                FullStateDictConfig,
                FullyShardedDataParallel as FSDP,
                StateDictType,
            )
            _full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)

            with FSDP.state_dict_type(self.model.generator,
                                      StateDictType.FULL_STATE_DICT, _full_cfg):
                live_backup = {
                    k: v.detach().to(dtype=torch.float32, device="cpu", copy=True)
                    for k, v in self.model.generator.state_dict().items()
                    if torch.is_tensor(v)
                }

            # ConfHead backup (plain fp32 replica).
            live_backup_conf = None
            _conf_head = getattr(self.model.generator.module, "conf_head", None)
            if _conf_head is not None:
                live_backup_conf = {
                    k: v.detach().clone().cpu()
                    for k, v in _conf_head.state_dict().items()
                }

            # Swap EMA shadow into live (fp32-master-safe: copy_to writes through
            # the FULL_STATE_DICT load path; ConfHead is copied directly when
            # ema_conf_head=True, otherwise the live head is kept).
            self.generator_ema.copy_to(self.model.generator)
            if self.is_main_process:
                print("[Eval] Using EMA weights for inference (swap-out done).")

            try:
                self._run_eval_inference(tag="ema", num_prompts=num_prompts,
                                         world_size=world_size, rank=rank)
            finally:
                with FSDP.state_dict_type(self.model.generator,
                                          StateDictType.FULL_STATE_DICT, _full_cfg):
                    target_sd = self.model.generator.state_dict()
                    for k, v in target_sd.items():
                        if torch.is_tensor(v) and k in live_backup:
                            target_sd[k] = live_backup[k].to(dtype=v.dtype)
                    self.model.generator.load_state_dict(target_sd, strict=False)
                # Restore ConfHead (plain fp32 replica).
                if _conf_head is not None and live_backup_conf is not None:
                    head_sd = _conf_head.state_dict()
                    for k in list(head_sd.keys()):
                        if k in live_backup_conf:
                            head_sd[k] = live_backup_conf[k].to(dtype=head_sd[k].dtype)
                    _conf_head.load_state_dict(head_sd, strict=False)
                live_backup = None
                live_backup_conf = None
                if self.is_main_process:
                    print("[Eval] Restored live generator weights (swap-in done, fp32 master).")

        self.model.generator.train()
        # Aggressively reclaim the transient memory spikes from eval (the
        # summon_full_params unsharded buffers + eval KV cache + decoded video).
        # gc.collect() drops any lingering Python refs so empty_cache() can
        # actually return the reserved-but-unallocated segments to the driver,
        # otherwise the next training backward can OOM on fragmentation.
        gc.collect()
        torch.cuda.empty_cache()
        barrier()

    # ------------------------------------------------------------------
    def save(self):
        print("Start gathering distributed model states...")

        # Persist the fp32 **master** via ``fsdp_state_dict`` (FULL_STATE_DICT,
        # rebuilt from the fp32 master shards), NOT a ``summon_full_params`` /
        # ``named_parameters`` view: under ``MixedPrecision(param_dtype=bf16)``
        # the summon view is a bf16 compute snapshot that lags the fp32 master,
        # so saving it loses sub-ULP training progress. inference.py re-casts to
        # bf16 on load.
        #
        # BOTH the live ``generator`` and the EMA mean-teacher
        # ``generator_ema`` are written into the SAME model.pt (when EMA is
        # active), so a single checkpoint carries both; inference.py selects
        # the EMA branch via --use_ema.
        def _norm(k):
            return k.replace("_fsdp_wrapped_module.", "")

        # fp32 master (FULL_STATE_DICT): the reliable, updating trainable state.
        # Collective — must run on every rank; full dict on rank0, {} elsewhere.
        master_sd = fsdp_state_dict(self.model.generator)

        gen_sd = {}
        if self.is_main_process:
            # FULL_STATE_DICT already carries params + persistent buffers (this
            # model registers no buffers today, but the comprehension stays
            # robust to future register_buffer additions).
            gen_sd = {
                _norm(k): v.detach().to("cpu", dtype=torch.float32, copy=True)
                for k, v in master_sd.items() if torch.is_tensor(v)
            }
        barrier()
        state_dict = {"generator": gen_sd}

        # EMA mean-teacher snapshot (deployment checkpoint). ``full_state_dict``
        # returns {} on non-rank-0 ranks WITHOUT any collective, so calling it
        # on every rank is deadlock-free.
        if self.generator_ema is not None:
            ema_sd = self.generator_ema.full_state_dict(self.model.generator)
            if self.is_main_process and ema_sd:
                state_dict["generator_ema"] = ema_sd
                print(f"[save] generator_ema included ({len(ema_sd)} tensors).")
        barrier()

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    # ------------------------------------------------------------------
    def fwdbwd_one_step(self, batch):
        self.model.eval()  # prevent any randomness (e.g. dropout)
        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        text_prompts = batch["prompts"]
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        with torch.no_grad():
            conditional_dict = self.model.text_encoder(text_prompts=text_prompts)

        generator_loss, generator_log_dict = self.model.generator_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            step=self.step,
        )
        generator_loss.backward()

        # ---- ConfHead grad cross-rank synchronization ----
        # ConfHead lives outside FSDP: each rank holds a full replica and
        # accumulates a *local* grad via vanilla autograd. Average grads with
        # all_reduce(SUM) / world_size so optimizer steps stay consistent across
        # ranks (mirrors what FSDP/DDP do internally).
        if dist.is_initialized() and self.conf_head is not None:
            _world = dist.get_world_size()
            if _world > 1:
                for _p in self.conf_head.parameters():
                    if _p.grad is not None:
                        dist.all_reduce(_p.grad, op=dist.ReduceOp.SUM)
                        _p.grad.div_(_world)

        # ---- ConfHead grad norm + separate clipping ----
        # Computed BEFORE the FSDP backbone clip (which no longer includes
        # ConfHead). Read directly from `self.conf_head` (unsharded replica).
        conf_grad_norm = torch.zeros((), device=generator_loss.device)
        if self.conf_head is not None:
            _sq = torch.zeros((), device=generator_loss.device)
            for _p in self.conf_head.parameters():
                if _p.grad is not None:
                    _sq = _sq + _p.grad.detach().float().pow(2).sum()
            conf_grad_norm = _sq.sqrt()
            if float(conf_grad_norm) > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.conf_head.parameters(), self.max_grad_norm_generator)

        generator_grad_norm = self.model.generator.clip_grad_norm_(
            self.max_grad_norm_generator)

        generator_log_dict.update({
            "generator_loss": generator_loss,
            "generator_grad_norm": generator_grad_norm,
            "conf_grad_norm": conf_grad_norm,
        })
        return generator_log_dict

    # ------------------------------------------------------------------
    def train(self):
        start_step = self.step
        while True:
            self.generator_optimizer.zero_grad(set_to_none=True)
            batch = next(self.dataloader)
            generator_log_dict = self.fwdbwd_one_step(batch)

            self.generator_optimizer.step()

            if self.generator_ema is not None:
                self.generator_ema.update(self.model.generator)

            self.step += 1

            if (self.step >= self.config.ema_start_step) and \
                    (self.generator_ema is None) and (self.config.ema_weight > 0):
                self.generator_ema = EMA_FSDP(
                    self.model.generator, decay=self.config.ema_weight,
                    ema_conf_head=self.ema_conf_head,
                )

            if (not self.config.no_save) and (self.step - start_step) > 0 \
                    and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            if self.eval_interval and self.step % self.eval_interval == 0:
                torch.cuda.empty_cache()
                self.evaluate()
                torch.cuda.empty_cache()

            if self.is_main_process:
                wandb_loss_dict = {
                    "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                    "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                }
                for k, v in generator_log_dict.items():
                    if v is None or not (k.startswith("opsd") or k.startswith("conf")):
                        continue
                    wandb_loss_dict[k] = v.float().mean().item() if torch.is_tensor(v) else float(v)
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
