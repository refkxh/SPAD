"""On-Policy Self-Distillation (OPSD / D-OPSD) model.

Post-trains a temporally-pruned (restricted-window) few-step causal STUDENT
against a frozen, un-pruned (full temporal attention) TEACHER using the
student's own on-policy roll-out. Pure self-distillation: no critic / DMD /
real_score, no external data — only an x0-space MSE between the student and
the teacher predictions on the student's own trajectory.

Reference: D-OPSD (https://arxiv.org/abs/2605.05204). The original D-OPSD
assigns one model two roles distinguished by context (a VLM context vs a text
context); here the two roles are distinguished by the temporal attention
pattern: the student uses restricted-window (pruned) attention, the teacher
uses full attention.

Design (confirmed with the user):
    * teacher = the FROZEN original non-pruned DMD checkpoint
      (`checkpoints/framewise/causal_forcing.pt`), full temporal attention.
    * student = same checkpoint, but with restricted-window attention
      (`restricted_layers` / `restricted_window`), trainable.
    * teacher and student have DIFFERENT weights → they do NOT share a KV
      cache (handled inside OPSDTrainingPipeline).
    * supervision: x0 MSE; modes "exit" (default, one teacher forward per
      block at the gradient-enabled exit step) or "all" (every denoising
      step).
"""

import torch
import torch.nn.functional as F
from typing import Tuple
import torch.distributed as dist

from model.base import BaseModel
from pipeline import OPSDTrainingPipeline
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class OPSD(BaseModel):
    def __init__(self, args, device):
        super().__init__(args, device)

        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.num_training_frames = getattr(args, "num_training_frames", 21)
        self.same_step_across_blocks = getattr(args, "same_step_across_blocks", True)
        self.last_step_only = getattr(args, "last_step_only", False)
        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        self.context_noise = getattr(args, "context_noise", 0)

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block
            self.teacher.model.num_frame_per_block = self.num_frame_per_block
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
            self.teacher.model.independent_first_frame = True

        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            # teacher runs under no_grad only; gradient checkpointing is
            # unnecessary for it.

        # OPSD supervision config.
        opsd_cfg = getattr(args, "opsd_loss", None)
        self.supervision_mode = (
            str(getattr(opsd_cfg, "supervision_mode", "exit")) if opsd_cfg is not None else "exit"
        )
        assert self.supervision_mode in ("exit", "all"), (
            f"opsd_loss.supervision_mode must be 'exit' or 'all', got {self.supervision_mode}"
        )
        # Per-iter training-mode probabilities (decided once per iter on rank 0
        # and broadcast). The top-level draw picks SELF SKIP-STEP distillation
        # with probability `skip_step_prob`; otherwise TEACHER temporal
        # distillation, which itself splits into teacher-forcing (prob
        # `teacher_rollout_prob`) vs student on-policy.
        #   - teacher_rollout_prob: 0 => pure student on-policy; 1 => always
        #     teacher-forcing (within the teacher-temporal branch).
        #   - skip_step_prob: 0 => never skip-step (fully backward compatible).
        self.teacher_rollout_prob = (
            float(getattr(opsd_cfg, "teacher_rollout_prob", 0.0)) if opsd_cfg is not None else 0.0
        )
        self.skip_step_prob = (
            float(getattr(opsd_cfg, "skip_step_prob", 0.0)) if opsd_cfg is not None else 0.0
        )
        # Self skip-step distillation knobs (forwarded to the pipeline).
        self.skip_step_keep_prob = (
            float(getattr(opsd_cfg, "skip_step_keep_prob", 0.5)) if opsd_cfg is not None else 0.5
        )
        self.skip_step_history = (
            str(getattr(opsd_cfg, "skip_step_history", "full")) if opsd_cfg is not None else "full"
        )
        # Bootstrap (teacher finite look-ahead) target for skip-step distillation.
        # When True, a supervised pruned step is supervised toward the teacher's
        # x0 obtained by FINE-stepping the teacher (from the student's own
        # latent) down to the grid point just above the student's landing — i.e.
        # "one student step == the merged effect of the teacher's skipped fine
        # steps" (true step compression). `skip_step_max_horizon` caps how many
        # fine steps may be merged (0 = no cap); smaller = less blur, weaker
        # compression. When False, falls back to the single-step matched target.
        self.skip_step_bootstrap = (
            bool(getattr(opsd_cfg, "skip_step_bootstrap", False)) if opsd_cfg is not None else False
        )
        self.skip_step_max_horizon = (
            int(getattr(opsd_cfg, "skip_step_max_horizon", 0)) if opsd_cfg is not None else 0
        )

        # ------------------------------------------------------------------
        # ConfHead / adaptive-denoising oracle (ported from the DMD stage).
        # When `conf_loss.enabled=True` (and `adaptive_denoising.enabled=True`
        # so the head is instantiated), the student trajectory collects a
        # gradient-carrying per-block confidence + an absolute endpoint-distance
        # oracle target, and an oracle MSE term is added to generator_loss after
        # `conf_warmup_steps`. When disabled (default), everything below is inert
        # and OPSD behaves exactly as before.
        conf_loss_cfg = getattr(args, "conf_loss", None)
        self.conf_loss_enabled = (
            bool(getattr(conf_loss_cfg, "enabled", False)) if conf_loss_cfg is not None else False
        )
        self.conf_warmup_steps = (
            int(getattr(conf_loss_cfg, "warmup_steps", 100)) if conf_loss_cfg is not None else 100
        )
        self.lambda_conf = (
            float(getattr(conf_loss_cfg, "lambda_conf", 1.0)) if conf_loss_cfg is not None else 1.0
        )
        oracle_cfg = getattr(conf_loss_cfg, "oracle", None) if conf_loss_cfg is not None else None
        self.conf_oracle_c_max_snap = (
            float(getattr(oracle_cfg, "c_max_snap", 1.0)) if oracle_cfg is not None else 1.0
        )
        self.conf_oracle_e_ref = (
            float(getattr(oracle_cfg, "e_ref", 0.06)) if oracle_cfg is not None else 0.06
        )
        self.conf_oracle_include_exit_step = (
            bool(getattr(oracle_cfg, "include_exit_step", False)) if oracle_cfg is not None else False
        )

        self.inference_pipeline: OPSDTrainingPipeline = None

    # ------------------------------------------------------------------
    def _initialize_models(self, args, device):
        """Build only the modules OPSD needs: a (trainable) pruned student, a
        (frozen) full-attention teacher, the text encoder, and the VAE.

        Unlike the DMD path, we do NOT build `real_score` (the 14B bidirectional
        teacher) or `fake_score` (the critic): OPSD is pure self-distillation.
        """
        self.iscausal = getattr(args, "causal", True)

        base_kwargs = dict(getattr(args, "model_kwargs", {}) or {})

        # ----- Student: restricted-window (temporal-pruned), trainable -----
        student_kwargs = dict(base_kwargs)
        if hasattr(args, "restricted_layers") and args.restricted_layers is not None:
            student_kwargs["restricted_layers"] = list(args.restricted_layers)
        if hasattr(args, "restricted_window"):
            student_kwargs["restricted_window"] = int(args.restricted_window)

        # Adaptive-denoising / ConfHead: ONLY the student carries the confidence
        # head (the frozen teacher operates on the full grid and never consumes
        # conf). Mirror `model/base.py`: flip `enable_conf_head=True` whenever
        # `adaptive_denoising.enabled` is set so the head is created and survives
        # FSDP wrap, and forward the head architecture kwargs.
        adaptive_cfg = getattr(args, "adaptive_denoising", None)
        adaptive_enabled = bool(getattr(adaptive_cfg, "enabled", False)) if adaptive_cfg is not None else False
        if adaptive_enabled:
            student_kwargs["enable_conf_head"] = True
            ch_cfg = getattr(adaptive_cfg, "conf_head", None)
            if ch_cfg is not None:
                if hasattr(ch_cfg, "t_emb_dim"):
                    student_kwargs["conf_head_t_emb_dim"] = int(ch_cfg.t_emb_dim)
                if hasattr(ch_cfg, "mlp_hidden"):
                    student_kwargs["conf_head_mlp_hidden"] = int(ch_cfg.mlp_hidden)
                if hasattr(ch_cfg, "init_bias"):
                    student_kwargs["conf_head_init_bias"] = float(ch_cfg.init_bias)
                if hasattr(ch_cfg, "conv_channels"):
                    student_kwargs["conf_head_conv_channels"] = tuple(
                        int(v) for v in ch_cfg.conv_channels
                    )

        self.generator = WanDiffusionWrapper(**student_kwargs, is_causal=self.iscausal)
        self.generator.model.requires_grad_(True)
        # The tiny ConfHead (when present) is trainable; the OPSD trainer keeps
        # it OUTSIDE FSDP (plain fp32 replica) and trains it with the oracle MSE.
        if getattr(self.generator, "conf_head", None) is not None:
            self.generator.conf_head.requires_grad_(True)

        # ----- Teacher: FULL temporal attention (no restricted layers), frozen -----
        # Crucially we do NOT forward `restricted_layers` / `restricted_window`
        # here, so the teacher keeps the original un-pruned causal attention.
        teacher_kwargs = dict(base_kwargs)
        self.teacher = WanDiffusionWrapper(**teacher_kwargs, is_causal=self.iscausal)
        self.teacher.model.requires_grad_(False)

        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    # ------------------------------------------------------------------
    def _initialize_inference_pipeline(self):
        self.inference_pipeline = OPSDTrainingPipeline(
            denoising_step_list=self.denoising_step_list,
            denoising_step_list_first_chunk=self.denoising_step_list_first_chunk,
            scheduler=self.scheduler,
            generator=self.generator,
            teacher=self.teacher,
            num_frame_per_block=self.num_frame_per_block,
            independent_first_frame=self.independent_first_frame,
            same_step_across_blocks=self.same_step_across_blocks,
            last_step_only=self.last_step_only,
            num_max_frames=self.num_training_frames,
            context_noise=self.context_noise,
            supervision_mode=self.supervision_mode,
            skip_step_keep_prob=self.skip_step_keep_prob,
            skip_step_history=self.skip_step_history,
            skip_step_bootstrap=self.skip_step_bootstrap,
            skip_step_max_horizon=self.skip_step_max_horizon,
            conf_loss_enabled=self.conf_loss_enabled,
            conf_oracle_c_max_snap=self.conf_oracle_c_max_snap,
            conf_oracle_e_ref=self.conf_oracle_e_ref,
            conf_oracle_include_exit_step=self.conf_oracle_include_exit_step,
        )

    # ------------------------------------------------------------------
    def _sample_training_mode(self) -> int:
        """Decide (consistently across all ranks) this iter's training mode.

        Returns an int: 0 = student on-policy (teacher temporal distill),
        1 = teacher-forcing (teacher temporal distill), 2 = self skip-step
        distillation. The draws are made on rank 0 and the resulting mode is
        broadcast so every rank runs an identical forward sequence (FSDP / NCCL
        collective alignment)."""
        mode = torch.zeros(1, device=self.device)
        if (not dist.is_initialized()) or dist.get_rank() == 0:
            if torch.rand(1, device=self.device).item() < self.skip_step_prob:
                m = 2
            elif torch.rand(1, device=self.device).item() < self.teacher_rollout_prob:
                m = 1
            else:
                m = 0
            mode = torch.full((1,), float(m), device=self.device)
        if dist.is_initialized():
            dist.broadcast(mode, src=0)
        return int(round(mode.item()))

    # ------------------------------------------------------------------
    def _run_generator(self, image_or_video_shape, conditional_dict: dict):
        """Run a roll-out and collect (student, target) supervision pairs.

        The per-iter mode (student on-policy / teacher-forcing / self skip-step)
        is sampled once and broadcast. Returns (output, pairs, conf_buffer, mode)."""
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()

        noise_shape = list(image_or_video_shape)
        # OPSD trains on a fixed number of frames (num_training_frames).
        num_generated_frames = self.num_training_frames
        assert num_generated_frames % self.num_frame_per_block == 0
        noise_shape[1] = num_generated_frames

        mode = self._sample_training_mode()

        noise = torch.randn(noise_shape, device=self.device, dtype=self.dtype)
        output, pairs, conf_buffer = self.inference_pipeline.inference_with_trajectory(
            noise=noise, mode=mode, **conditional_dict
        )
        return output, pairs, conf_buffer, mode

    # ------------------------------------------------------------------
    def _compute_conf_loss(self, conf_buffer):
        """Pure ABSOLUTE endpoint-distance oracle MSE for the ConfHead.

        Mirrors `model/dmd.py::_compute_conf_loss`. Each entry carries:
            - c_pred:   tensor (B, num_blocks_in_step) with grad w.r.t. ConfHead.
            - c_oracle: detached grid-aware progress target, same shape.
            - delta:    detached scalar err (logging only).
        Returns (loss, log_dict). Empty buffer -> (zero, {}) so wandb conf-*
        timesteps stay consistent with iters that actually had supervision.
        """
        if not conf_buffer:
            return torch.zeros((), device=self.device), {}

        c_preds = torch.cat([e["c_pred"].reshape(-1) for e in conf_buffer], dim=0)
        c_targets = torch.cat([e["c_oracle"].reshape(-1) for e in conf_buffer], dim=0)
        oracle_loss = F.mse_loss(c_preds.float(), c_targets.float(), reduction="mean")

        log_dict = {
            "conf_num_steps": len(conf_buffer),
            "conf_pred_mean": c_preds.detach().float().mean(),
            "conf_target_mean": c_targets.detach().float().mean(),
            "conf_loss_oracle": oracle_loss.detach(),
        }
        deltas = [e["delta"].float() for e in conf_buffer if "delta" in e]
        if deltas:
            log_dict["conf_oracle_delta_mean"] = torch.stack(deltas).mean()
        return oracle_loss, log_dict

    # ------------------------------------------------------------------
    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict = None,
        clean_latent: torch.Tensor = None,
        initial_latent: torch.Tensor = None,
        step: int = 0,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute the self-distillation loss.

        loss = mean over supervised steps of MSE(x0_student, target.detach()),
        where the target is the teacher's per-step prediction (student
        on-policy mode), the teacher's clean video block (teacher-roll-out /
        teacher-forcing mode), or the FROZEN teacher's full-grid x0 at the SAME
        timestep as the supervised pruned step (skip-step mode).
        """
        _, pairs, conf_buffer, mode = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
        )

        # opsd_mode: 0 = student on-policy, 1 = teacher-forcing, 2 = skip-step.
        mode_flag = float(mode)
        if len(pairs) == 0:
            # No supervised step this iter (should not happen for 21-frame
            # training). Return a zero loss connected to graph-free scalar.
            zero = torch.zeros((), device=self.device)
            return zero, {"opsd_num_steps": 0, "opsd_mode": mode_flag}

        loss = torch.zeros((), device=self.device)
        per_step_losses = []
        for entry in pairs:
            x0_s = entry["student"]
            x0_t = entry["teacher"]
            step_loss = F.mse_loss(x0_s.float(), x0_t.float(), reduction="mean")
            loss = loss + step_loss
            per_step_losses.append(step_loss.detach())
        loss = loss / len(pairs)

        # Per-step loss dispersion across supervised steps (blocks / denoising
        # steps). The mean of `per_step_losses` equals `loss` itself, so we log
        # the STD instead to surface how uneven the supervision is across steps
        # (a high std means some blocks/steps are far harder than others).
        per_step_stack = torch.stack(per_step_losses)
        per_step_std = (
            per_step_stack.std(unbiased=False)
            if per_step_stack.numel() > 1
            else torch.zeros((), device=self.device)
        )

        # Per-mode loss key (only the active mode is recorded this iter) so the
        # three distillation regimes can be charted separately in wandb.
        mode_loss_key = {
            0: "opsd_loss_student",
            1: "opsd_loss_teacher",
            2: "opsd_loss_skipstep",
        }[mode]

        log_dict = {
            "opsd_num_steps": len(pairs),
            "opsd_step_loss_std": per_step_std,
            # 0 = student on-policy, 1 = teacher-forcing, 2 = self skip-step.
            "opsd_mode": mode_flag,
            mode_loss_key: loss.detach(),
        }

        # ----- Optional ConfHead oracle loss (adaptive denoising) -----
        # Only active when `conf_loss.enabled` and only after
        # `conf_warmup_steps` of pure-distillation warmup. During warmup we
        # still compute the buffer (cheap) for logging but add 0 * conf_loss so
        # ConfHead gets no gradient yet. When the buffer is empty this iter
        # (e.g. mode 1, or exit at the first step) `_compute_conf_loss` returns
        # an empty log dict and we skip the conf-* keys so wandb timesteps stay
        # consistent.
        if self.conf_loss_enabled:
            conf_loss, conf_log = self._compute_conf_loss(conf_buffer)
            if conf_log:
                log_dict.update(conf_log)
                if step >= self.conf_warmup_steps:
                    loss = loss + self.lambda_conf * conf_loss
                    log_dict["conf_loss"] = conf_loss.detach()
                    log_dict["conf_loss_active"] = 1.0
                else:
                    log_dict["conf_loss"] = conf_loss.detach()
                    log_dict["conf_loss_active"] = 0.0

        return loss, log_dict
