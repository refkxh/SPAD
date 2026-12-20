"""On-Policy Self-Distillation (OPSD / D-OPSD) training rollout pipeline.

This pipeline implements the on-policy self-distillation rollout used to
post-train a temporally-pruned (restricted-window) few-step causal student
against a frozen, *un-pruned* (full temporal attention) teacher.

Key idea (adapted from D-OPSD, https://arxiv.org/abs/2605.05204):
    * The STUDENT (temporal-pruned, restricted_window=1 on selected layers)
      performs its own few-step causal roll-out — this is the "on-policy"
      part: the supervision points are sampled from the student's own
      trajectory, not from any external/GT data.
    * At each supervised denoising step, the frozen TEACHER (the original
      non-pruned checkpoint, full temporal attention) re-predicts x0 on the
      *same* noisy latent x_t, using the *same* generated clean history but
      with full temporal context.
    * The distillation loss is MSE(x0_student, x0_teacher.detach()).

Because the teacher and the student are two DIFFERENT sets of weights, they
CANNOT share a KV cache: each maintains its own. The teacher's KV cache is
built block-by-block from the student's generated frames (via teacher forward
passes at the context timestep), so the teacher always sees the student's
on-policy roll-out history but with its own (un-pruned) attention pattern.

Two supervision modes are supported (config `opsd_loss.supervision_mode`):
    * "exit"  (default): supervise only the gradient-enabled exit step of each
      block (one teacher forward per block, matching the DMD gradient budget).
    * "all":            supervise every denoising step of each block
      (D-OPSD style; more teacher forwards and more retained student graphs).

When `supervision_mode == "all"`, the trajectory is advanced with detached
predictions so that no gradient flows across denoising steps (per-step
detach, as in D-OPSD).
"""

from utils.wan_wrapper import WanDiffusionWrapper
from utils.scheduler import SchedulerInterface
from typing import List, Optional
import torch
import torch.distributed as dist


class OPSDTrainingPipeline:
    def __init__(self,
                 denoising_step_list: List[int],
                 scheduler: SchedulerInterface,
                 generator: WanDiffusionWrapper,
                 teacher: WanDiffusionWrapper,
                 num_frame_per_block: int = 1,
                 independent_first_frame: bool = False,
                 same_step_across_blocks: bool = True,
                 last_step_only: bool = False,
                 num_max_frames: int = 21,
                 context_noise: int = 0,
                 denoising_step_list_first_chunk: Optional[List[int]] = None,
                 supervision_mode: str = "exit",
                 skip_step_keep_prob: float = 0.5,
                 skip_step_history: str = "full",
                 skip_step_bootstrap: bool = False,
                 skip_step_max_horizon: int = 0,
                 # ----- ConfHead oracle (adaptive-denoising; ported from DMD) -----
                 conf_loss_enabled: bool = False,
                 conf_oracle_c_max_snap: float = 1.0,
                 conf_oracle_e_ref: float = 0.06,
                 conf_oracle_include_exit_step: bool = False,
                 **kwargs):
        super().__init__()
        self.scheduler = scheduler
        self.generator = generator
        self.teacher = teacher

        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            # remove the zero timestep (inference convention)
            self.denoising_step_list = self.denoising_step_list[:-1]

        self.denoising_step_list_first_chunk = denoising_step_list_first_chunk
        if (self.denoising_step_list_first_chunk is not None
                and self.denoising_step_list_first_chunk[-1] == 0):
            self.denoising_step_list_first_chunk = self.denoising_step_list_first_chunk[:-1]

        # Wan specific hyperparameters
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.independent_first_frame = independent_first_frame
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        self.kv_cache_size = num_max_frames * self.frame_seq_length

        assert supervision_mode in ("exit", "all"), (
            f"supervision_mode must be 'exit' or 'all', got {supervision_mode}"
        )
        self.supervision_mode = supervision_mode

        # Self skip-step distillation config (mode 2). `skip_step_keep_prob` is
        # the per-step keep probability for the intermediate grid timesteps
        # (index 0 / t=1000 is always kept since it is the chain entry).
        # `skip_step_history` selects which clean output refreshes the KV cache
        # for subsequent blocks: 'full' (the full-grid endpoint, stable) or
        # 'pruned' (the skip-step output, closer to deployment / on-policy).
        self.skip_step_keep_prob = float(skip_step_keep_prob)
        assert skip_step_history in ("full", "pruned"), (
            f"skip_step_history must be 'full' or 'pruned', got {skip_step_history}"
        )
        self.skip_step_history = skip_step_history
        # Bootstrap (teacher finite look-ahead) target — see `_teacher_lookahead`.
        self.skip_step_bootstrap = bool(skip_step_bootstrap)
        self.skip_step_max_horizon = int(skip_step_max_horizon)

        # ==================================================================
        # ConfHead oracle collection (adaptive-denoising; ported from DMD).
        # ==================================================================
        # When `conf_loss_enabled=True`, the student trajectory (block 1+) of
        # the on-policy (mode 0) and skip-step (mode 2) roll-outs requests a
        # GRADIENT-CARRYING per-block confidence from the student generator
        # (via `conf_head_with_grad=True`) at every non-exit step and caches the
        # detached intermediate x0. After the block's chain finishes we build
        # the ABSOLUTE endpoint-distance oracle, identical to the DMD
        # SelfForcingTrainingPipeline:
        #     err_i    = mean( (x0_at_step_i - x0_ref)^2 )    # x0_ref = student
        #                                                       x0 at the smallest
        #                                                       grid point
        #     p_i      = 1 - clamp(err_i / e_ref, 0, 1)        # in [0, 1]
        #     c_oracle = p_i * c_max_snap                      # in [0, c_max_snap]
        # The oracle target carries NO gradient (both operands detached), so it
        # never leaks into the student backbone; only ConfHead receives grad
        # (its input `pred_x0.detach()` is an autograd leaf). Block 0 is excluded
        # (it always runs the static full grid, like inference / DMD).
        self.conf_loss_enabled = bool(conf_loss_enabled)
        self.conf_oracle_c_max_snap = float(conf_oracle_c_max_snap)
        self.conf_oracle_e_ref = max(1.0e-8, float(conf_oracle_e_ref))
        self.conf_oracle_include_exit_step = bool(conf_oracle_include_exit_step)

        # per-model caches (NOT shared: teacher != student weights)
        self.kv_cache_student = None
        self.crossattn_cache_student = None
        self.kv_cache_teacher = None
        self.crossattn_cache_teacher = None

    # ------------------------------------------------------------------
    def generate_and_sync_list(self, num_items, num_denoising_steps, device):
        """Sample exit-flag indices on rank 0 and broadcast to all ranks so
        that every rank performs an identical number of forwards (required for
        FSDP / NCCL collective alignment)."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            indices = torch.randint(
                low=0, high=num_denoising_steps, size=(num_items,), device=device)
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_items, dtype=torch.long, device=device)
        if dist.is_initialized():
            dist.broadcast(indices, src=0)
        return indices.tolist()

    # ==================================================================
    # ConfHead oracle helpers (ported from SelfForcingTrainingPipeline)
    # ==================================================================
    def _run_student(self, noisy_input, conditional_dict, timestep, current_start,
                     grad: bool, want_conf: bool, current_num_frames: int):
        """Single STUDENT forward. Returns (x0, conf_or_None).

        ``grad``      -> autograd enabled for the backbone (supervised step).
        ``want_conf`` -> request a GRAD-carrying per-block conf even when the
                         backbone runs under ``no_grad`` (the wrapper wraps the
                         ConfHead call in ``enable_grad`` and feeds it
                         ``pred_x0.detach()``, so grad reaches ConfHead only).
        """
        kwargs = dict(
            noisy_image_or_video=noisy_input,
            conditional_dict=conditional_dict,
            timestep=timestep,
            kv_cache=self.kv_cache_student,
            crossattn_cache=self.crossattn_cache_student,
            current_start=current_start,
        )
        if want_conf:
            kwargs["return_conf"] = True
            kwargs["conf_head_with_grad"] = True
            kwargs["num_frame_per_block"] = current_num_frames
        if grad:
            out = self.generator(**kwargs)
        else:
            with torch.no_grad():
                out = self.generator(**kwargs)
        if want_conf and len(out) == 3:
            return out[1], out[2]
        return out[1], None

    def _collect_conf(self, conf, x0_at_step, t_cur, block_index,
                      conf_buffer, conf_block_start_indices):
        """Cache one (c_pred, x0_at_step) entry for the later oracle back-fill."""
        if not (self.conf_loss_enabled and conf is not None
                and conf.requires_grad and block_index > 0):
            return
        if int(block_index) not in conf_block_start_indices:
            conf_block_start_indices[int(block_index)] = len(conf_buffer)
        conf_buffer.append({
            "c_pred": conf,                       # (B, num_blocks_in_step), grad
            "t_cur": int(t_cur),
            "block_index": int(block_index),
            "x0_at_step": x0_at_step.detach(),    # detached intermediate x0
        })

    @torch.no_grad()
    def _student_x0_ref(self, x0_cur, t_cur, block_eps_last,
                        batch_size, current_num_frames, current_start,
                        device, conditional_dict):
        """Return the student's most-refined x0 = its prediction at the SMALLEST
        grid point. Reuses ``x0_cur`` when the chain already landed there;
        otherwise runs ONE isolated no_grad student forward at the smallest grid
        point (re-noising from ``x0_cur``). This extra forward only feeds the
        ConfHead oracle: it carries no grad and overwrites only the transient KV
        at ``current_start`` (idempotent w.r.t. the cache end indices)."""
        t_min_grid = int(min(int(v) for v in self.denoising_step_list))
        if int(t_cur) == t_min_grid:
            return x0_cur.detach()
        eps = (block_eps_last if block_eps_last is not None
               else torch.randn_like(x0_cur.flatten(0, 1)))
        ref_noisy = self.scheduler.add_noise(
            x0_cur.detach().flatten(0, 1),
            eps,
            t_min_grid * torch.ones(
                [batch_size * current_num_frames], device=device, dtype=torch.long)
        ).unflatten(0, x0_cur.shape[:2])
        ref_ts = torch.ones(
            [batch_size, current_num_frames], device=device, dtype=torch.int64) * t_min_grid
        _, x0_ref = self.generator(
            noisy_image_or_video=ref_noisy,
            conditional_dict=conditional_dict,
            timestep=ref_ts,
            kv_cache=self.kv_cache_student,
            crossattn_cache=self.crossattn_cache_student,
            current_start=current_start,
        )
        return x0_ref.detach()

    def _backfill_conf_oracle(self, conf_buffer, conf_block_start_indices,
                              block_index, x0_ref):
        """Compute c_oracle = (1 - clamp(err/e_ref, 0, 1)) * c_max_snap for every
        pending entry of this block, where err = mean((x0_at_step - x0_ref)^2).
        Both operands are detached -> the target carries NO gradient."""
        if not (self.conf_loss_enabled and block_index > 0
                and int(block_index) in conf_block_start_indices):
            return
        start_idx = conf_block_start_indices[int(block_index)]
        e_ref = self.conf_oracle_e_ref
        for ent in conf_buffer[start_idx:]:
            if "x0_at_step" not in ent:
                continue
            x0_step = ent.pop("x0_at_step")
            err = ((x0_step.float() - x0_ref.float()) ** 2).mean().detach()
            ent["delta"] = err
            p = (1.0 - (err / e_ref).clamp(0.0, 1.0)).detach()
            c_oracle_val = p * self.conf_oracle_c_max_snap
            ent["c_oracle"] = torch.full_like(
                ent["c_pred"], float(c_oracle_val)).detach()

    # ------------------------------------------------------------------
    def inference_with_trajectory(
        self,
        noise: torch.Tensor,
        clean_image_or_video: torch.Tensor = None,  # unused (kept for signature parity)
        initial_latent: Optional[torch.Tensor] = None,
        mode: int = 0,
        **conditional_dict,
    ):
        """Dispatch between the three OPSD roll-out modes (selected by `mode`).

        - mode == 0 (student on-policy, default): the student generates its own
          (pruned) trajectory and the teacher re-predicts x0 on the student's
          noisy latents (full attention). The supervision target is the
          teacher's per-step prediction. (See `_student_onpolicy`.)
        - mode == 1 (teacher roll-out + teacher-forcing): the frozen teacher
          first generates the COMPLETE video V (full attention). The student is
          then supervised, block by block, to reproduce V while being
          TEACHER-FORCED on the teacher's clean history. The supervision target
          is V itself. (See `_teacher_rollout_distill`.)
        - mode == 2 (skip-step distillation toward the teacher): for each block
          the FROZEN teacher runs the FULL grid (no grad), recording its x0 at
          every grid index; the student then runs a RANDOMLY PRUNED grid (keep
          t=1000, drop the rest by `skip_step_keep_prob`) and its
          gradient-enabled prediction at a step is supervised to match the
          teacher's x0 at the SAME timestep. (See `_self_skipstep_distill`.)

        Returns (all modes):
            output: [B, F, C, H, W] student final x0 video (grad-carrying at
                    supervised exit steps).
            pairs:  list of dicts, each with:
                      'student': x0 prediction (grad), shape [B, f, C, H, W]
                      'teacher': target (detached), same shape
            conf_buffer: list of ConfHead oracle entries (empty unless
                      `conf_loss_enabled`; never populated by mode 1, which has
                      no per-step student trajectory).
        """
        assert initial_latent is None, "OPSD currently supports T2V only (no initial_latent)."
        if mode == 1:
            output, pairs = self._teacher_rollout_distill(noise, **conditional_dict)
            return output, pairs, []
        if mode == 2:
            return self._self_skipstep_distill(noise, **conditional_dict)
        return self._student_onpolicy(noise, **conditional_dict)

    # ------------------------------------------------------------------
    def _student_onpolicy(self, noise: torch.Tensor, **conditional_dict):
        """STUDENT on-policy roll-out; teacher re-predicts at supervised steps."""
        batch_size, num_frames, num_channels, height, width = noise.shape
        assert num_frames % self.num_frame_per_block == 0
        num_blocks = num_frames // self.num_frame_per_block

        num_output_frames = num_frames
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device, dtype=noise.dtype
        )

        # Step 1: init separate caches for student and teacher
        self.kv_cache_student, self.crossattn_cache_student = self._init_caches(
            batch_size, noise.dtype, noise.device)
        self.kv_cache_teacher, self.crossattn_cache_teacher = self._init_caches(
            batch_size, noise.dtype, noise.device)

        all_num_frames = [self.num_frame_per_block] * num_blocks
        num_denoising_steps = len(self.denoising_step_list)

        # Sample one exit flag per block (broadcast). When same_step_across_blocks
        # is True all blocks share the first sample.
        exit_flags = self.generate_and_sync_list(
            len(all_num_frames), num_denoising_steps, device=noise.device)

        start_gradient_frame_index = num_output_frames - 21

        pairs: List[dict] = []
        # ConfHead oracle buffer (block 1+ non-exit steps); empty when disabled.
        conf_buffer: List[dict] = []
        conf_block_start_indices: dict = {}
        current_start_frame = 0

        for block_index, current_num_frames in enumerate(all_num_frames):
            noisy_input = noise[:, current_start_frame:current_start_frame + current_num_frames]

            current_denoising_list = (
                self.denoising_step_list_first_chunk
                if block_index == 0 and self.denoising_step_list_first_chunk is not None
                else self.denoising_step_list
            )
            if self.same_step_across_blocks:
                current_exit_flag_index = exit_flags[0]
            else:
                current_exit_flag_index = exit_flags[block_index]
            current_exit_flag_index = min(
                current_exit_flag_index, len(current_denoising_list) - 1)

            # Gradient is only enabled for blocks within the last-21-frame
            # window (for 21-frame training this is every block).
            grad_enabled_block = current_start_frame >= start_gradient_frame_index

            current_start = current_start_frame * self.frame_seq_length
            denoised_pred = None
            last_timestep = None
            exit_timestep = None

            for index, current_timestep in enumerate(current_denoising_list):
                is_exit = (index == current_exit_flag_index)
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device, dtype=torch.int64) * current_timestep
                last_timestep = timestep

                supervise_this_step = grad_enabled_block and (
                    self.supervision_mode == "all" or is_exit
                )
                # Collect ConfHead oracle at NON-exit steps of block 1+ only
                # (block 0 runs the static grid, like inference / DMD).
                want_conf = (
                    self.conf_loss_enabled and block_index > 0 and not is_exit
                )

                # ----- Student forward (grad on supervised steps; grad-carrying
                # conf when requested even under no_grad) -----
                denoised_pred, conf = self._run_student(
                    noisy_input, conditional_dict, timestep, current_start,
                    grad=supervise_this_step, want_conf=want_conf,
                    current_num_frames=current_num_frames,
                )
                if supervise_this_step:
                    # ----- Teacher forward (full attention, no grad) -----
                    with torch.no_grad():
                        _, denoised_pred_teacher = self.teacher(
                            noisy_image_or_video=noisy_input,
                            conditional_dict=conditional_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache_teacher,
                            crossattn_cache=self.crossattn_cache_teacher,
                            current_start=current_start,
                        )
                    pairs.append({
                        "student": denoised_pred,
                        "teacher": denoised_pred_teacher.detach(),
                    })
                # Cache conf entry (back-filled with c_oracle after the block).
                self._collect_conf(
                    conf, denoised_pred, current_timestep, block_index,
                    conf_buffer, conf_block_start_indices)

                if is_exit:
                    exit_timestep = int(current_timestep)
                    break

                # Advance the trajectory. Detach so that no gradient flows
                # across denoising steps (per-step detach, D-OPSD style).
                next_timestep = current_denoising_list[index + 1]
                with torch.no_grad():
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.detach().flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_timestep * torch.ones(
                            [batch_size * current_num_frames],
                            device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])

            # ----- ConfHead oracle back-fill (absolute endpoint distance) -----
            # Reference = the student's x0 at the smallest grid point (reuse the
            # exit x0 when it already landed there, else one isolated no_grad
            # forward). Done before the cache refresh so the transient KV write
            # is overwritten by the clean-context refresh below.
            if self.conf_loss_enabled and block_index > 0 \
                    and int(block_index) in conf_block_start_indices:
                x0_ref = self._student_x0_ref(
                    denoised_pred, exit_timestep, None,
                    batch_size, current_num_frames, current_start,
                    noise.device, conditional_dict)
                self._backfill_conf_oracle(
                    conf_buffer, conf_block_start_indices, block_index, x0_ref)

            # Step 3.2: record the student's block output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: refresh BOTH caches with the (student-generated) clean
            # context so subsequent blocks attend to the same on-policy history.
            context_timestep = torch.ones_like(last_timestep) * self.context_noise
            with torch.no_grad():
                ctx_input = self.scheduler.add_noise(
                    denoised_pred.detach().flatten(0, 1),
                    torch.randn_like(denoised_pred.flatten(0, 1)),
                    context_timestep.flatten(0, 1) * torch.ones(
                        [batch_size * current_num_frames],
                        device=noise.device, dtype=torch.long)
                ).unflatten(0, denoised_pred.shape[:2])

                # student cache refresh
                self.generator(
                    noisy_image_or_video=ctx_input,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache_student,
                    crossattn_cache=self.crossattn_cache_student,
                    current_start=current_start,
                )
                # teacher cache refresh (runs for EVERY block so the teacher
                # cache always carries the full clean history, even for blocks
                # that produced no supervised forward).
                self.teacher(
                    noisy_image_or_video=ctx_input,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache_teacher,
                    crossattn_cache=self.crossattn_cache_teacher,
                    current_start=current_start,
                )

            current_start_frame += current_num_frames

        return output, pairs, conf_buffer

    # ==================================================================
    # Self skip-step distillation (student vs its own full-grid endpoint)
    # ==================================================================
    def _sample_keep_mask(self, num_steps: int, device):
        """Sample a keep-mask over the denoising grid indices (broadcast).

        Index 0 (t=1000, the chain entry / block noise level) is ALWAYS kept;
        indices 1..num_steps-1 are kept independently with
        `skip_step_keep_prob`. The mask is drawn on rank 0 and broadcast so
        every rank runs an identical number of student forwards (FSDP / NCCL
        collective alignment)."""
        mask = torch.ones(num_steps, dtype=torch.long, device=device)
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0 and num_steps > 1:
            mask[1:] = (torch.rand(num_steps - 1, device=device)
                        < self.skip_step_keep_prob).long()
        if dist.is_initialized():
            dist.broadcast(mask, src=0)
        return mask.tolist()

    @torch.no_grad()
    def _teacher_lookahead(self, x_t, start_idx, target_idx, full_grid, block_eps,
                           batch_size, current_num_frames, current_start,
                           device, conditional_dict):
        """Bootstrap target: FINE-step the FROZEN teacher from the student's own
        latent ``x_t`` (at grid index ``start_idx``) down to ``target_idx`` and
        return the teacher's x0 prediction there (no grad).

        ``target_idx == start_idx`` -> a single teacher forward (== the matched
        single-step target, mode-0-like). ``target_idx > start_idx`` -> the
        teacher takes (target_idx - start_idx) fine steps, so the student's ONE
        big jump is supervised toward the merged effect of the teacher's skipped
        fine steps (step compression). Stays on-policy because the look-ahead
        starts from the student's exact latent and reads the (shared) student
        history in the teacher cache."""
        y = x_t
        cur = start_idx
        x0_tea = None
        while True:
            timestep = torch.ones(
                [batch_size, current_num_frames],
                device=device, dtype=torch.int64) * full_grid[cur]
            _, x0_tea = self.teacher(
                noisy_image_or_video=y,
                conditional_dict=conditional_dict,
                timestep=timestep,
                kv_cache=self.kv_cache_teacher,
                crossattn_cache=self.crossattn_cache_teacher,
                current_start=current_start,
            )
            if cur >= target_idx:
                break
            next_t = full_grid[cur + 1]
            y = self.scheduler.add_noise(
                x0_tea.flatten(0, 1),
                block_eps[cur + 1],
                next_t * torch.ones(
                    [batch_size * current_num_frames],
                    device=device, dtype=torch.long)
            ).unflatten(0, x0_tea.shape[:2])
            cur += 1
        return x0_tea

    def _self_skipstep_distill(self, noise: torch.Tensor, **conditional_dict):
        """Skip-step distillation toward the FROZEN TEACHER's full-grid output.

        For every block:
          (a) the STUDENT runs a RANDOMLY PRUNED grid (keep index 0 / t=1000,
              drop the rest by ``skip_step_keep_prob``, its own KV cache),
              SKIPPING intermediate denoising steps;
          (b) at the supervised step the frozen TEACHER re-predicts x0 on the
              student's OWN current latent ``x_t`` (same timestep), and that
              prediction is the target -- exactly like ``_student_onpolicy``.
              The student therefore learns to reproduce, from a latent reached
              with FEWER steps, the teacher's denoising of that SAME latent.
        Matched input (teacher predicts on the student's exact latent) is
        essential: the student's skip-reached x_t differs from the teacher's
        full-grid x_t at the same t, so targeting the teacher prediction made
        from a DIFFERENT latent would be unreachable and the MSE would regress
        to the conditional mean -> blur.

        (The teacher's full-grid endpoint is still rolled out when
        ``skip_step_history == 'full'`` to provide a clean teacher-forcing
        history frame; it is NOT used as the loss target.)

        FIRST CHUNK (block 0) NEVER SKIPS: it always runs the complete grid like
        the teacher (mirrors DMD's ``denoising_step_list_first_chunk``). The
        first frame has no history and conditions every later frame, so it keeps
        the full denoising budget; only blocks >= 1 use the pruned grid.

        NOTE: the target is the FROZEN teacher (not the live student), so there
        is a fixed anchor — this avoids the degenerate "model chases its own
        moving output" collapse that a live-self target suffers from.

        Both caches are refreshed with the SAME clean frames each block, so the
        teacher computes its target on the SAME conditioning history the student
        is on (only the K/V projection differs, since weights differ). The
        teacher therefore re-predicts on the student's actual rollout
        (on-policy), like ``_student_onpolicy``; without this the two videos
        would drift apart and the per-pixel MSE target would be invalid.
        ``skip_step_history`` picks the shared frames: 'pruned' (the student's
        own skip-step output -> on-policy, deployment-matched) or 'full' (the
        teacher's clean full-grid frames -> teacher-forcing, more stable).

        Repeated forwards at the same ``current_start`` only overwrite that
        block's transient K/V (idempotent w.r.t. the cache end indices — see
        ``wan/modules/causal_model.py``); the block's persistent history is set
        by the final clean-context refresh.
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        assert num_frames % self.num_frame_per_block == 0
        num_blocks = num_frames // self.num_frame_per_block

        output = torch.zeros_like(noise)

        # Separate caches: teacher (target rollout) and student (pruned chain)
        # have different weights and CANNOT share a KV cache.
        self.kv_cache_student, self.crossattn_cache_student = self._init_caches(
            batch_size, noise.dtype, noise.device)
        self.kv_cache_teacher, self.crossattn_cache_teacher = self._init_caches(
            batch_size, noise.dtype, noise.device)

        all_num_frames = [self.num_frame_per_block] * num_blocks
        full_grid = self.denoising_step_list
        K = len(full_grid)

        # One keep-mask + one exit-flag shared across blocks (broadcast).
        keep_mask = self._sample_keep_mask(K, noise.device)
        pruned_idx = [i for i in range(K) if keep_mask[i]]
        num_pruned = len(pruned_idx)
        exit_flags = self.generate_and_sync_list(
            len(all_num_frames), num_pruned, device=noise.device)

        start_gradient_frame_index = num_frames - 21

        pairs: List[dict] = []
        # ConfHead oracle buffer (block 1+ non-exit pruned steps); empty when
        # disabled.
        conf_buffer: List[dict] = []
        conf_block_start_indices: dict = {}
        current_start_frame = 0
        for block_index, current_num_frames in enumerate(all_num_frames):
            noisy_block = noise[:, current_start_frame:current_start_frame + current_num_frames]
            current_start = current_start_frame * self.frame_seq_length
            grad_enabled_block = current_start_frame >= start_gradient_frame_index

            # Pre-sample one re-noising noise per grid index (index j is the
            # noise used when re-noising x0 DOWN TO grid timestep j). Shared by
            # both chains -> couples the trajectories.
            flat_shape = noisy_block.flatten(0, 1).shape
            block_eps = [None] + [
                torch.randn(flat_shape, device=noise.device, dtype=noise.dtype)
                for _ in range(K - 1)
            ]

            # ---- (a) Optional teacher full-grid roll-out (no grad) ----
            # ONLY needed to provide a clean teacher-forcing history frame when
            # skip_step_history == 'full'. It is NOT the loss target (the target
            # is a matched-input teacher re-prediction at the supervised step,
            # see below). In 'pruned' mode we skip it entirely (saves K teacher
            # forwards/block); the teacher cache history is then built solely by
            # the per-block clean-context refresh.
            x0_full_target = None
            if self.skip_step_history == "full":
                with torch.no_grad():
                    x_t = noisy_block
                    x0_full = None
                    for j in range(K):
                        timestep = torch.ones(
                            [batch_size, current_num_frames],
                            device=noise.device, dtype=torch.int64) * full_grid[j]
                        _, x0_full = self.teacher(
                            noisy_image_or_video=x_t,
                            conditional_dict=conditional_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache_teacher,
                            crossattn_cache=self.crossattn_cache_teacher,
                            current_start=current_start,
                        )
                        if j < K - 1:
                            next_t = full_grid[j + 1]
                            x_t = self.scheduler.add_noise(
                                x0_full.flatten(0, 1),
                                block_eps[j + 1],
                                next_t * torch.ones(
                                    [batch_size * current_num_frames],
                                    device=noise.device, dtype=torch.long)
                            ).unflatten(0, x0_full.shape[:2])
                    x0_full_target = x0_full.detach()

            # ---- (b) PRUNED chain (grad at exit) -> x0_pruned ----
            # The FIRST chunk (block 0) NEVER skips: it always runs the COMPLETE
            # grid, like the teacher (mirrors DMD's `denoising_step_list_first
            # _chunk`). The first frame has no history and seeds every later
            # frame, so it gets the full denoising budget; only blocks >= 1 use
            # the randomly pruned grid.
            if block_index == 0:
                block_grid = list(range(K))     # full grid, no skipping
                block_exit = K - 1              # run all steps, supervise endpoint
            else:
                block_grid = pruned_idx
                if self.same_step_across_blocks:
                    block_exit = exit_flags[0]
                else:
                    block_exit = exit_flags[block_index]
                block_exit = min(block_exit, len(block_grid) - 1)
            num_block_steps = len(block_grid)

            x_t = noisy_block
            x0_pruned = None
            last_grid_t = None
            for p, grid_j in enumerate(block_grid):
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device, dtype=torch.int64) * full_grid[grid_j]
                is_exit = (p == block_exit)
                supervise_this_step = grad_enabled_block and (
                    self.supervision_mode == "all" or is_exit
                )
                # Collect ConfHead oracle at NON-exit pruned steps of block 1+.
                want_conf = (
                    self.conf_loss_enabled and block_index > 0 and not is_exit
                )
                last_grid_t = int(full_grid[grid_j])
                if supervise_this_step:
                    x0_pruned, conf = self._run_student(
                        x_t, conditional_dict, timestep, current_start,
                        grad=True, want_conf=want_conf,
                        current_num_frames=current_num_frames,
                    )
                    # Target: ALWAYS computed from the STUDENT's OWN current
                    # latent x_t (on-policy, matched input -> no mean-regression
                    # blur, mirrors `_student_onpolicy`).
                    #   - bootstrap OFF: single teacher forward at x_t (the
                    #     student just learns to clone the teacher's per-step
                    #     denoiser on pruned latents; no real step compression).
                    #   - bootstrap ON : the teacher FINE-steps from x_t down to
                    #     the grid point just above the student's landing (the
                    #     next kept index), so the student's ONE jump is
                    #     supervised toward the merged effect of the teacher's
                    #     skipped fine steps (true compression). max_horizon caps
                    #     the merge depth to bound blur.
                    if self.skip_step_bootstrap:
                        if p < num_block_steps - 1:
                            target_idx = block_grid[p + 1] - 1   # just above landing
                        else:
                            target_idx = grid_j                  # last step: matched
                        if self.skip_step_max_horizon > 0:
                            target_idx = min(target_idx, grid_j + self.skip_step_max_horizon)
                        with torch.no_grad():
                            x0_teacher = self._teacher_lookahead(
                                x_t, grid_j, target_idx, full_grid, block_eps,
                                batch_size, current_num_frames, current_start,
                                noise.device, conditional_dict)
                    else:
                        with torch.no_grad():
                            _, x0_teacher = self.teacher(
                                noisy_image_or_video=x_t,
                                conditional_dict=conditional_dict,
                                timestep=timestep,
                                kv_cache=self.kv_cache_teacher,
                                crossattn_cache=self.crossattn_cache_teacher,
                                current_start=current_start,
                            )
                    pairs.append({
                        "student": x0_pruned,
                        "teacher": x0_teacher.detach(),
                    })
                else:
                    x0_pruned, conf = self._run_student(
                        x_t, conditional_dict, timestep, current_start,
                        grad=False, want_conf=want_conf,
                        current_num_frames=current_num_frames,
                    )

                # Cache conf entry (back-filled with c_oracle after the chain).
                self._collect_conf(
                    conf, x0_pruned, full_grid[grid_j], block_index,
                    conf_buffer, conf_block_start_indices)

                # Plan B: do NOT early-exit the rollout. Even in 'exit' mode
                # (where only the sampled step carries grad) keep running the
                # pruned chain — no_grad after the supervised step — down to the
                # lowest kept t. This way the KV cache is refreshed with the
                # CLEAN final pruned frame (matching deployment, which always
                # runs to the lowest t), instead of a coarse random-exit frame
                # that would build a blurry history. Only the supervised step
                # contributes gradient; the trailing steps are no_grad.
                if p == num_block_steps - 1:
                    break

                next_grid_j = block_grid[p + 1]
                next_t = full_grid[next_grid_j]
                with torch.no_grad():
                    x_t = self.scheduler.add_noise(
                        x0_pruned.detach().flatten(0, 1),
                        block_eps[next_grid_j],
                        next_t * torch.ones(
                            [batch_size * current_num_frames],
                            device=noise.device, dtype=torch.long)
                    ).unflatten(0, x0_pruned.shape[:2])

            # ----- ConfHead oracle back-fill (absolute endpoint distance) -----
            # Reference = the student's x0 at the smallest grid point. The Plan-B
            # chain above already ran to the lowest KEPT t (`last_grid_t`); if
            # that equals the smallest grid point we reuse `x0_pruned`, else one
            # isolated no_grad student forward lands there. Coupled to the chain
            # via the smallest grid point's pre-sampled noise.
            if self.conf_loss_enabled and block_index > 0 \
                    and int(block_index) in conf_block_start_indices:
                x0_ref = self._student_x0_ref(
                    x0_pruned, last_grid_t, block_eps[K - 1],
                    batch_size, current_num_frames, current_start,
                    noise.device, conditional_dict)
                self._backfill_conf_oracle(
                    conf_buffer, conf_block_start_indices, block_index, x0_ref)

            # Report this block's clean output (teacher endpoint if rolled out,
            # else the student's final pruned frame). Cosmetic only (unused in
            # the loss).
            block_out = x0_full_target if x0_full_target is not None else x0_pruned.detach()
            output[:, current_start_frame:current_start_frame + current_num_frames] = block_out

            # ---- clean-context refresh (history for subsequent blocks) ----
            # CRITICAL (valid supervision): the teacher TARGET and the student
            # prediction must be conditioned on the SAME history, otherwise the
            # per-pixel MSE compares two different videos. We therefore refresh
            # BOTH caches with the SAME clean frames (same input -> identical
            # history; each model still projects its own K/V with its own
            # weights). The teacher thus re-predicts on the student's actual
            # rollout (on-policy), exactly like `_student_onpolicy`.
            #   skip_step_history == 'pruned' -> the student's FINAL (lowest-t)
            #     pruned frame (on-policy, deployment-matched, and clean thanks
            #     to the Plan-B run-to-the-end above);
            #   skip_step_history == 'full'   -> the teacher's clean full-grid
            #     frames (teacher-forcing, more stable).
            refresh_src = (
                x0_full_target if self.skip_step_history == "full"
                else x0_pruned.detach()
            )
            context_timestep = torch.ones(
                [batch_size, current_num_frames],
                device=noise.device, dtype=torch.int64) * self.context_noise
            with torch.no_grad():
                ctx_input = self.scheduler.add_noise(
                    refresh_src.flatten(0, 1),
                    torch.randn_like(refresh_src.flatten(0, 1)),
                    context_timestep.flatten(0, 1) * torch.ones(
                        [batch_size * current_num_frames],
                        device=noise.device, dtype=torch.long)
                ).unflatten(0, refresh_src.shape[:2])
                # teacher cache refresh (SAME frames as the student -> identical
                # conditioning history for the next block's target).
                self.teacher(
                    noisy_image_or_video=ctx_input,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache_teacher,
                    crossattn_cache=self.crossattn_cache_teacher,
                    current_start=current_start,
                )
                # student cache refresh (same frames).
                self.generator(
                    noisy_image_or_video=ctx_input,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache_student,
                    crossattn_cache=self.crossattn_cache_student,
                    current_start=current_start,
                )

            current_start_frame += current_num_frames

        return output, pairs, conf_buffer

    # ==================================================================
    # Teacher roll-out + teacher-forcing distillation
    # ==================================================================
    @torch.no_grad()
    def _teacher_full_rollout(self, noise: torch.Tensor, **conditional_dict) -> torch.Tensor:
        """Run the FROZEN teacher (full temporal attention) to generate the
        complete clean video V via the standard few-step causal roll-out.

        Each block runs the full denoising schedule (exit at the last step) so
        the teacher produces its best-quality output. Returns V with shape
        [B, F, C, H, W] (no grad).
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        num_blocks = num_frames // self.num_frame_per_block

        V = torch.zeros_like(noise)
        kv_cache, crossattn_cache = self._init_caches(batch_size, noise.dtype, noise.device)

        num_denoising_steps = len(self.denoising_step_list)
        current_start_frame = 0
        for block_index in range(num_blocks):
            current_num_frames = self.num_frame_per_block
            current_start = current_start_frame * self.frame_seq_length
            current_denoising_list = (
                self.denoising_step_list_first_chunk
                if block_index == 0 and self.denoising_step_list_first_chunk is not None
                else self.denoising_step_list
            )
            noisy_input = noise[:, current_start_frame:current_start_frame + current_num_frames]
            denoised_pred = None
            last_timestep = None
            for index, current_timestep in enumerate(current_denoising_list):
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device, dtype=torch.int64) * current_timestep
                last_timestep = timestep
                _, denoised_pred = self.teacher(
                    noisy_image_or_video=noisy_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start=current_start,
                )
                if index < len(current_denoising_list) - 1:
                    next_timestep = current_denoising_list[index + 1]
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_timestep * torch.ones(
                            [batch_size * current_num_frames],
                            device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])

            V[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Clean-context refresh: write the teacher's clean output for this
            # block into the teacher cache so subsequent blocks attend to it.
            context_timestep = torch.ones_like(last_timestep) * self.context_noise
            ctx_input = self.scheduler.add_noise(
                denoised_pred.flatten(0, 1),
                torch.randn_like(denoised_pred.flatten(0, 1)),
                context_timestep.flatten(0, 1) * torch.ones(
                    [batch_size * current_num_frames],
                    device=noise.device, dtype=torch.long)
            ).unflatten(0, denoised_pred.shape[:2])
            self.teacher(
                noisy_image_or_video=ctx_input,
                conditional_dict=conditional_dict,
                timestep=context_timestep,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
            )
            current_start_frame += current_num_frames

        return V

    def _sample_tf_timestep(self, batch_size, num_frames, device):
        """Sample one few-step grid timestep per BLOCK (shared within a block),
        broadcast across ranks. Returns a [B, F] timestep tensor (warped grid
        values), matching the layout `WanDiffusionWrapper.forward` expects."""
        num_blocks = num_frames // self.num_frame_per_block
        K = len(self.denoising_step_list)
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            block_idx = torch.randint(0, K, (batch_size, num_blocks), device=device)
        else:
            block_idx = torch.empty((batch_size, num_blocks), dtype=torch.long, device=device)
        if dist.is_initialized():
            dist.broadcast(block_idx, src=0)
        grid = self.denoising_step_list.to(device)            # [K] warped grid
        block_t = grid[block_idx]                              # [B, num_blocks]
        timestep = block_t.repeat_interleave(self.num_frame_per_block, dim=1)  # [B, F]
        return timestep

    def _teacher_rollout_distill(self, noise: torch.Tensor, **conditional_dict):
        """Teacher-rollout + teacher-forcing distillation (EFFICIENT, single
        forward — mirrors the AR teacher-forcing training in model/diffusion.py).

        Phase 1: the frozen teacher autoregressively generates the COMPLETE
        clean video V (no grad; this generation is inherently sequential).

        Phase 2: the student reproduces V with ONE full-sequence forward using
        the teacher-forcing flex-attention mask (the `clean_x` path), instead
        of a per-block sequential KV-cache roll-out:
            * sample one few-step grid timestep per block,
            * add noise to V at that timestep -> noisy_V,
            * x0_student = generator(noisy_V, clean_x=V)  # single forward;
              each (noisy) block attends to strictly-earlier CLEAN blocks of V
              (teacher forcing) on the un-pruned layers, and within its window
              on the restricted layers — all handled by `_forward_train`.
            * target = V.
        This replaces ~(2 * num_blocks) sequential forwards with a single
        forward, matching the efficiency of the AR teacher-forcing trainer.
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        assert num_frames % self.num_frame_per_block == 0

        # ----- Phase 1: teacher full roll-out (autoregressive, no grad) -----
        V = self._teacher_full_rollout(noise, **conditional_dict)
        V = V.detach()

        # ----- Phase 2: single-pass teacher-forcing supervision -----
        timestep = self._sample_tf_timestep(batch_size, num_frames, noise.device)
        noisy_V = self.scheduler.add_noise(
            V.flatten(0, 1),
            torch.randn_like(V.flatten(0, 1)),
            timestep.flatten(0, 1)
        ).unflatten(0, (batch_size, num_frames))

        # Single full-sequence forward with the teacher-forcing mask. clean_x=V
        # provides the (clean) teacher history; aug_t=None keeps the context
        # clean (consistent with the context_noise=0 inference history).
        _, x0_student = self.generator(
            noisy_image_or_video=noisy_V,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clean_x=V,
            aug_t=None,
        )

        pairs = [{"student": x0_student, "teacher": V}]
        return x0_student, pairs

    # ------------------------------------------------------------------
    def _init_caches(self, batch_size, dtype, device):
        kv_cache = []
        for _ in range(self.num_transformer_blocks):
            kv_cache.append({
                "k": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
            })
        crossattn_cache = []
        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False,
            })
        return kv_cache, crossattn_cache
