from utils.wan_wrapper import WanDiffusionWrapper
from utils.scheduler import SchedulerInterface
from typing import List, Optional
import random
import torch
import torch.distributed as dist


class SelfForcingTrainingPipeline:
    def __init__(self,
                 denoising_step_list: List[int],
                 scheduler: SchedulerInterface,
                 generator: WanDiffusionWrapper,
                 num_frame_per_block=3,
                 independent_first_frame: bool = False,
                 same_step_across_blocks: bool = False,
                 last_step_only: bool = False,
                 num_max_frames: int = 21,
                 context_noise: int = 0,
                 denoising_step_list_first_chunk: Optional[List[int]] = None,
                 adaptive_denoising_enabled: bool = False,
                 adaptive_k_max: int = 4,
                 adaptive_min_subset_size: int = 1,
                 conf_loss_enabled: bool = False,
                 # ----- Trajectory-self oracle (absolute endpoint-distance target) -----
                 conf_oracle_c_max_snap: float = 1.0,
                 conf_oracle_e_ref: float = 0.06,
                 conf_oracle_include_exit_step: bool = False,
                 **kwargs):
        super().__init__()
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]  # remove the zero timestep for inference

        # Optional: dedicated schedule for the first chunk (block 0).
        # None means all blocks share `denoising_step_list` (backwards compatible).
        self.denoising_step_list_first_chunk = denoising_step_list_first_chunk
        if self.denoising_step_list_first_chunk is not None and self.denoising_step_list_first_chunk[-1] == 0:
            self.denoising_step_list_first_chunk = self.denoising_step_list_first_chunk[:-1]

        # Wan specific hyperparameters
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.i2v = False

        self.kv_cache1 = None
        self.kv_cache2 = None
        self.independent_first_frame = independent_first_frame
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        self.kv_cache_size = num_max_frames * self.frame_seq_length

        # ==================================================================
        # Adaptive denoising (S2): per-iter sampled G_iter + conf-driven snap
        # ==================================================================
        # When `adaptive_denoising_enabled=False` (default), the trajectory
        # falls back to the original fixed-grid logic and behaves exactly as
        # before. When True, every iter samples a subset G_iter ⊆
        # `denoising_step_list` (size ∈ [adaptive_min_subset_size, K_max]);
        # block 0 still uses the static `denoising_step_list_first_chunk`
        # schedule (no conf prediction). For blocks 1+, the inner per-step
        # loop uses ConfHead's per-block confidence to decide the next t via
        # `t_next = (1-c) * t_cur` snapped (floor) onto G_iter.
        self.adaptive_denoising_enabled = adaptive_denoising_enabled
        self.adaptive_k_max = adaptive_k_max
        self.adaptive_min_subset_size = max(1, int(adaptive_min_subset_size))

        # ==================================================================
        # Conf-loss collection: ABSOLUTE endpoint-distance oracle (O1)
        # ==================================================================
        # When `conf_loss_enabled=True`, the trajectory's inner loop (block
        # 1+, adaptive branch) requests a *gradient-carrying* conf from the
        # generator (via `conf_head_with_grad=True`) and caches, per non-exit
        # step, the detached intermediate x0 prediction. After the block's
        # exit step, we build the endpoint reference `x0_ref` (the most
        # refined estimate, i.e. the smallest grid point — reused if the
        # exit already sits there, otherwise an isolated no_grad forward),
        # and per cached entry compute:
        #     err_i     = mean( (x0_at_step_i - x0_ref)^2 )            # ABSOLUTE
        #     p_i       = 1 - clamp(err_i / e_ref, 0, 1)               # in [0, 1]
        #     c_oracle  = p_i * c_max_snap                             # in [0, c_max_snap]
        #
        # Key difference vs the earlier block-internal `delta_max`
        # normalisation: the reference scale `e_ref` is ABSOLUTE and tunable,
        # so the target is (a) subset-invariant — it no longer drifts with
        # the random G_iter sampled each iter; (b) does NOT force the first
        # (highest-t) step's target to 0 — that step gets c = 1 - err/e_ref,
        # which can be large when x0 is already close to the endpoint,
        # enabling early/aggressive exit and a tunable NFE via `e_ref`; and
        # (c) content-dependent → the resulting inference NFE has diversity.
        #
        # The oracle target carries NO gradient: both `x0_at_step` and
        # `x0_ref` go through `.detach()`, so the supervision cannot leak
        # into the generator backbone or DMD path. The x0_ref forward is
        # `no_grad` and writes KV at the same `current_start` as the inner
        # loop, which the Step 3.3 clean-context refresh overwrites — so it
        # does not affect the rest of training.
        self.conf_loss_enabled = bool(conf_loss_enabled)
        self.conf_oracle_c_max_snap = float(conf_oracle_c_max_snap)
        self.conf_oracle_e_ref = max(1.0e-8, float(conf_oracle_e_ref))
        self.conf_oracle_include_exit_step = bool(conf_oracle_include_exit_step)

    def generate_and_sync_list(self, num_blocks, num_denoising_steps, device):
        rank = dist.get_rank() if dist.is_initialized() else 0

        if rank == 0:
            # Generate random indices
            indices = torch.randint(
                low=0,
                high=num_denoising_steps,
                size=(num_blocks,),
                device=device
            )
            # In our training, self.last_step_only is False
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)

        dist.broadcast(indices, src=0)  # Broadcast the random indices to all ranks
        return indices.tolist()

    # ==========================================================================
    # Adaptive-denoising helpers (only used when self.adaptive_denoising_enabled)
    # ==========================================================================
    def _sample_g_iter(self, device):
        """Sample G_iter ⊆ denoising_step_list for this iter, broadcast to all ranks.

        Strategy "uniform_size_then_points":
            1. Sample subset size n ~ Uniform{min_subset_size, ..., K_full}
            2. If n == K_full, use the full schedule.
            3. Otherwise random.sample n points from the full schedule, then
               make sure the largest point (1000) is included; finally sort
               descending.

        Returns:
            G_iter as a List[int] (descending). All ranks see identical values.
        """
        full = list(self.denoising_step_list)
        # `denoising_step_list` may be a torch tensor (after warp_denoising_step).
        # Convert to plain ints for sampling logic.
        if isinstance(self.denoising_step_list, torch.Tensor):
            full = [int(v.item()) for v in self.denoising_step_list]
        # Apply K_max upper bound.
        full = full[: self.adaptive_k_max]
        K_full = len(full)
        min_n = max(1, self.adaptive_min_subset_size)
        max_n = K_full

        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            n = random.randint(min_n, max_n)
            if n >= K_full:
                g_iter = list(full)
            else:
                g_iter = random.sample(full, n)
                # ensure the largest entry (assumed to be 1000) is included so
                # that trajectory always starts from full noise
                if full[0] not in g_iter:
                    # replace the smallest sampled entry with full[0]
                    g_iter = sorted(g_iter, reverse=True)
                    g_iter[-1] = full[0]
                g_iter = sorted(g_iter, reverse=True)
            # pad to K_full so we can broadcast a fixed-shape tensor
            payload = g_iter + [-1] * (K_full - len(g_iter))
            tensor = torch.tensor(payload, dtype=torch.long, device=device)
        else:
            tensor = torch.empty(K_full, dtype=torch.long, device=device)
        if dist.is_initialized():
            dist.broadcast(tensor, src=0)
        # `tensor.tolist()` already returns plain Python ints.
        result = [int(v) for v in tensor.tolist() if int(v) >= 0]
        return result

    @staticmethod
    def _snap_floor_to_grid(t_target: float, g_iter, t_cur: int, t_exit: int) -> Optional[int]:
        """Snap continuous t_target onto G_iter, satisfying t_exit <= g < t_cur.

        Args:
            t_target: continuous target value (e.g. (1-c)*t_cur).
            g_iter: list of allowed grid points (descending).
            t_cur: current timestep (must be > t_exit for snap to be defined).
            t_exit: lower bound (>=).

        Returns:
            The largest g in g_iter satisfying t_exit <= g < t_cur and g <= t_target.
            If no g satisfies g <= t_target but candidates exist, returns the
            smallest available candidate (most aggressive step). If candidates
            are empty (t_cur is already at t_exit), returns None.
        """
        candidates = [int(g) for g in g_iter if t_cur > int(g) >= t_exit]
        if not candidates:
            return None
        valid = [g for g in candidates if g <= t_target]
        if valid:
            return max(valid)
        return min(candidates)

    def inference_with_trajectory(
            self,
            noise: torch.Tensor,
            clean_image_or_video: torch.Tensor = None, # same shape as noise
            initial_latent: Optional[torch.Tensor] = None,
            return_sim_step: bool = False,
            **conditional_dict
    ) -> torch.Tensor:
        batch_size, num_frames, num_channels, height, width = noise.shape
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Step 1: Initialize KV cache to all zeros
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        self._initialize_crossattn_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None: # Never met
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
            output[:, :1] = initial_latent
            with torch.no_grad():
                self.generator(
                    noisy_image_or_video=initial_latent,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length
                )
            current_start_frame += 1

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        # In out training, self.independent_first_frame is False
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        num_denoising_steps = len(self.denoising_step_list)

        # ----- S4-β v2.3: Conf-loss buffer (pure oracle) -----
        # Each entry is a dict with:
        #   c_pred:     tensor with grad   (shape (B, num_blocks_in_step))
        #   t_cur:      int (current timestep at this step)
        #   block_index: int (>= 1; block 0 never contributes)
        #   x0_at_step: detached x0 prediction at this step (intermediate;
        #               consumed and removed after the block exits)
        #   c_oracle:   tensor with no grad, same shape as c_pred, filled
        #               after the block exits (delta -> sigmoid).
        #   delta:      detached scalar, mean L2 between x0_at_step and
        #               x0_block_final (only for logging).
        # The block-level book-keeping below tracks where each block's
        # entries start in `conf_buffer`, so we can back-fill in O(1).
        conf_buffer = []
        # block_index -> (start_idx_in_conf_buffer)  for oracle back-fill
        conf_block_start_indices: dict = {}

        # ----- Adaptive denoising: sample G_iter / exit_flag for this iter -----
        # When enabled, block 1+ shares a single G_iter and a single exit_flag
        # over G_iter (consistent across all ranks). Block 0 keeps its static
        # `denoising_step_list_first_chunk` schedule and is *not* affected by
        # the conf head.
        if self.adaptive_denoising_enabled:
            g_iter = self._sample_g_iter(device=noise.device)
            # Sample exit_flag_index over [0, len(g_iter)) consistently
            adaptive_exit_flag_index = self.generate_and_sync_list(
                1, len(g_iter), device=noise.device)[0]
            t_exit_global = int(g_iter[adaptive_exit_flag_index])
        else:
            g_iter = None
            adaptive_exit_flag_index = None
            t_exit_global = None

        # When a dedicated first-chunk schedule is configured, sample an exit
        # flag for the first chunk over its own schedule length, and the rest
        # over the default schedule. Otherwise fall back to the original single
        # sample covering all blocks.
        if self.denoising_step_list_first_chunk is not None:
            num_denoising_steps_first = len(self.denoising_step_list_first_chunk)
            exit_flag_first = self.generate_and_sync_list(1, num_denoising_steps_first, device=noise.device)[0]
            exit_flags_other = self.generate_and_sync_list(
                len(all_num_frames) - 1, num_denoising_steps, device=noise.device)
            exit_flags = None
        else:
            exit_flag_first = None
            exit_flags_other = None
            exit_flags = self.generate_and_sync_list(len(all_num_frames), num_denoising_steps, device=noise.device)
        start_gradient_frame_index = num_output_frames - 21

        # for block_index in range(num_blocks):
        for block_index, current_num_frames in enumerate(all_num_frames):

            if True:
                noisy_input = noise[
                    :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]

                # --------------------------------------------------------
                # Whether to use the adaptive (G_iter + conf-snap) branch
                # for this block:
                #   - block 0 (first chunk) always uses the static schedule
                #   - block 1+ uses the adaptive branch when enabled
                # --------------------------------------------------------
                use_adaptive_for_this_block = (
                    self.adaptive_denoising_enabled and block_index > 0
                )

                # Select denoising schedule for this block. Block 0 may use a
                # dedicated schedule when configured; otherwise all blocks share
                # `denoising_step_list`.
                if use_adaptive_for_this_block:
                    current_denoising_list = g_iter
                else:
                    current_denoising_list = (
                        self.denoising_step_list_first_chunk
                        if block_index == 0 and self.denoising_step_list_first_chunk is not None
                        else self.denoising_step_list
                    )

                # Select the exit-step index for this block.
                if use_adaptive_for_this_block:
                    current_exit_flag_index = adaptive_exit_flag_index
                elif exit_flags_other is not None:
                    # First-chunk schedule is active.
                    if block_index == 0:
                        current_exit_flag_index = exit_flag_first
                    elif self.same_step_across_blocks:
                        current_exit_flag_index = exit_flags_other[0]
                    else:
                        current_exit_flag_index = exit_flags_other[block_index - 1]
                else:
                    # Original path: one shared sample across all blocks.
                    if self.same_step_across_blocks:
                        current_exit_flag_index = exit_flags[0]
                    else:
                        current_exit_flag_index = exit_flags[block_index]

                # Step 3.1: Spatial denoising loop
                # Such a loop corresponds to the truncated denoising algorithm:
                #    T -> \tau_1 -> \tau_2 ->...-> \tau —— enable grad ——> 0
                # For many-step model, we certainly cannot use this method, but for 4-step DMD,
                # we can inherit it for a fair comaprison. Note that as long as the conditions
                # are clean GT rather than self-generated frames, we can perform TF. So this
                # method does not conflict with TF in the frame- dimension.
                if use_adaptive_for_this_block:
                    # ====================================================
                    # Adaptive inner loop: G_iter-driven trajectory with
                    # ConfHead fully DECOUPLED from t_next decisions.
                    #
                    # Trajectory: deterministically follows `g_iter`
                    # (descending). At step `index` we're at t_cur =
                    # g_iter[index]; the next step is g_iter[index+1] (or
                    # t_exit_global at the last non-exit step). exit_flag
                    # specifies the position where gradient is enabled and
                    # the loop breaks.
                    #
                    # ConfHead: at each non-exit step we still run it (with
                    # grad when conf_loss is enabled) and collect
                    # (c_pred, x0_at_step, t_cur) into conf_buffer for
                    # trajectory-self oracle MSE supervision (v2.3).
                    # ConfHead's output never feeds back into the trajectory
                    # in the same iter — it only affects future iters via
                    # parameter updates. This makes DMD trajectory statistics
                    # (G_iter sampling) the sole driver of the noise /
                    # clean-pred distributions and removes the implicit
                    # ConfHead↔DMD feedback loop.
                    # ====================================================
                    t_cur_int = int(g_iter[0])
                    denoised_pred = None
                    last_timestep_tensor = None
                    for index in range(len(g_iter)):
                        is_exit = (index == current_exit_flag_index)
                        timestep = torch.ones(
                            [batch_size, current_num_frames],
                            device=noise.device, dtype=torch.int64) * t_cur_int
                        last_timestep_tensor = timestep

                        if not is_exit:
                            # When conf_loss is enabled, request the conf head
                            # to run with gradient (wrapped in enable_grad
                            # internally). Because the conf head consumes
                            # `pred_x0.detach()`, the gradient still only flows
                            # into ConfHead parameters, never into the main
                            # generator.
                            request_conf_grad = self.conf_loss_enabled
                            with torch.no_grad():
                                gen_out = self.generator(
                                    noisy_image_or_video=noisy_input,
                                    conditional_dict=conditional_dict,
                                    timestep=timestep,
                                    kv_cache=self.kv_cache1,
                                    crossattn_cache=self.crossattn_cache,
                                    current_start=current_start_frame * self.frame_seq_length,
                                    return_conf=True,
                                    conf_head_with_grad=request_conf_grad,
                                    num_frame_per_block=current_num_frames,
                                )
                                if len(gen_out) == 3:
                                    _, denoised_pred, conf = gen_out
                                else:
                                    _, denoised_pred = gen_out[0], gen_out[1]
                                    conf = None

                                # ----- Decide t_next: pure G_iter walk -----
                                # Decoupled from ConfHead. Next step is the
                                # next entry in g_iter; if we are already at
                                # the final non-exit position, jump to
                                # t_exit_global (which equals
                                # g_iter[exit_flag_index]).
                                if index + 1 < len(g_iter):
                                    t_next = int(g_iter[index + 1])
                                else:
                                    t_next = int(t_exit_global)

                                # ---- S4-β v2.3: collect conf-loss oracle entry ----
                                # Skip block 0 by design (block 0 has no conf).
                                # Only collect when we actually have a
                                # gradient-carrying conf tensor. Anchor MSE
                                # has been removed; this entry will be
                                # back-filled with `c_oracle` after the
                                # block's exit step produces the final x0.
                                if (
                                    self.conf_loss_enabled
                                    and conf is not None
                                    and conf.requires_grad
                                    and block_index > 0
                                ):
                                    # Mark the start index for this block on
                                    # the very first contribution so the
                                    # exit-step back-fill knows where to begin.
                                    if int(block_index) not in conf_block_start_indices:
                                        conf_block_start_indices[int(block_index)] = len(conf_buffer)
                                    entry = {
                                        "c_pred": conf,           # (B, num_blocks_in_step), with grad
                                        "t_cur": int(t_cur_int),
                                        "block_index": int(block_index),
                                        # Cache the intermediate x0 prediction
                                        # for delta computation against the
                                        # block's final x0. Detach to keep the
                                        # oracle target gradient-free.
                                        "x0_at_step": denoised_pred.detach(),
                                        # Rebuttal E16 (DSA): noisy state fed to the
                                        # generator, for the teacher-referenced target.
                                        "x_t": noisy_input.detach(),
                                        # same tensor; kept because the oracle back-fill pops "x0_at_step"
                                        "x0_dsa": denoised_pred.detach(),
                                    }
                                    conf_buffer.append(entry)

                                noisy_input = self.scheduler.add_noise(
                                    denoised_pred.flatten(0, 1),
                                    torch.randn_like(denoised_pred.flatten(0, 1)),
                                    t_next * torch.ones(
                                        [batch_size * current_num_frames],
                                        device=noise.device, dtype=torch.long)
                                ).unflatten(0, denoised_pred.shape[:2])
                                t_cur_int = int(t_next)
                        else:
                            # Force-exit step: pull all samples to t_exit_global
                            # if not already there, then run generator with
                            # gradient enabled (final DMD-aligned step).
                            if t_cur_int != t_exit_global and denoised_pred is not None:
                                noisy_input = self.scheduler.add_noise(
                                    denoised_pred.flatten(0, 1),
                                    torch.randn_like(denoised_pred.flatten(0, 1)),
                                    t_exit_global * torch.ones(
                                        [batch_size * current_num_frames],
                                        device=noise.device, dtype=torch.long)
                                ).unflatten(0, denoised_pred.shape[:2])
                                t_cur_int = t_exit_global
                            timestep = torch.ones(
                                [batch_size, current_num_frames],
                                device=noise.device, dtype=torch.int64) * t_cur_int
                            last_timestep_tensor = timestep

                            if current_start_frame < start_gradient_frame_index:
                                with torch.no_grad():
                                    gen_out = self.generator(
                                        noisy_image_or_video=noisy_input,
                                        conditional_dict=conditional_dict,
                                        timestep=timestep,
                                        kv_cache=self.kv_cache1,
                                        crossattn_cache=self.crossattn_cache,
                                        current_start=current_start_frame * self.frame_seq_length,
                                        return_conf=False,
                                    )
                            else:  # enable grad
                                # On the grad-enabled exit step we only
                                # request a grad-carrying conf if the user
                                # explicitly opts into oracle supervision
                                # at the exit step. At the exit step
                                # delta≈0 so progress=1 and the resulting
                                # c_oracle = c_max_snap (the maximum
                                # allowed value) — a soft "you're allowed
                                # to early-exit here" signal. Off by
                                # default since the exit step's c is
                                # already implicitly trained via
                                # consistency with the rest of the block
                                # trajectory.
                                exit_request_conf = (
                                    self.conf_loss_enabled
                                    and self.conf_oracle_include_exit_step
                                    and block_index > 0
                                )
                                gen_out = self.generator(
                                    noisy_image_or_video=noisy_input,
                                    conditional_dict=conditional_dict,
                                    timestep=timestep,
                                    kv_cache=self.kv_cache1,
                                    crossattn_cache=self.crossattn_cache,
                                    current_start=current_start_frame * self.frame_seq_length,
                                    return_conf=exit_request_conf,
                                    conf_head_with_grad=exit_request_conf,
                                )
                            if (
                                len(gen_out) == 3
                                and self.conf_loss_enabled
                                and self.conf_oracle_include_exit_step
                                and block_index > 0
                            ):
                                _, denoised_pred, conf_exit = gen_out
                                if conf_exit is not None and conf_exit.requires_grad:
                                    if int(block_index) not in conf_block_start_indices:
                                        conf_block_start_indices[int(block_index)] = len(conf_buffer)
                                    # Oracle entry for the exit step:
                                    # x0_at_step == x0_block_final by
                                    # construction, so delta=0 and
                                    # progress=1 (i.e. c_oracle = c_max_snap).
                                    exit_entry = {
                                        "c_pred": conf_exit,
                                        "t_cur": int(t_cur_int),
                                        "block_index": int(block_index),
                                        "x0_at_step": denoised_pred.detach(),
                                    }
                                    conf_buffer.append(exit_entry)
                            else:
                                _, denoised_pred = gen_out[0], gen_out[1]

                            # ---- back-fill ABSOLUTE endpoint-distance oracle ----
                            # Build endpoint reference x0_ref (the most
                            # refined estimate = smallest grid point), then
                            # for every pending entry compute the absolute
                            # err = mean((x0_at_step - x0_ref)^2) and map it
                            # through the tunable scale `e_ref`:
                            #     p = 1 - clamp(err / e_ref, 0, 1)
                            #     c_oracle = p * c_max_snap
                            # `e_ref` is ABSOLUTE (subset-invariant) and is
                            # the NFE knob — larger e_ref → larger c → fewer
                            # steps. The first (highest-t) step is no longer
                            # forced to 0.
                            if (
                                self.conf_loss_enabled
                                and block_index > 0
                                and int(block_index) in conf_block_start_indices
                            ):
                                start_idx = conf_block_start_indices[int(block_index)]
                                block_entries = conf_buffer[start_idx:]

                                # ----- Endpoint reference x0_ref -----
                                # Use the smallest grid point as the refined
                                # endpoint, independent of where this block's
                                # exit landed. If the exit already sits at the
                                # smallest grid point, reuse its output; else
                                # run ONE isolated no_grad forward at the
                                # smallest grid point. This extra forward only
                                # feeds the conf oracle: it carries no grad,
                                # never touches `denoised_pred` (the block's
                                # real output / DMD graph), and its KV write at
                                # `current_start` is overwritten by the Step
                                # 3.3 clean-context refresh below.
                                t_min_grid = int(min(int(v) for v in self.denoising_step_list))
                                if int(t_cur_int) == t_min_grid:
                                    x0_ref = denoised_pred.detach()
                                else:
                                    with torch.no_grad():
                                        _ref_noisy = self.scheduler.add_noise(
                                            denoised_pred.detach().flatten(0, 1),
                                            torch.randn_like(denoised_pred.flatten(0, 1)),
                                            t_min_grid * torch.ones(
                                                [batch_size * current_num_frames],
                                                device=noise.device, dtype=torch.long)
                                        ).unflatten(0, denoised_pred.shape[:2])
                                        _ref_ts = torch.ones(
                                            [batch_size, current_num_frames],
                                            device=noise.device, dtype=torch.int64) * t_min_grid
                                        _ref_out = self.generator(
                                            noisy_image_or_video=_ref_noisy,
                                            conditional_dict=conditional_dict,
                                            timestep=_ref_ts,
                                            kv_cache=self.kv_cache1,
                                            crossattn_cache=self.crossattn_cache,
                                            current_start=current_start_frame * self.frame_seq_length,
                                            return_conf=False,
                                        )
                                        x0_ref = _ref_out[1].detach()

                                # Per-step absolute err -> c_oracle. Both
                                # operands detached → no grad leak.
                                e_ref = self.conf_oracle_e_ref
                                for _ent in block_entries:
                                    if "x0_at_step" not in _ent:
                                        # Defensive: every entry should carry it.
                                        continue
                                    x0_step = _ent.pop("x0_at_step")
                                    err = (
                                        (x0_step.float() - x0_ref.float()) ** 2
                                    ).mean().detach()
                                    _ent["delta"] = err  # logged as conf_oracle_delta_*
                                    p = (1.0 - (err / e_ref).clamp(0.0, 1.0)).detach()
                                    c_oracle_val = p * self.conf_oracle_c_max_snap
                                    # Broadcast to c_pred shape, no grad.
                                    _ent["c_oracle"] = torch.full_like(
                                        _ent["c_pred"], float(c_oracle_val)
                                    ).detach()
                            break
                    timestep = last_timestep_tensor
                else:
                    for index, current_timestep in enumerate(current_denoising_list):
                        exit_flag = (index == current_exit_flag_index)
                        timestep = torch.ones(
                            [batch_size, current_num_frames],
                            device=noise.device,
                            dtype=torch.int64) * current_timestep

                        if not exit_flag:
                            with torch.no_grad():
                                _, denoised_pred = self.generator(
                                    noisy_image_or_video=noisy_input,
                                    conditional_dict=conditional_dict,
                                    timestep=timestep,
                                    kv_cache=self.kv_cache1,
                                    crossattn_cache=self.crossattn_cache,
                                    current_start=current_start_frame * self.frame_seq_length
                                )
                                next_timestep = current_denoising_list[index + 1]
                                noisy_input = self.scheduler.add_noise(
                                    denoised_pred.flatten(0, 1),
                                    torch.randn_like(denoised_pred.flatten(0, 1)),
                                    next_timestep * torch.ones(
                                        [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                                ).unflatten(0, denoised_pred.shape[:2])
                        else:
                            # for getting real output
                            # with torch.set_grad_enabled(current_start_frame >= start_gradient_frame_index):
                            if current_start_frame < start_gradient_frame_index: # Always True as long as we train 21 latent frames
                                with torch.no_grad():
                                    _, denoised_pred = self.generator(
                                        noisy_image_or_video=noisy_input,
                                        conditional_dict=conditional_dict,
                                        timestep=timestep,
                                        kv_cache=self.kv_cache1,
                                        crossattn_cache=self.crossattn_cache,
                                        current_start=current_start_frame * self.frame_seq_length
                                    )
                            else: # enable grad
                                _, denoised_pred = self.generator(
                                    noisy_image_or_video=noisy_input,
                                    conditional_dict=conditional_dict,
                                    timestep=timestep,
                                    kv_cache=self.kv_cache1,
                                    crossattn_cache=self.crossattn_cache,
                                    current_start=current_start_frame * self.frame_seq_length
                                )
                            break
                    
            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: rerun with timestep zero to update the cache
            context_timestep = torch.ones_like(timestep) * self.context_noise
            # add context noise
            denoised_pred = self.scheduler.add_noise(
                denoised_pred.flatten(0, 1),
                torch.randn_like(denoised_pred.flatten(0, 1)),
                context_timestep * torch.ones(
                    [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
            ).unflatten(0, denoised_pred.shape[:2])
            with torch.no_grad():
                self.generator(
                    noisy_image_or_video=denoised_pred,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length
                )

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        # Step 3.5: Return the denoised timestep
        # DMD's timestep sampling must align with the schedule that actually
        # carries gradient for the non-first blocks (which produce most of the
        # output). When a first-chunk schedule is active, use the "other" exit
        # flag over `denoising_step_list`; otherwise use the original shared one.
        if self.adaptive_denoising_enabled:
            # Adaptive path: align DMD's t-from/t-to with the *adaptive* G_iter
            # (used by block 1+, which produces the gradient-carrying output).
            schedule_for_dmd = list(g_iter)
            final_exit_flag = adaptive_exit_flag_index
        elif exit_flags_other is not None:
            schedule_for_dmd = list(self.denoising_step_list)
            final_exit_flag = exit_flags_other[0] if self.same_step_across_blocks else None
        else:
            schedule_for_dmd = list(self.denoising_step_list)
            final_exit_flag = exit_flags[0] if self.same_step_across_blocks else None

        if final_exit_flag is None:  # Useless, never met
            denoised_timestep_from, denoised_timestep_to = None, None
        # T -> \tau_1 -> \tau_2 ->...-> \tau —— enable grad ——> 0
        # denoised_timestep_from = \tau
        # denoised_timestep_to = next timestep smaller than \tau
        # These are just engineering tricks
        # to align DMD timestep sampling with the actual denoising range used by the generator
        elif final_exit_flag == len(schedule_for_dmd) - 1:
            # corner case when \tau is the smallest non-zero timestep
            denoised_timestep_to = 0
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - torch.tensor(
                    schedule_for_dmd[final_exit_flag], device=self.scheduler.timesteps.device,
                    dtype=self.scheduler.timesteps.dtype)).abs(), dim=0).item()
        else:
            denoised_timestep_to = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - torch.tensor(
                    schedule_for_dmd[final_exit_flag + 1], device=self.scheduler.timesteps.device,
                    dtype=self.scheduler.timesteps.dtype)).abs(), dim=0).item()
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - torch.tensor(
                    schedule_for_dmd[final_exit_flag], device=self.scheduler.timesteps.device,
                    dtype=self.scheduler.timesteps.dtype)).abs(), dim=0).item()

        if return_sim_step:  # False
            return output, denoised_timestep_from, denoised_timestep_to, final_exit_flag + 1, conf_buffer

        return output, denoised_timestep_from, denoised_timestep_to, conf_buffer

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
