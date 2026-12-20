from typing import List, Optional
import time
import torch

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper

from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, move_model_to_device_with_memory_preservation
import tqdm

import os as _os

# --- rebuttal instrumentation (env-gated, off by default) ---------------
# When SPAD_CONF_LOG is set to a path, every ConfHead call made during
# inference appends "<used_c>  <mean_c>  <tau>" (tab separated) to
# "<path>.rank<rank>". Purely diagnostic: it changes no scheduling decision.
_SPAD_CONF_LOG_PATH = _os.environ.get("SPAD_CONF_LOG", "")


def _spad_conf_log(used_c, mean_c, tau):
    if not _SPAD_CONF_LOG_PATH:
        return
    try:
        rank = _os.environ.get("RANK", "0")
        with open("%s.rank%s" % (_SPAD_CONF_LOG_PATH, rank), "a") as _f:
            _f.write("%.6f\t%.6f\t%d\n" % (used_c, mean_c, int(tau)))
    except Exception:
        pass


class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        # Step 1: Initialize all models
        if generator is None:
            model_kwargs = dict(getattr(args, "model_kwargs", {}) or {})
            if hasattr(args, "restricted_layers") and args.restricted_layers is not None:
                model_kwargs["restricted_layers"] = list(args.restricted_layers)
            if hasattr(args, "restricted_window"):
                model_kwargs["restricted_window"] = int(args.restricted_window)
            # Mirror `model/base.py`: when `adaptive_denoising.enabled=True`
            # in the yaml, the trained generator carries an extra ConfHead
            # MLP. The training-side wrapper enables it via
            # `model_kwargs["enable_conf_head"]=True` and also forwards
            # `t_emb_dim`, `mlp_hidden`, `init_bias`. We must replay the
            # same logic here so that the offline-inference wrapper exposes
            # `conf_head.*` submodules whose state-dict keys exactly match
            # the EMA ckpt's `conf_head.*` keys; otherwise `load_state_dict`
            # silently drops them under `strict=False` and the inference
            # pipeline falls back to fixed-step (also breaks any path that
            # relies on `use_conf_exit=True`).
            adaptive_cfg = getattr(args, "adaptive_denoising", None)
            adaptive_enabled = bool(getattr(adaptive_cfg, "enabled", False)) \
                if adaptive_cfg is not None else False
            if adaptive_enabled:
                model_kwargs["enable_conf_head"] = True
                ch_cfg = getattr(adaptive_cfg, "conf_head", None)
                if ch_cfg is not None:
                    if hasattr(ch_cfg, "t_emb_dim"):
                        model_kwargs["conf_head_t_emb_dim"] = int(ch_cfg.t_emb_dim)
                    if hasattr(ch_cfg, "mlp_hidden"):
                        model_kwargs["conf_head_mlp_hidden"] = int(ch_cfg.mlp_hidden)
                    if hasattr(ch_cfg, "init_bias"):
                        model_kwargs["conf_head_init_bias"] = float(ch_cfg.init_bias)
                    # Keep training/inference ConfHead architecture in
                    # sync. `conv_channels` MUST match the value used at
                    # training time, otherwise ckpt key shapes won't align
                    # and `load_state_dict(strict=...)` will silently drop
                    # the conv weights.
                    if hasattr(ch_cfg, "conv_channels"):
                        model_kwargs["conf_head_conv_channels"] = tuple(
                            int(v) for v in ch_cfg.conv_channels
                        )
                    # Rebuttal E16: DSA-style head.
                    if hasattr(ch_cfg, "type"):
                        model_kwargs["conf_head_type"] = str(ch_cfg.type)
                    if hasattr(ch_cfg, "dsa_layers"):
                        model_kwargs["dsa_layers"] = tuple(int(v) for v in ch_cfg.dsa_layers)
            self.generator = WanDiffusionWrapper(**model_kwargs, is_causal=True)
        else:
            self.generator = generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # Optional: separate denoising schedule for the first chunk (block 0).
        # If the config does not provide `denoising_step_list_first_chunk`, the
        # first chunk uses the same schedule as the rest (backwards compatible).
        if hasattr(args, "denoising_step_list_first_chunk") and args.denoising_step_list_first_chunk is not None:
            self.denoising_step_list_first_chunk = torch.tensor(
                args.denoising_step_list_first_chunk, dtype=torch.long)
            if args.warp_denoising_step:
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
                self.denoising_step_list_first_chunk = timesteps[1000 - self.denoising_step_list_first_chunk]
        else:
            self.denoising_step_list_first_chunk = None

        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.independent_first_frame = args.independent_first_frame
        self.local_attn_size = self.generator.model.local_attn_size

        # Timing state; populated only when `report_timing=True` is passed to
        # `inference()`. Kept as attributes so callers can read them afterward.
        self.last_generation_time = None
        self.first_chunk_time = None

        # NFE (Number of Function Evaluations) statistics for the most recent
        # `inference()` call. We only count generator forward passes that
        # produce a denoised_pred (i.e. denoising steps); KV-cache refresh
        # passes (timestep=context_noise after each block) are NOT counted.
        # - `last_nfe_total`: total denoising forwards across all blocks.
        # - `last_nfe_per_block`: list of per-block NFE counts.
        # - `last_t_trajectory_per_block`: list[list[int]] of the actual
        #   t_cur sequence visited in each block (useful for diagnosing how
        #   ConfHead drives the trajectory at inference time).
        self.last_nfe_total = None
        self.last_nfe_per_block = None
        self.last_t_trajectory_per_block = None
        # Raw per-step records for Figure 2 block-wise denoising-difficulty
        # analysis. Populated only when `collect_denoising_difficulty=True`.
        self.last_denoising_difficulty_records = None

        # 分析器引用（默认为 None）。与 CausalDiffusionInferencePipeline 对齐，
        # 用于在推理时记录每层 causal attention 跨帧激活程度 / 输出随 timestep
        # 的变化。
        self._analyzer = None

        print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        # ------------------------------------------------------------------
        # Adaptive-denoising inference (mirror of training-stage S2):
        # When `args.adaptive_denoising.use_conf_exit` is True AND the
        # generator wrapper has a `conf_head`, the inner per-step loop for
        # block 1+ uses ConfHead's per-block confidence to decide the next
        # timestep:
        #     t_target = (1 - c) * t_cur
        #     t_next   = snap_floor_to_grid(t_target, denoising_step_list)
        # The loop stops when no candidate strictly < t_cur exists, at which
        # point the *last* `denoised_pred` (computed at that smallest grid
        # point) is taken as the block output. Block 0 always uses the
        # static `denoising_step_list_first_chunk` (or `denoising_step_list`)
        # without conf, matching the training-stage convention.
        adaptive_cfg = getattr(args, "adaptive_denoising", None)
        self.use_conf_exit = bool(getattr(adaptive_cfg, "use_conf_exit", False)) \
            if adaptive_cfg is not None else False
        # Inference NFE knob: c is scaled by `alpha` before the snap, so the
        # conf-driven trajectory can be made more/less aggressive WITHOUT
        # retraining. alpha > 1 → bigger jumps → fewer steps (more 1-step
        # exits); alpha < 1 → more steps. Diversity still comes from the
        # head's content-dependent c.
        self.snap_alpha = float(getattr(adaptive_cfg, "alpha", 1.0)) \
            if adaptive_cfg is not None else 1.0

        # Use exactly the training oracle's absolute endpoint-distance map for
        # Figure 2 exports: c* = (1 - clamp(MSE(x0_t, x0_ref) / e_ref)) c_max.
        conf_loss_cfg = getattr(args, "conf_loss", None)
        oracle_cfg = getattr(conf_loss_cfg, "oracle", None) \
            if conf_loss_cfg is not None else None
        self.conf_oracle_e_ref = max(
            1.0e-8,
            float(getattr(oracle_cfg, "e_ref", 0.06))
            if oracle_cfg is not None else 0.06,
        )
        self.conf_oracle_c_max_snap = (
            float(getattr(oracle_cfg, "c_max_snap", 1.0))
            if oracle_cfg is not None else 1.0
        )

        # ------------------------------------------------------------------
        # τ-space (pre-warp, UNIFORM) grid for the snap parametrization.
        # The warped grid `self.denoising_step_list` (e.g. [1000,937,833,625])
        # is highly non-uniform in t, so doing `(1-c)*t` directly in warped-t
        # squeezes the snap thresholds. Instead we do the (1-α·c) step in the
        # uniform pre-warp coordinate τ (= the original `denoising_step_list`,
        # e.g. [1000,750,500,250], evenly spaced), snap-floor there (with an
        # explicit exit at τ=0 enabling 1-step from any t), then map τ_next
        # back to its warped t for the actual forward. `_raw_grid` and the
        # warped grid are index-aligned because both derive from the same
        # `args.denoising_step_list`.
        _raw = [int(v) for v in args.denoising_step_list]
        if len(_raw) > 0 and _raw[-1] == 0:
            _raw = _raw[:-1]
        self._tau_grid = _raw                                    # descending τ
        self._warped_grid = [int(v) for v in self.denoising_step_list]
        # τ -> warped t (index aligned). Guard against length mismatch.
        self._tau_to_warped = {
            int(r): int(w) for r, w in zip(self._tau_grid, self._warped_grid)
        }
        # NOTE: At __init__ time `self.generator` may be a temporary
        # WanDiffusionWrapper without a conf_head (the trainer constructs
        # this pipeline first, then swaps in `self.model.generator` which
        # carries the actual ConfHead). We therefore do not latch the
        # `use_conf_exit` flag here based on a transient absence of
        # conf_head; the actual conf-vs-fixed branching is decided at
        # inference time by `_resolve_conf_head()`. When the generator has
        # been FSDP-wrapped, the inner WanDiffusionWrapper lives at
        # `self.generator.module` (or deeper), so `_resolve_conf_head`
        # walks multiple `.module` levels.

    def set_analyzer(self, analyzer):
        """
        设置分析器到 pipeline 和底层模型。

        Args:
            analyzer: CausalAttentionAnalyzer 实例，或 None 以清除分析器
        """
        self._analyzer = analyzer
        self.generator.model.set_analyzer(analyzer)

    def _resolve_conf_head(self):
        """Return the ConfHead module if attached to the generator (handles
        both raw WanDiffusionWrapper and FSDP-wrapped forms — and possibly
        multiple levels of `.module` nesting, e.g. when the generator is
        further wrapped by EMA / DDP / a debug shell), else None.
        """
        node = self.generator
        # Walk up to 4 levels of `.module` nesting; in practice we expect at
        # most 1-2 (FSDP / DDP), but keep a small safety margin without risk
        # of infinite loops.
        for _ in range(4):
            if node is None:
                return None
            head = getattr(node, "conf_head", None)
            if head is not None:
                return head
            node = getattr(node, "module", None)
        return None

    @staticmethod
    def _snap_floor_to_grid(t_target: float, grid, t_cur: int):
        """Snap continuous t_target onto `grid` (descending list of ints) such
        that the result g satisfies g < t_cur and g <= t_target. If no g
        satisfies g <= t_target but candidates < t_cur exist, return the
        smallest such candidate (most aggressive jump). Returns None when no
        candidate < t_cur exists at all (i.e. trajectory should terminate).
        """
        candidates = [int(g) for g in grid if int(g) < t_cur]
        if not candidates:
            return None
        valid = [g for g in candidates if g <= t_target]
        if valid:
            return max(valid)
        return min(candidates)

    @staticmethod
    def _snap_floor_tau(tau_target: float, tau_grid, tau_cur: int) -> int:
        """Snap continuous τ_target onto the uniform τ-grid, with τ=0 (exit)
        always available. Returns the largest candidate g (0 <= g < τ_cur)
        with g <= τ_target. Since 0 is always a candidate and τ_target >= 0,
        the result is well-defined; a return value of 0 means "exit now,
        output the current x0" (enables a single-step jump from any τ_cur).
        """
        candidates = [int(g) for g in tau_grid if 0 < int(g) < tau_cur]
        candidates.append(0)
        valid = [g for g in candidates if g <= tau_target]
        return max(valid) if valid else 0

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        initial_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        profile: bool = False,
        low_memory: bool = False,
        rectified_tf = False,
        report_timing: bool = False,
        collect_denoising_difficulty: bool = False,
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            initial_latent (torch.Tensor): The initial latent tensor of shape
                (batch_size, num_input_frames, num_channels, height, width).
                If num_input_frames is 1, perform image to video.
                If num_input_frames is greater than 1, perform video extension.
            return_latents (bool): Whether to return the latents.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
                It is normalized to be in the range [0, 1].
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            # default here
            # self.independent_first_frame: False
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames

        # Optional: start generation timer (excludes VAE decode). Only runs
        # when the caller explicitly opts in.
        if report_timing:
            torch.cuda.synchronize()
            self._gen_start_time = time.time()

        # Reset per-call statistics and optional raw Figure 2 records.
        nfe_per_block = []
        t_trajectory_per_block = []
        denoising_difficulty_records = []
        previous_endpoint_frame = None
        self.last_denoising_difficulty_records = None

        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Set up profiling if requested
        if profile:
            init_start = torch.cuda.Event(enable_timing=True)
            init_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            vae_start = torch.cuda.Event(enable_timing=True)
            vae_end = torch.cuda.Event(enable_timing=True)
            block_times = []
            block_start = torch.cuda.Event(enable_timing=True)
            block_end = torch.cuda.Event(enable_timing=True)
            init_start.record()

        # Step 1: Initialize KV cache to all zeros
        if self.kv_cache1 is None:
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
            self._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache[block_index]["is_init"] = False
            # reset kv cache
            for block_index in range(len(self.kv_cache1)):
                self.kv_cache1[block_index]["global_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)
                self.kv_cache1[block_index]["local_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            if self.independent_first_frame:
                # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
                assert (num_input_frames - 1) % self.num_frame_per_block == 0
                num_input_blocks = (num_input_frames - 1) // self.num_frame_per_block
                output[:, :1] = initial_latent[:, :1]
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
                current_start_frame += 1
            else:
                # Assume num_input_frames is self.num_frame_per_block * num_input_blocks
                assert num_input_frames % self.num_frame_per_block == 0
                num_input_blocks = num_input_frames // self.num_frame_per_block

            for _ in range(num_input_blocks):
                current_ref_latents = \
                    initial_latent[:, current_start_frame:current_start_frame + self.num_frame_per_block]
                output[:, current_start_frame:current_start_frame + self.num_frame_per_block] = current_ref_latents
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
                current_start_frame += self.num_frame_per_block

        if collect_denoising_difficulty and current_start_frame > 0:
            previous_endpoint_frame = output[:, current_start_frame - 1].detach()

        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        # Step 3: Temporal denoising loop
        # Rebuttal E16: DSA early-exit state (Le et al., 2026, Alg. 1): prev_c = 1.0.
        _dsa_prev_c = 1.0
        _is_dsa = type(self._resolve_conf_head()).__name__ == "DSAConfHead"
        # DSA_PREV_MODE: "last" (Alg. 1 as written: prev_c <- c of the last pass) or
        # "first" (variant: prev_c <- c of the first pass at t_T). DSA_CONF_LOG: per-block c trace file.
        import os as _os
        _dsa_mode = _os.environ.get("DSA_PREV_MODE", "last")
        _dsa_log = _os.environ.get("DSA_CONF_LOG")
        _dsa_c_traces = []
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        for block_index, current_num_frames in enumerate(tqdm.tqdm(all_num_frames)):
            # Optional: time the first block (TTFC). Excludes the KV-cache
            # refresh pass that follows the main denoising.
            if report_timing and block_index == 0:
                torch.cuda.synchronize()
                _first_block_start = time.time()

            if profile:
                block_start.record()

            # === 分析：设置当前帧块索引 ===
            if self._analyzer is not None and self._analyzer.active:
                self._analyzer.current_chunk_idx = block_index

            noisy_input = noise[
                :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]
            _block_start_noisy = noisy_input  # Rebuttal E12

            # Select denoising schedule: block 0 may use a dedicated schedule
            # when provided by the config; otherwise all blocks share the same list.
            current_denoising_list = (
                self.denoising_step_list_first_chunk
                if block_index == 0 and self.denoising_step_list_first_chunk is not None
                else self.denoising_step_list
            )

            # Whether to drive this block's inner loop by ConfHead. Only block
            # 1+ uses adaptive snapping; block 0 always follows the static
            # schedule (consistent with the training-stage trajectory).
            # Run-time check: even with `self.use_conf_exit=True`, if the
            # generator currently does not expose a conf_head (e.g. EMA
            # generator that was never registered with one), gracefully fall
            # back to the static schedule.
            _has_conf_head_runtime = self._resolve_conf_head() is not None
            use_conf_for_this_block = (
                self.use_conf_exit
                and _has_conf_head_runtime
                and block_index > 0
                and not collect_denoising_difficulty
            )
            # Rebuttal E13/E17: optional content-independent schedule for
            # blocks 1+. `schedule_override(block_index)` returns a descending
            # list of τ-grid points; the block then runs the fixed branch on
            # the corresponding warped timesteps. Unset by default.
            _override = getattr(self, "schedule_override", None)
            if _override is not None and block_index > 0 and not collect_denoising_difficulty:
                current_denoising_list = [
                    int(self._tau_to_warped[int(t)]) for t in _override(block_index)
                ]
                use_conf_for_this_block = False
            # Figure 2 requires every block at every configured grid point.
            # Therefore collection deliberately walks the full fixed schedule
            # instead of allowing ConfHead to skip observations.
            _difficulty_steps = []

            # Step 3.1: Spatial denoising loop
            if use_conf_for_this_block and _is_dsa:
                # DSA rule: one step at t_T; if c < prev_c, refine through the
                # remaining grid (recomputing c), then prev_c = c of the last step.
                _block_nfe = 0
                _block_t_trace = []
                for _j, _t in enumerate(self._warped_grid):
                    timestep = torch.ones([batch_size, current_num_frames], device=noise.device,
                                          dtype=torch.int64) * int(_t)
                    _, denoised_pred, conf = self.generator(
                        noisy_image_or_video=noisy_input, conditional_dict=conditional_dict,
                        timestep=timestep, kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        return_conf=True, num_frame_per_block=current_num_frames)
                    _block_nfe += 1
                    _block_t_trace.append(int(_t))
                    _c = float(conf.mean().item())
                    if _j == 0:
                        _c_first = _c
                        _block_c_trace = []
                    _block_c_trace.append(_c)
                    if _j == 0 and not (_c < _dsa_prev_c):
                        break
                    if _j + 1 < len(self._warped_grid):
                        _tn = int(self._warped_grid[_j + 1])
                        noisy_input = self.scheduler.add_noise(
                            denoised_pred.flatten(0, 1), torch.randn_like(denoised_pred.flatten(0, 1)),
                            _tn * torch.ones([batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                        ).unflatten(0, denoised_pred.shape[:2])
                _dsa_prev_c = _c_first if _dsa_mode == "first" else _c
                _dsa_c_traces.append(_block_c_trace)
            elif use_conf_for_this_block:
                # Adaptive: the (1 - α·c) step is done in the UNIFORM τ-space
                # (pre-warp grid), snap-floored onto τ-grid ∪ {0}, then the
                # chosen τ_next is mapped back to its warped t for the forward.
                # τ_next == 0 means "exit now": output the current x0 (allows a
                # single-step jump straight from τ=1000). Loop is capped at the
                # τ-grid length (= K_max) for guaranteed termination.
                tau_grid = self._tau_grid                  # descending τ, e.g. [1000,750,500,250]
                alpha = self.snap_alpha
                tau_cur = int(tau_grid[0])
                t_cur_int = int(self._tau_to_warped[tau_cur])
                max_inner_steps = len(tau_grid)
                denoised_pred = None
                # NFE bookkeeping for this block.
                _block_nfe = 0
                _block_t_trace = []
                for _step in range(max_inner_steps):
                    timestep = torch.ones(
                        [batch_size, current_num_frames],
                        device=noise.device,
                        dtype=torch.int64) * t_cur_int

                    # === 分析：设置当前 timestep ===
                    if self._analyzer is not None and self._analyzer.active:
                        self._analyzer.set_timestep(float(t_cur_int))

                    gen_out = self.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        return_conf=True,
                        num_frame_per_block=current_num_frames,
                    )
                    _block_nfe += 1
                    _block_t_trace.append(int(t_cur_int))
                    if len(gen_out) == 3:
                        _, denoised_pred, conf = gen_out
                    else:
                        # Wrapper returned (flow, x0) only (no head). Fallback
                        # to default single-cell stepping for this block.
                        _, denoised_pred = gen_out[0], gen_out[1]
                        conf = None

                    # Decide next τ via conf-snap. Use mean over the conf
                    # output (per-block scalar in our framewise setup).
                    if conf is not None:
                        c_scalar = float(conf.mean().item())
                        _spad_conf_log(c_scalar, c_scalar, int(tau_cur))
                        eff_c = max(0.0, min(1.0, alpha * c_scalar))
                        tau_target = (1.0 - eff_c) * float(tau_cur)
                        tau_next = self._snap_floor_tau(tau_target, tau_grid, tau_cur)
                    else:
                        # Fallback: step to the next τ grid cell (or exit).
                        cur_i = tau_grid.index(tau_cur) if tau_cur in tau_grid else len(tau_grid)
                        tau_next = int(tau_grid[cur_i + 1]) if cur_i + 1 < len(tau_grid) else 0

                    if tau_next <= 0:
                        # Exit: the `denoised_pred` we just produced is the
                        # block's final clean prediction (single-step capable).
                        break

                    # Map τ_next back to its warped t and renoise.
                    t_next = int(self._tau_to_warped[int(tau_next)])
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        t_next * torch.ones(
                            [batch_size * current_num_frames],
                            device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])
                    tau_cur = int(tau_next)
                    t_cur_int = t_next
            else:
                # NFE bookkeeping for this block (fixed-schedule branch).
                _block_nfe = 0
                _block_t_trace = []
                for index, current_timestep in enumerate(current_denoising_list):
                    # set current timestep
                    timestep = torch.ones(
                        [batch_size, current_num_frames],
                        device=noise.device,
                        dtype=torch.int64) * current_timestep

                    # === 分析：设置当前 timestep ===
                    if self._analyzer is not None and self._analyzer.active:
                        self._analyzer.set_timestep(float(current_timestep))

                    gen_out = self.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        return_conf=collect_denoising_difficulty,
                        num_frame_per_block=current_num_frames,
                    )
                    _, denoised_pred = gen_out[0], gen_out[1]
                    conf = gen_out[2] if len(gen_out) == 3 else None
                    _block_nfe += 1
                    _block_t_trace.append(int(current_timestep))

                    if collect_denoising_difficulty:
                        predicted_confidence = (
                            conf.detach().float().reshape(batch_size, -1).mean(dim=1).cpu().tolist()
                            if conf is not None else [None] * batch_size
                        )
                        _difficulty_steps.append({
                            "timestep": int(current_timestep),
                            "x0": denoised_pred.detach(),
                            "predicted_confidence": predicted_confidence,
                        })

                    if index < len(current_denoising_list) - 1:
                        next_timestep = current_denoising_list[index + 1]
                        noisy_input = self.scheduler.add_noise(
                            denoised_pred.flatten(0, 1),
                            torch.randn_like(denoised_pred.flatten(0, 1)),
                            next_timestep * torch.ones(
                                [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                        ).unflatten(0, denoised_pred.shape[:2])

            if collect_denoising_difficulty:
                # The endpoint is the x0 prediction at the smallest configured
                # grid point, matching the absolute oracle used during training.
                endpoint_step = min(_difficulty_steps, key=lambda item: item["timestep"])
                endpoint = endpoint_step["x0"]

                # Rebuttal E12 (opt-in via env REFGAP_OUT): from the SAME block
                # start state, compare the full-grid endpoint with (i) a rerun of
                # the full grid with fresh re-noising (noise floor) and (ii) the
                # reference paths used in training when one intermediate grid
                # point is missing (tau 750 or 500). Uses the warped grid.
                import os as _os
                _refgap_out = _os.environ.get("REFGAP_OUT")
                if _refgap_out and block_index > 0:
                    import json as _json
                    _t2w = self._tau_to_warped
                    _paths = {
                        "full_rerun": [1000, 750, 500, 250],
                        "miss750": [1000, 500, 250],
                        "miss500": [1000, 750, 250],
                        # 2026-11-10: the conf scheduler also jumps straight from
                        # full noise to the smallest grid point, which skips BOTH
                        # intermediate points. Measure that path too.
                        "miss_both": [1000, 250],
                    }
                    _rec = {"block_id": int(block_index)}
                    for _pname, _taus in _paths.items():
                        _x = _block_start_noisy
                        _ws = [int(_t2w[t]) for t in _taus]
                        for _k, _w in enumerate(_ws):
                            _ts = torch.ones([batch_size, current_num_frames], device=noise.device, dtype=torch.int64) * _w
                            _out = self.generator(
                                noisy_image_or_video=_x, conditional_dict=conditional_dict, timestep=_ts,
                                kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache,
                                current_start=current_start_frame * self.frame_seq_length,
                                num_frame_per_block=current_num_frames)
                            _x0 = _out[1]
                            if _k + 1 < len(_ws):
                                _x = self.scheduler.add_noise(
                                    _x0.flatten(0, 1), torch.randn_like(_x0.flatten(0, 1)),
                                    _ws[_k + 1] * torch.ones([batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                                ).unflatten(0, _x0.shape[:2])
                        _rec[_pname] = float(((_x0.float() - endpoint.float()) ** 2).mean().item())
                    for _st in _difficulty_steps:
                        _rec[f"pre_exit_err_t{int(_st['timestep'])}"] = float(((_st["x0"].float() - endpoint.float()) ** 2).mean().item())
                    with open(f"{_refgap_out}.rank{_os.environ.get('LOCAL_RANK', 0)}", "a") as _f:
                        _f.write(_json.dumps(_rec) + "\n")

                # Latent-motion statistic: mean adjacent-frame MSE within the
                # block, including the boundary from the previous block when
                # available. For a first frame-wise block there is no adjacent
                # pair, so the raw value is left empty.
                motion_sequence = endpoint
                if previous_endpoint_frame is not None:
                    motion_sequence = torch.cat(
                        [previous_endpoint_frame.unsqueeze(1), endpoint], dim=1
                    )
                if motion_sequence.shape[1] > 1:
                    motion_stat = (
                        (motion_sequence[:, 1:].float() - motion_sequence[:, :-1].float()) ** 2
                    ).mean(dim=(1, 2, 3, 4)).cpu().tolist()
                else:
                    motion_stat = [None] * batch_size
                previous_endpoint_frame = endpoint[:, -1].detach()

                for step in _difficulty_steps:
                    endpoint_mse = (
                        (step["x0"].float() - endpoint.float()) ** 2
                    ).mean(dim=(1, 2, 3, 4))
                    oracle_confidence = (
                        1.0 - (endpoint_mse / self.conf_oracle_e_ref).clamp(0.0, 1.0)
                    ) * self.conf_oracle_c_max_snap
                    for batch_index in range(batch_size):
                        denoising_difficulty_records.append({
                            "batch_index": int(batch_index),
                            "block_id": int(block_index),
                            "timestep": int(step["timestep"]),
                            "endpoint_mse": float(endpoint_mse[batch_index].item()),
                            "oracle_confidence": float(oracle_confidence[batch_index].item()),
                            "predicted_confidence": step["predicted_confidence"][batch_index],
                            "motion_stat": motion_stat[batch_index],
                        })

            # ----- Per-block NFE bookkeeping -----
            # Both branches above produced `_block_nfe` and `_block_t_trace`.
            # Append them to the per-call accumulators. KV-cache refresh
            # forwards (Step 3.3) are NOT counted because they don't produce
            # a new denoised_pred.
            nfe_per_block.append(int(_block_nfe))
            t_trajectory_per_block.append(list(_block_t_trace))

            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Record first-chunk latency (denoising only, before KV cache refresh).
            if report_timing and block_index == 0:
                torch.cuda.synchronize()
                self.first_chunk_time = time.time() - _first_block_start
                print(f"First chunk time: {self.first_chunk_time:.2f}s")

            # Step 3.3: rerun with timestep zero to update KV cache using clean context
            context_timestep = torch.ones_like(timestep) * self.args.context_noise

            self.generator(
                noisy_image_or_video=denoised_pred,
                conditional_dict=conditional_dict,
                timestep=context_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=current_start_frame * self.frame_seq_length,
            )

            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_time = block_start.elapsed_time(block_end)
                block_times.append(block_time)

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        if profile:
            # End diffusion timing and synchronize CUDA
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()
        if rectified_tf:
            mean = torch.load('laboratory/mean.pt').to(output.device)
            std = torch.load('laboratory/std.pt').to(output.device)
            noise = torch.randn_like(output).to(output.device)
            output -= mean

        # Record diffusion time (excluding VAE decode).
        if report_timing:
            torch.cuda.synchronize()
            self.last_generation_time = time.time() - self._gen_start_time

        # Persist NFE statistics for this call so external callers (e.g.
        # inference.py) can read them after `inference()` returns.
        self.last_nfe_per_block = list(nfe_per_block)
        self.last_nfe_total = int(sum(nfe_per_block))
        self.last_t_trajectory_per_block = list(t_trajectory_per_block)
        if _is_dsa and _dsa_log:
            import json as _json
            with open(f"{_dsa_log}.rank{_os.environ.get('LOCAL_RANK', '0')}", "a") as _f:
                _f.write(_json.dumps({"mode": _dsa_mode, "c": _dsa_c_traces}) + "\n")
        self.last_denoising_difficulty_records = (
            list(denoising_difficulty_records)
            if collect_denoising_difficulty else None
        )

        # Step 4: Decode the output
        video = self.vae.decode_to_pixel(output, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)

        if profile:
            # End VAE timing and synchronize CUDA
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output
        else:
            return video

    def _kv_cache_size_for_layer(self, block_index: int) -> int:
        model = self.generator.model
        restricted_layers = getattr(model, "restricted_layers_set", set())
        restricted_window = int(getattr(model, "restricted_window", 0))
        if block_index in restricted_layers and restricted_window == 1:
            return int(self.num_frame_per_block) * self.frame_seq_length
        if self.local_attn_size != -1:
            return self.local_attn_size * self.frame_seq_length
        return 32760

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []

        for block_index in range(self.num_transformer_blocks):
            kv_cache_size = self._kv_cache_size_for_layer(block_index)
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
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
