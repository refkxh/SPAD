from pipeline import SelfForcingTrainingPipeline
import torch.nn.functional as F
from typing import Optional, Tuple
import torch

from model.base import SelfForcingModel


class DMD(SelfForcingModel):
    def __init__(self, args, device):
        """
        Initialize the DMD (Distribution Matching Distillation) module.
        This class is self-contained and compute generator and fake score losses
        in the forward pass.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.same_step_across_blocks = getattr(args, "same_step_across_blocks", True)
        self.num_training_frames = getattr(args, "num_training_frames", 21)

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        # this will be init later with fsdp-wrapped modules
        self.inference_pipeline: SelfForcingTrainingPipeline = None

        # Step 2: Initialize all dmd hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        if hasattr(args, "real_guidance_scale"):
            self.real_guidance_scale = args.real_guidance_scale
            self.fake_guidance_scale = args.fake_guidance_scale
        else:
            self.real_guidance_scale = args.guidance_scale
            self.fake_guidance_scale = 0.0
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.ts_schedule = getattr(args, "ts_schedule", True)
        self.ts_schedule_max = getattr(args, "ts_schedule_max", False)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

        # ==================================================================
        # Conf-loss hyperparameters: PURE oracle MSE supervision.
        # When `conf_loss.enabled=False` (default), conf_buffer is empty and
        # generator_loss behaves exactly like the original DMD baseline.
        # When True, after `conf_warmup_steps` steps of pure DMD warmup, an
        # oracle MSE term is added to the generator loss with weight
        # `lambda_conf`. The oracle target is a grid-aware progress signal
        # built from the trajectory's per-step delta (see
        # SelfForcingTrainingPipeline for the exact construction).
        # ==================================================================
        conf_loss_cfg = getattr(args, "conf_loss", None)
        self.conf_loss_enabled = bool(getattr(conf_loss_cfg, "enabled", False)) if conf_loss_cfg is not None else False
        self.conf_warmup_steps = int(getattr(conf_loss_cfg, "warmup_steps", 100)) if conf_loss_cfg is not None else 100
        self.lambda_conf = float(getattr(conf_loss_cfg, "lambda_conf", 1.0)) if conf_loss_cfg is not None else 1.0
        # Rebuttal E16: DSA-style head trained with the teacher-referenced loss
        #   L = c * sg[d(x0_G, x0_R)] - lambda_dsa * log c   (Le et al., 2026, Eq. 4)
        _ad = getattr(args, "adaptive_denoising", None)
        _ch = getattr(_ad, "conf_head", None) if _ad is not None else None
        self.dsa = str(getattr(_ch, "type", "conv")) == "dsa" if _ch is not None else False
        self.dsa_lambda = float(getattr(conf_loss_cfg, "dsa_lambda", 0.2)) if conf_loss_cfg is not None else 0.2


    def _compute_kl_grad(
        self, noisy_image_or_video: torch.Tensor,
        estimated_clean_image_or_video: torch.Tensor,
        timestep: torch.Tensor,
        conditional_dict: dict, unconditional_dict: dict,
        normalization: bool = True
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the KL grad (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - noisy_image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - estimated_clean_image_or_video: a tensor with shape [B, F, C, H, W] representing the estimated clean image or video.
            - timestep: a tensor with shape [B, F] containing the randomly generated timestep.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - normalization: a boolean indicating whether to normalize the gradient.
        Output:
            - kl_grad: a tensor representing the KL grad.
            - kl_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        # Step 1: Compute the fake score
        _, pred_fake_image_cond = self.fake_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep
        )

        if self.fake_guidance_scale != 0.0:
            _, pred_fake_image_uncond = self.fake_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=unconditional_dict,
                timestep=timestep
            )
            pred_fake_image = pred_fake_image_cond + (
                pred_fake_image_cond - pred_fake_image_uncond
            ) * self.fake_guidance_scale
        else:
            pred_fake_image = pred_fake_image_cond

        # Step 2: Compute the real score
        # We compute the conditional and unconditional prediction
        # and add them together to achieve cfg (https://arxiv.org/abs/2207.12598)
        _, pred_real_image_cond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep
        )

        _, pred_real_image_uncond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=unconditional_dict,
            timestep=timestep
        )

        pred_real_image = pred_real_image_cond + (
            pred_real_image_cond - pred_real_image_uncond
        ) * self.real_guidance_scale

        # Step 3: Compute the DMD gradient (DMD paper eq. 7).
        grad = (pred_fake_image - pred_real_image)

        # TODO: Change the normalizer for causal teacher
        if normalization:
            # Step 4: Gradient normalization (DMD paper eq. 8).
            p_real = (estimated_clean_image_or_video - pred_real_image)
            normalizer = torch.abs(p_real).mean(dim=[1, 2, 3, 4], keepdim=True)
            grad = grad / normalizer
        grad = torch.nan_to_num(grad)

        return grad, {
            "dmdtrain_gradient_norm": torch.mean(torch.abs(grad)).detach(),
            "timestep": timestep.detach()
        }

    def compute_distribution_matching_loss(
        self,
        image_or_video: torch.Tensor,
        conditional_dict: dict,
        unconditional_dict: dict,
        gradient_mask: Optional[torch.Tensor] = None,
        denoised_timestep_from: int = 0,
        denoised_timestep_to: int = 0
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the DMD loss (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - gradient_mask: a boolean tensor with the same shape as image_or_video indicating which pixels to compute loss .
        Output:
            - dmd_loss: a scalar tensor representing the DMD loss.
            - dmd_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        original_latent = image_or_video

        batch_size, num_frame = image_or_video.shape[:2]

        with torch.no_grad():
            # Step 1: Randomly sample timestep based on the given schedule and corresponding noise
            min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
            max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
            timestep = self._get_timestep(
                min_timestep,
                max_timestep,
                batch_size,
                num_frame,
                self.num_frame_per_block,
                uniform_timestep=True
            )

            # TODO:should we change it to `timestep = self.scheduler.timesteps[timestep]`?
            if self.timestep_shift > 1:
                timestep = self.timestep_shift * \
                    (timestep / 1000) / \
                    (1 + (self.timestep_shift - 1) * (timestep / 1000)) * 1000
            timestep = timestep.clamp(self.min_step, self.max_step)

            noise = torch.randn_like(image_or_video)
            noisy_latent = self.scheduler.add_noise(
                image_or_video.flatten(0, 1),
                noise.flatten(0, 1),
                timestep.flatten(0, 1)
            ).detach().unflatten(0, (batch_size, num_frame))

            # Step 2: Compute the KL grad
            grad, dmd_log_dict = self._compute_kl_grad(
                noisy_image_or_video=noisy_latent,
                estimated_clean_image_or_video=original_latent,
                timestep=timestep,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict
            )

        if gradient_mask is not None:
            # Useless if we set always 21 latent frames
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            )[gradient_mask], (original_latent.double() - grad.double()).detach()[gradient_mask], reduction="mean")
        else:
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            ), (original_latent.double() - grad.double()).detach(), reduction="mean")
        return dmd_loss, dmd_log_dict

    def _compute_conf_loss(self, conf_buffer, step: int = 0) -> Tuple[torch.Tensor, dict]:
        """Pure oracle MSE supervision for ConfHead.

        Each entry of `conf_buffer` is a dict with keys:
            - c_pred:      tensor (B, num_blocks_in_step), with grad w.r.t.
                           ConfHead parameters.
            - c_oracle:    grid-aware progress target derived from the
                           trajectory's own block-final x0 prediction.
                           No grad.
            - delta:       detached scalar (||x0_step - x0_block_final||^2
                           mean), kept only for logging.
            - t_cur:       int (timestep at this step).
            - block_index: int (>= 1; block 0 is excluded by construction).

        Returns:
            conf_loss: scalar tensor (oracle MSE). When buffer is empty,
                       returns a zero scalar tensor.
            log_dict:  dict with diagnostic stats. When buffer is empty,
                       returns an empty dict so wandb timesteps for conf-*
                       remain consistent with iters that actually had
                       supervision.
        """
        if not conf_buffer:
            zero = torch.zeros((), device=self.device)
            return zero, {}

        # Oracle MSE: defined for ALL entries (every entry carries
        # `c_oracle` produced by the grid-aware progress formula).
        c_preds = torch.cat([entry["c_pred"].reshape(-1) for entry in conf_buffer], dim=0)
        c_targets = torch.cat([entry["c_oracle"].reshape(-1) for entry in conf_buffer], dim=0)
        oracle_loss = F.mse_loss(c_preds.float(), c_targets.float(), reduction="mean")
        conf_loss = oracle_loss

        # ============================================================
        # Distribution stats for c_oracle target + ConfHead pred.
        #
        # Purpose: surface the train-time pred/target gap at a glance
        # and enable principled tuning of `c_max_snap`. Histogram bins
        # are fixed at [0,0.1), [0.1,0.2), ..., [0.9,1.0], divided by
        # total count to yield per-bin frequency in [0,1] (cross-step
        # comparable independent of buffer size).
        # ============================================================
        def _dist_stats(t: torch.Tensor, prefix: str) -> dict:
            """Return mean/std/min/max/quantiles + 10-bin histogram in [0,1]."""
            t = t.detach().float().reshape(-1)
            if t.numel() == 0:
                return {}
            stats = {
                f"{prefix}_mean": t.mean(),
                f"{prefix}_std": t.std(unbiased=False) if t.numel() > 1 else torch.zeros((), device=t.device),
                f"{prefix}_min": t.min(),
                f"{prefix}_max": t.max(),
            }
            try:
                qs = torch.quantile(t, torch.tensor([0.1, 0.5, 0.9], device=t.device))
                stats[f"{prefix}_p10"] = qs[0]
                stats[f"{prefix}_p50"] = qs[1]
                stats[f"{prefix}_p90"] = qs[2]
            except RuntimeError:
                pass
            t_clip = t.clamp(0.0, 1.0)
            hist = torch.histc(t_clip, bins=10, min=0.0, max=1.0)
            total = hist.sum().clamp(min=1.0)
            freq = hist / total
            for i in range(10):
                stats[f"{prefix}_hist_bin{i}"] = freq[i]
            return stats

        log_dict = {
            "conf_num_steps": len(conf_buffer),
            # Legacy-compatible top-line scalars (kept for wandb chart
            # continuity with previous runs).
            "conf_pred_mean": c_preds.detach().float().mean(),
            "conf_target_mean": c_targets.detach().float().mean(),
            "conf_loss_oracle": oracle_loss.detach(),
        }
        # delta distribution (raw error before sigmoid) — informs (alpha, beta).
        deltas = [e["delta"].float() for e in conf_buffer if "delta" in e]
        if deltas:
            deltas_t = torch.stack(deltas)
            log_dict["conf_oracle_delta_mean"] = deltas_t.mean()
            log_dict.update(_dist_stats(deltas_t, "conf_oracle_delta"))
        # Oracle-target distribution + matching ConfHead pred distribution.
        log_dict.update(_dist_stats(c_targets, "conf_target_oracle"))
        log_dict.update(_dist_stats(c_preds, "conf_pred_oracle"))
        return conf_loss, log_dict

    def _compute_dsa_conf_loss(self, conf_buffer, pred_image, conditional_dict, unconditional_dict, step: int = 0):
        """Rebuttal E16: DSA teacher-referenced confidence loss.

        One grid level t is chosen per iteration (deterministic in `step`, so all
        FSDP ranks make the same real-score calls). The full-video noisy input at t
        is assembled from the recorded per-block generator inputs (block 0 and any
        block without an entry at t are noised from the detached final output), the
        CFG teacher x0 prediction x0_R is computed once, and every entry at t gets
        L = c * sg[mean((x0_G - x0_R)^2)] - lambda * log c.
        """
        import random as _random
        if not conf_buffer:
            return torch.zeros((), device=self.device), {}
        ts = sorted({int(e["t_cur"]) for e in conf_buffer})
        t = ts[_random.Random(int(step)).randrange(len(ts))]
        entries = [e for e in conf_buffer if int(e["t_cur"]) == t]
        B, Fr = pred_image.shape[:2]
        nfpb = self.num_frame_per_block
        with torch.no_grad():
            tt = torch.full((B, Fr), t, device=pred_image.device, dtype=torch.long)
            xt = self.scheduler.add_noise(
                pred_image.detach().flatten(0, 1), torch.randn_like(pred_image.flatten(0, 1)), tt.flatten(0, 1)
            ).unflatten(0, (B, Fr))
            for e in entries:
                b = int(e["block_index"])
                xt[:, b * nfpb:(b + 1) * nfpb] = e["x_t"].to(xt.dtype)
            _, xr_c = self.real_score(noisy_image_or_video=xt, conditional_dict=conditional_dict, timestep=tt)
            _, xr_u = self.real_score(noisy_image_or_video=xt, conditional_dict=unconditional_dict, timestep=tt)
            xr = xr_c + (xr_c - xr_u) * self.real_guidance_scale
        terms, ds, cs = [], [], []
        for e in entries:
            b = int(e["block_index"])
            d = ((e["x0_dsa"].float() - xr[:, b * nfpb:(b + 1) * nfpb].float()) ** 2).mean(dim=(1, 2, 3, 4))
            c = e["c_pred"].float().reshape(B, -1).mean(dim=1)
            terms.append(c * d.detach() - self.dsa_lambda * torch.log(c.clamp_min(1e-6)))
            ds.append(d.detach()); cs.append(c.detach())
        loss = torch.cat(terms).mean()
        ds, cs = torch.cat(ds), torch.cat(cs)
        c_star = (self.dsa_lambda / ds.clamp_min(1e-8)).clamp(max=1.0)
        return loss, {"conf_pred_mean": cs.mean(), "conf_target_mean": c_star.mean(),
                      "conf_oracle_delta_mean": ds.mean(), "conf_num_steps": len(entries),
                      "dsa_t": float(t), "dsa_d_mean": ds.mean(), "dsa_c_mean": cs.mean(),
                      "dsa_c_std": cs.std() if cs.numel() > 1 else torch.zeros((), device=cs.device),
                      "dsa_c_star_mean": (self.dsa_lambda / ds.clamp_min(1e-8)).clamp(max=1.0).mean()}

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        step: int = 0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and compute the DMD loss.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
            - step: current global training step (used to gate conf_loss after warmup).
        Output:
            - loss: a scalar tensor representing the generator loss.
            - generator_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        # Step 1: Unroll generator to obtain fake videos
        pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to, conf_buffer = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent
        )

        # Step 2: Compute the DMD loss
        dmd_loss, dmd_log_dict = self.compute_distribution_matching_loss(
            image_or_video=pred_image,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=gradient_mask,
            denoised_timestep_from=denoised_timestep_from,
            denoised_timestep_to=denoised_timestep_to
        )

        # Step 3: Optional conf-loss (S3). Only active when conf_loss.enabled,
        # and only after `conf_warmup_steps` of pure DMD warmup. During
        # warmup, we still compute the buffer (cheap) for logging stats but
        # add 0 * conf_loss so the head's parameters get no gradient yet.
        # When the buffer is empty for this iter (no non-exit block-1+
        # step, e.g. when exit_flag_index == 0), `_compute_conf_loss`
        # returns an empty log dict and we skip writing `conf_loss` /
        # `conf_loss_active` as well, so all conf-* wandb timesteps stay
        # consistent (one row per iter that actually had supervision).
        total_loss = dmd_loss
        if self.conf_loss_enabled:
            if self.dsa:
                conf_loss, conf_log = self._compute_dsa_conf_loss(
                    conf_buffer, pred_image, conditional_dict, unconditional_dict, step=step)
            else:
                conf_loss, conf_log = self._compute_conf_loss(conf_buffer, step=step)
            if conf_log:
                dmd_log_dict.update(conf_log)
                if step >= self.conf_warmup_steps:
                    total_loss = total_loss + self.lambda_conf * conf_loss
                    dmd_log_dict["conf_loss"] = conf_loss.detach()
                    dmd_log_dict["conf_loss_active"] = 1.0
                else:
                    dmd_log_dict["conf_loss"] = conf_loss.detach()
                    dmd_log_dict["conf_loss_active"] = 0.0

        return total_loss, dmd_log_dict

    def critic_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        step: int = 0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and train the critic with generated samples.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
            - step: current global training step (used to gate conf_loss after warmup; S4-β v2.2).
        Output:
            - loss: a scalar tensor representing the generator loss.
            - critic_log_dict: a dictionary containing the intermediate tensors for logging.
              Additionally carries (S4-β v2.2):
                - "_conf_loss_critic":  scalar tensor with grad to ConfHead params,
                                        scaled by `lambda_conf_critic`. The trainer
                                        is expected to call `.backward()` on this
                                        tensor BEFORE the critic backward so that
                                        ConfHead grads accumulate alongside critic
                                        grads (and survive cross-rank all_reduce
                                        in the trainer). When the buffer is empty
                                        or warmup hasn't finished, this key is
                                        absent.
                - "conf_loss_critic":   detached scalar for wandb (always set when
                                        a buffer was produced, regardless of
                                        warmup gate).
        """

        # Step 1: Run generator on backward simulated noisy input.
        #
        # ----- S4-β v2.2: harvest ConfHead gradients from this critic-step
        # rollout. -----
        # The whole `_run_generator(...)` is enclosed in `torch.no_grad()` so
        # the backbone forward consumes O(B,21,...) activations only and the
        # backbone autograd graph is fully suppressed (matches v2.1 critic
        # behaviour and the original budget). However, every conf-driven
        # forward inside the inner loop calls `WanDiffusionWrapper.forward`
        # with `conf_head_with_grad=True`, which wraps the ConfHead-only
        # invocation in `torch.enable_grad()` and feeds it `pred_x0.detach()`.
        # Result: the autograd graph that flows into ConfHead parameters is
        # built INSIDE `no_grad`, anchored at a leaf (`pred_x0.detach()`),
        # and is fully self-contained; it can be back-propagated in the
        # trainer to produce ConfHead grads, while the backbone receives
        # NO gradient through this path. Consequently ConfHead can be
        # trained on every critic step too, raising its effective sample
        # count from 1× to `dfake_gen_update_ratio`× per outer iter.
        with torch.no_grad():
            generated_image, _, denoised_timestep_from, denoised_timestep_to, conf_buffer = self._run_generator(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                initial_latent=initial_latent
            )

        # Step 2: Compute the fake prediction
        min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
        max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
        critic_timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=True
        )

        if self.timestep_shift > 1:
            critic_timestep = self.timestep_shift * \
                (critic_timestep / 1000) / (1 + (self.timestep_shift - 1) * (critic_timestep / 1000)) * 1000

        critic_timestep = critic_timestep.clamp(self.min_step, self.max_step)

        critic_noise = torch.randn_like(generated_image)
        noisy_generated_image = self.scheduler.add_noise(
            generated_image.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, image_or_video_shape[:2])

        _, pred_fake_image = self.fake_score(
            noisy_image_or_video=noisy_generated_image,
            conditional_dict=conditional_dict,
            timestep=critic_timestep
        )

        # Step 3: Compute the denoising loss for the fake critic
        if self.args.denoising_loss_type == "flow":
            from utils.wan_wrapper import WanDiffusionWrapper
            flow_pred = WanDiffusionWrapper._convert_x0_to_flow_pred(
                scheduler=self.scheduler,
                x0_pred=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            )
            pred_fake_noise = None
        else:
            flow_pred = None
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            ).unflatten(0, image_or_video_shape[:2])

        denoising_loss = self.denoising_loss_func(
            x=generated_image.flatten(0, 1),
            x_pred=pred_fake_image.flatten(0, 1),
            noise=critic_noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=critic_timestep.flatten(0, 1),
            flow_pred=flow_pred
        )

        # Step 5: Debugging Log
        critic_log_dict = {
            "critic_timestep": critic_timestep.detach()
        }

        # ----- S4-β v2.2: ConfHead loss on this critic-step rollout -----
        # `conf_buffer` was populated during the no_grad rollout above; its
        # `c_pred` entries carry an autograd graph that flows ONLY into
        # ConfHead parameters (backbone is no_grad + `pred_x0.detach()` cuts
        # the link). We compute the same anchor+oracle blended loss as the
        # generator path, gate it by `conf_warmup_steps`, and stash it in
        # `critic_log_dict` under a private key `_conf_loss_critic` so the
        # trainer can backward it before/after critic_loss.backward(). The
        # public scalar `conf_loss_critic` is also recorded for wandb.
        if self.conf_loss_enabled and conf_buffer and not self.dsa:
            conf_loss_critic, conf_log_critic = self._compute_conf_loss(conf_buffer, step=step)
            # Mirror generator-path warmup gating: the loss exists for
            # logging from step 0, but only carries grad after warmup.
            critic_log_dict["conf_loss_critic"] = conf_loss_critic.detach()
            for k, v in conf_log_critic.items():
                # Avoid colliding with generator-step logs by prefixing with
                # `critic_` for the diagnostic stats. The blend weight,
                # number-of-samples and pred/target means are useful to see
                # whether the critic-step distribution differs from the
                # generator-step one.
                critic_log_dict[f"critic_{k}"] = v
            if step >= self.conf_warmup_steps:
                # Apply the SAME `lambda_conf` weight as the generator path
                # so that ConfHead's effective per-step gradient magnitude
                # is consistent. A separate `lambda_conf_critic` knob can
                # be exposed later if we need to attenuate critic-step
                # contributions; for now, parity with generator-step is
                # the simplest sound default.
                critic_log_dict["_conf_loss_critic"] = self.lambda_conf * conf_loss_critic
                critic_log_dict["conf_loss_critic_active"] = 1.0
            else:
                critic_log_dict["conf_loss_critic_active"] = 0.0

        return denoising_loss, critic_log_dict

    @torch.no_grad()
    def _prepare_generator_input(self, ode_latent: torch.Tensor, tf=False, causal = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given a tensor containing the whole ODE sampling trajectories,
        randomly choose an intermediate timestep and return the latent as well as the corresponding timestep.
        Input:
            - ode_latent: a tensor containing the whole ODE sampling trajectories [batch_size, num_denoising_steps, num_frames, num_channels, height, width].
        Output:
            - noisy_input: a tensor containing the selected latent [batch_size, num_frames, num_channels, height, width].
            - timestep: a tensor containing the corresponding timestep [batch_size].
        """
        batch_size, num_denoising_steps, num_frames, num_channels, height, width = ode_latent.shape

        # Step 1: Randomly choose a timestep for each frame
        uniform_timestep = tf or (not causal)
        print(f'uniform_timestep is {uniform_timestep}')
        index = self._get_timestep(
            0,
            len(self.denoising_step_list),
            batch_size,
            num_frames,
            self.num_frame_per_block,
            uniform_timestep=uniform_timestep
        )
        print(f'before self._process_timestep(index), index is {index}')
        if self.args.i2v:
            index[:, 0] = len(self.denoising_step_list) - 1

        noisy_input = torch.gather(
            ode_latent, dim=1,
            index=index.reshape(batch_size, 1, num_frames, 1, 1, 1).expand(
                -1, -1, -1, num_channels, height, width).to(self.device)
        ).squeeze(1)

        timestep = self.denoising_step_list[index].to(self.device)
        print(f'index is {index}, timestep is {timestep}')
    

        return noisy_input, timestep