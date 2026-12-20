import math
import types
from typing import List, Optional
import torch
from torch import nn

from utils.scheduler import SchedulerInterface, FlowMatchScheduler
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.model import WanModel, RegisterTokens, GanAttentionBlock
from wan.modules.vae import _video_vae
from wan.modules.t5 import umt5_xxl
from wan.modules.causal_model import CausalWanModel


def _sinusoidal_timestep_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal timestep embedding.

    Args:
        timestep: (...,) tensor of timesteps (any shape).
        dim: embedding dimension (must be even).

    Returns:
        (..., dim) tensor of sinusoidal embeddings.
    """
    assert dim % 2 == 0, "Embedding dim must be even."
    half = dim // 2
    device = timestep.device
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=device) / half
    )
    args = timestep.float().unsqueeze(-1) * freqs  # (..., half)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return emb.to(timestep.dtype if timestep.is_floating_point() else torch.float32)


class _FiLM(nn.Module):
    """Standard FiLM modulation:  h' = h * (1 + gamma) + beta.

    `gen` is initialised to all-zeros so the module starts as identity (i.e.
    gamma=0, beta=0). This preserves the ConfHead init trick: the un-trained
    head still outputs sigmoid(init_bias) ≈ 0.10 regardless of timestep.
    """

    def __init__(self, t_emb_dim: int, n_channels: int):
        super().__init__()
        self.gen = nn.Linear(t_emb_dim, 2 * n_channels)
        # identity init: gamma=0, beta=0 at start
        nn.init.zeros_(self.gen.weight)
        nn.init.zeros_(self.gen.bias)
        self.n_channels = n_channels

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # h: (N, C, H, W),  t_emb: (N, t_emb_dim)
        gb = self.gen(t_emb)                                     # (N, 2C)
        gamma, beta = gb.chunk(2, dim=-1)                        # each (N, C)
        return h * (1.0 + gamma[..., None, None]) + beta[..., None, None]


class ConfHead(nn.Module):
    """Per-block confidence head for adaptive denoising.

    Reads BOTH the (detached) x0 prediction and the current noisy x_t (so the
    head sees the implicit residual delta = x_t - x0) together with the
    current timestep, and outputs one scalar in (0, 1) per block. The scalar
    is interpreted as the "remaining-progress fraction" used by the
    snap-to-grid scheduler in the DMD trajectory pipeline:
        t_next = (1 - c) * t_cur     →  snap floor to G_iter

    Architecture:
        Δ-aware visual stack:  cat([pred_x0, x_t - pred_x0])  → (B,F,32,H,W)
        Per-block frame pool:  → (B,n_blk,32,H,W) → flatten   → (B*n_blk,32,H,W)
        Conv stack with FiLM:
            Conv2d(32 → C1, k3,s2)  + GroupNorm + SiLU  + FiLM(t_emb)
            Conv2d(C1 → C2, k3,s2)  + GroupNorm + SiLU  + FiLM(t_emb)
        Multi-stat spatial pool:  cat([mean, std])           → (B*n_blk, 2*C2)
        Output projection:
            Linear(2*C2 → mlp_hidden) → SiLU → Linear(mlp_hidden → 1)
            sigmoid → c in (0,1).

    Design notes:
        * `delta_feat = x_t - pred_x0` is structurally close to the oracle
          target delta_i = mean((x0_at_step - x0_block_final)^2), so the
          input space carries the high-frequency residual that the target
          actually depends on.
        * The conv stack preserves spatial structure across two stride-2
          layers; the multi-stat pool (mean + std) then gives the projection
          a direct proxy for that residual.
        * `t_emb` is injected via FiLM (multiplicative gating on conv
          features) so it modulates visual features without occupying
          projection input width.

    Init trick:
        Last Linear weight=0, bias=-2.1972 ⇒ initial c ≈ 0.10, so an
        un-trained head produces a conservative skip that keeps NFE modest.
        FiLM `gen` weights/biases are also zero-initialised so the conv
        stack is initially unmodulated by timestep, ensuring the init
        c ≈ 0.10 invariant.
    """

    def __init__(
        self,
        x0_channels: int = 16,
        t_emb_dim: int = 128,
        mlp_hidden: int = 64,
        init_bias: float = -2.1972,
        conv_channels: tuple = (64, 96),
        gn_groups: int = 8,
    ):
        super().__init__()
        self.t_emb_dim = t_emb_dim
        # in_channels = pred_x0 (C) + delta (C) = 2C
        in_ch = 2 * x0_channels
        c1, c2 = int(conv_channels[0]), int(conv_channels[1])

        # Stride-2 conv stack: H/W -> H/2,W/2 -> H/4,W/4
        self.conv1 = nn.Conv2d(in_ch, c1, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=min(gn_groups, c1), num_channels=c1)
        self.film1 = _FiLM(t_emb_dim, c1)

        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=min(gn_groups, c2), num_channels=c2)
        self.film2 = _FiLM(t_emb_dim, c2)

        self.act = nn.SiLU()

        # Output projection. Input is mean+std pool over (H/4, W/4) of c2
        # channels, i.e. 2*c2-D. A small `mlp_hidden` is sufficient since the
        # features are already well-conditioned by the conv stack.
        self.mlp = nn.Sequential(
            nn.Linear(2 * c2, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 1),
        )
        # Init trick: zero weight + bias such that sigmoid(bias) ≈ 0.10.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, init_bias)

        # Cache for downstream sanity checks / logging.
        self.x0_channels = x0_channels
        self.conv_channels = (c1, c2)

    def forward(
        self,
        pred_x0: torch.Tensor,
        noisy_x_t: torch.Tensor,
        timestep: torch.Tensor,
        num_frame_per_block: int = 1,
    ) -> torch.Tensor:
        """Compute per-block confidence.

        Args:
            pred_x0:   (B, F, C, H, W) predicted clean latent (caller detaches).
            noisy_x_t: (B, F, C, H, W) current noisy input  (caller detaches).
            timestep:  (B, F) timestep tensor.
            num_frame_per_block: how many frames are bundled into one block.

        Returns:
            conf: (B, num_blocks) tensor in (0, 1).
        """
        B, F, C, H, W = pred_x0.shape
        assert noisy_x_t.shape == pred_x0.shape, (
            f"noisy_x_t shape {tuple(noisy_x_t.shape)} != pred_x0 shape {tuple(pred_x0.shape)}"
        )
        assert F % num_frame_per_block == 0, (
            f"F={F} must be divisible by num_frame_per_block={num_frame_per_block}"
        )
        num_blocks = F // num_frame_per_block

        # ---- Δ-aware visual stack ----
        # Δ = x_t - x0 carries the "how much denoising is left" signal that
        # the oracle target depends on. We concat along channel.
        delta_feat = noisy_x_t - pred_x0                                 # (B, F, C, H, W)
        vis = torch.cat([pred_x0, delta_feat], dim=2)                    # (B, F, 2C, H, W)

        # ---- Per-block frame pool ----
        vis = vis.reshape(B, num_blocks, num_frame_per_block, 2 * C, H, W)
        vis = vis.mean(dim=2)                                            # (B, n_blk, 2C, H, W)
        vis = vis.flatten(0, 1)                                          # (N=B*n_blk, 2C, H, W)

        # ---- Per-block representative timestep ----
        t_per_block = timestep.reshape(B, num_blocks, num_frame_per_block)[:, :, 0]
        t_emb = _sinusoidal_timestep_embedding(t_per_block, self.t_emb_dim)
        t_emb = t_emb.reshape(B * num_blocks, self.t_emb_dim)            # (N, t_emb_dim)

        # Align dtype with conv weights. Under FSDP mixed precision the
        # weights may be cast to bf16/fp16 at runtime, so we cannot
        # hard-code float32 here.
        target_dtype = self.conv1.weight.dtype
        vis = vis.to(target_dtype)
        t_emb = t_emb.to(target_dtype)

        # ---- Conv stack with FiLM modulation ----
        h = self.conv1(vis)                                              # (N, c1, H/2, W/2)
        h = self.act(self.norm1(h))
        h = self.film1(h, t_emb)

        h = self.conv2(h)                                                # (N, c2, H/4, W/4)
        h = self.act(self.norm2(h))
        h = self.film2(h, t_emb)

        # ---- Multi-stat spatial pool ----
        feat_mean = h.mean(dim=(-2, -1))                                 # (N, c2)
        feat_std = h.std(dim=(-2, -1), unbiased=False)                   # (N, c2)
        feat = torch.cat([feat_mean, feat_std], dim=-1)                  # (N, 2*c2)

        # ---- Output MLP ----
        c_logit = self.mlp(feat)                                         # (N, 1)
        c = torch.sigmoid(c_logit)
        return c.reshape(B, num_blocks)


class DSAConfHead(nn.Module):
    """Rebuttal E16: reimplementation of the DSA confidence head (Le et al., 2026).

    One learnable query token per selected DiT block cross-attends to that
    block's (detached) visual tokens of each AR block; the per-layer outputs
    are channel-concatenated, normalised and projected to a scalar logit, and
    a sigmoid gives c in (0, 1). The paper does not give widths / norm type,
    so we use LayerNorm and 8-head attention at the backbone width.
    """

    def __init__(self, dim: int = 1536, num_layers: int = 3, num_heads: int = 8, init_bias: float = 0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_layers, dim) * 0.02)
        self.kv_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.attns = nn.ModuleList([nn.MultiheadAttention(dim, num_heads, batch_first=True) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(num_layers * dim)
        self.proj = nn.Linear(num_layers * dim, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(self, feats, frame_seqlen: int, num_frame_per_block: int = 1) -> torch.Tensor:
        """feats: list of (B, F*frame_seqlen, D) tensors (one per layer). Returns (B, num_blocks)."""
        B, L, D = feats[0].shape
        tok = frame_seqlen * num_frame_per_block
        num_blocks = L // tok
        dtype = self.proj.weight.dtype
        outs = []
        for k, f in enumerate(feats):
            kv = self.kv_norms[k](f.detach().to(dtype).reshape(B * num_blocks, tok, D))
            q = self.queries[k].to(dtype).expand(B * num_blocks, 1, D)
            o, _ = self.attns[k](q, kv, kv, need_weights=False)
            outs.append(o[:, 0])
        h = self.out_norm(torch.cat(outs, dim=-1))
        return torch.sigmoid(self.proj(h)).reshape(B, num_blocks)


class WanTextEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)
        self.text_encoder.load_state_dict(
            torch.load("wan_models/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth",
                       map_location='cpu', weights_only=False)
        )

        self.tokenizer = HuggingfaceTokenizer(
            name="wan_models/Wan2.1-T2V-1.3B/google/umt5-xxl/", seq_len=512, clean='whitespace')

    @property
    def device(self):
        # Assume we are always on GPU
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(
            text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)

        for u, v in zip(context, seq_lens):
            u[v:] = 0.0  # set padding to 0.0

        return {
            "prompt_embeds": context
        }


class WanVAEWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

        # init model
        self.model = _video_vae(
            pretrained_path="wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth",
            z_dim=16,
        ).eval().requires_grad_(False)

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        # pixel: [batch_size, num_channels, num_frames, height, width]
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = [
            self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
            for u in pixel
        ]
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        # from [batch_size, num_frames, num_channels, height, width]
        # to [batch_size, num_channels, num_frames, height, width]
        zs = latent.permute(0, 2, 1, 3, 4)
        if use_cache:
            assert latent.shape[0] == 1, "Batch size must be 1 when using cache"

        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        if use_cache:
            decode_function = self.model.cached_decode
        else:
            decode_function = self.model.decode

        output = []
        for u in zs:
            output.append(decode_function(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0))
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output


class WanDiffusionWrapper(torch.nn.Module):
    def __init__(
            self,
            model_name="Wan2.1-T2V-1.3B",
            timestep_shift=8.0,
            is_causal=False,
            local_attn_size=-1,
            sink_size=0,
            restricted_layers=None,
            restricted_window=3,
            enable_conf_head=False,
            conf_head_t_emb_dim=128,
            conf_head_mlp_hidden=64,
            conf_head_init_bias=-2.1972,
            conf_head_conv_channels=(64, 96),
            conf_head_type="conv",
            dsa_layers=(13, 21, 29),
    ):
        super().__init__()

        if is_causal:
            # `restricted_layers` is a list of explicit 0-based layer indices to
            # restrict; pass `None` or an empty list to disable the feature.
            self.model = CausalWanModel.from_pretrained(
                f"wan_models/{model_name}/",
                local_attn_size=local_attn_size,
                sink_size=sink_size,
                restricted_layers=restricted_layers,
                restricted_window=restricted_window,
            )
        else:
            self.model = WanModel.from_pretrained(f"wan_models/{model_name}/")
        self.model.eval()

        # For non-causal diffusion, all frames share the same timestep
        self.uniform_timestep = not is_causal

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)

        self.seq_len = 32760  # [1, 21, 16, 60, 104]

        # Optional confidence head for adaptive denoising (DMD stage).
        # When `enable_conf_head=False` (default), the wrapper behaves exactly
        # as before. When True, a small MLP head is attached and `forward(...)`
        # can additionally return a per-block confidence tensor when
        # `return_conf=True` is passed at call time.
        self.enable_conf_head = enable_conf_head
        self.conf_head_type = conf_head_type
        self.dsa_layers = tuple(int(i) for i in dsa_layers)
        if enable_conf_head and conf_head_type == "dsa":
            self.conf_head = DSAConfHead(dim=self.model.dim, num_layers=len(self.dsa_layers))
        elif enable_conf_head:
            # x0 channel count for Wan VAE latent is 16. The ConfHead also
            # consumes the (detached) noisy x_t internally; `conv_channels`
            # controls the two-layer conv widths and defaults to (64, 96),
            # which keeps the head well below 1% of the backbone size.
            self.conf_head = ConfHead(
                x0_channels=16,
                t_emb_dim=conf_head_t_emb_dim,
                mlp_hidden=conf_head_mlp_hidden,
                init_bias=conf_head_init_bias,
                conv_channels=tuple(conf_head_conv_channels),
            )
        else:
            self.conf_head = None

        self.post_init()

    def enable_gradient_checkpointing(self) -> None:
        self.model.enable_gradient_checkpointing()

    def adding_cls_branch(self, atten_dim=1536, num_class=4, time_embed_dim=0) -> None:
        # NOTE: This is hard coded for WAN2.1-T2V-1.3B for now!!!!!!!!!!!!!!!!!!!!
        self._cls_pred_branch = nn.Sequential(
            # Input: [B, 384, 21, 60, 104]
            nn.LayerNorm(atten_dim * 3 + time_embed_dim),
            nn.Linear(atten_dim * 3 + time_embed_dim, 1536),
            nn.SiLU(),
            nn.Linear(atten_dim, num_class)
        )
        self._cls_pred_branch.requires_grad_(True)
        num_registers = 3
        self._register_tokens = RegisterTokens(num_registers=num_registers, dim=atten_dim)
        self._register_tokens.requires_grad_(True)

        gan_ca_blocks = []
        for _ in range(num_registers):
            block = GanAttentionBlock()
            gan_ca_blocks.append(block)
        self._gan_ca_blocks = nn.ModuleList(gan_ca_blocks)
        self._gan_ca_blocks.requires_grad_(True)
        # self.has_cls_branch = True

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert flow matching's prediction to x0 prediction.
        flow_pred: the prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = noise - x0
        x_t = (1-sigma_t) * x0 + sigma_t * noise
        we have x0 = x_t - sigma_t * pred
        see derivations https://chatgpt.com/share/67bf8589-3d04-8008-bc6e-4cf1a24e2d0e
        """
        # use higher precision for calculations
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device), [flow_pred, xt,
                                                        self.scheduler.sigmas,
                                                        self.scheduler.timesteps]
        )

        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        x0_pred = xt - sigma_t * flow_pred
        return x0_pred.to(original_dtype)

    @staticmethod
    def _convert_x0_to_flow_pred(scheduler, x0_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert x0 prediction to flow matching's prediction.
        x0_pred: the x0 prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = (x_t - x_0) / sigma_t
        """
        # use higher precision for calculations
        original_dtype = x0_pred.dtype
        x0_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(x0_pred.device), [x0_pred, xt,
                                                      scheduler.sigmas,
                                                      scheduler.timesteps]
        )
        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        flow_pred = (xt - x0_pred) / sigma_t
        return flow_pred.to(original_dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor, conditional_dict: dict,
        timestep: torch.Tensor, kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        
        classify_mode: Optional[bool] = False, # DF
        concat_time_embeddings: Optional[bool] = False, #DF
        clean_x: Optional[torch.Tensor] = None, # TF
        aug_t: Optional[torch.Tensor] = None, # for TF clean GT, if it's also noisy and needs denoising by the model, aug_t is its timestep
        
        cache_start: Optional[int] = None,
        return_conf: Optional[bool] = False,
        conf_head_with_grad: Optional[bool] = False,
        num_frame_per_block: Optional[int] = 1,
    ) -> torch.Tensor:
        prompt_embeds = conditional_dict["prompt_embeds"]

        # [B, F] -> [B]
        if self.uniform_timestep:
            input_timestep = timestep[:, 0]
        else:
            input_timestep = timestep

        logits = None
        _dsa = (return_conf and self.enable_conf_head and self.conf_head is not None
                and self.conf_head_type == "dsa" and kv_cache is not None)
        if _dsa:
            # Under FSDP `self.model` is a wrapper whose __setattr__ does not reach
            # the inner CausalWanModel; set the capture state on the real module.
            _inner = self.model
            while hasattr(_inner, "_fsdp_wrapped_module"):
                _inner = _inner._fsdp_wrapped_module
            _inner._capture_layers = set(self.dsa_layers)
            _inner._captured = {}
        # X0 prediction
        if kv_cache is not None:
            flow_pred = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
                cache_start=cache_start
            ).permute(0, 2, 1, 3, 4)
        else:
            if clean_x is not None:
                # teacher forcing
                flow_pred = self.model(
                    noisy_image_or_video.permute(0, 2, 1, 3, 4), # => [B, C, F, H, W]
                    t=input_timestep, context=prompt_embeds,
                    seq_len=self.seq_len,
                    clean_x=clean_x.permute(0, 2, 1, 3, 4), # => [B, C, F, H, W]
                    aug_t=aug_t,
                ).permute(0, 2, 1, 3, 4)
            else:
                # diffusion forcing or bidirectional
                if classify_mode:
                    flow_pred, logits = self.model(
                        noisy_image_or_video.permute(0, 2, 1, 3, 4),
                        t=input_timestep, context=prompt_embeds,
                        seq_len=self.seq_len,
                        classify_mode=True,
                        register_tokens=self._register_tokens,
                        cls_pred_branch=self._cls_pred_branch,
                        gan_ca_blocks=self._gan_ca_blocks,
                        concat_time_embeddings=concat_time_embeddings
                    )
                    flow_pred = flow_pred.permute(0, 2, 1, 3, 4)
                else:
                    flow_pred = self.model(
                        noisy_image_or_video.permute(0, 2, 1, 3, 4),
                        t=input_timestep, context=prompt_embeds,
                        seq_len=self.seq_len
                    ).permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, flow_pred.shape[:2])

        # Optional confidence head: returns per-block confidence in (0, 1).
        # `pred_x0` is detached before being fed into the head so that the
        # confidence head's gradients do not flow back into the main generator.
        # When `conf_head_with_grad=True`, we wrap the conf-head call in
        # `torch.enable_grad()` so that `c` carries gradients w.r.t. ConfHead
        # parameters even when the surrounding generator forward is executed
        # under `torch.no_grad()` (this is the case in the trajectory inner
        # loop). Because the input `pred_x0.detach()` is a leaf w.r.t. autograd,
        # gradients from `c` only flow into ConfHead parameters and never
        # leak back into the main generator.
        conf = None
        if _dsa:
            feats = [_inner._captured[i] for i in self.dsa_layers]
            _inner._capture_layers = None
            _inner._captured = {}
            H, W = noisy_image_or_video.shape[-2:]
            frame_seqlen = (H // 2) * (W // 2)
            with torch.enable_grad() if conf_head_with_grad else torch.no_grad():
                conf = self.conf_head(feats, frame_seqlen, num_frame_per_block=num_frame_per_block)
        elif return_conf and self.enable_conf_head and self.conf_head is not None:
            # Feed both the (detached) predicted x0 and the (detached) noisy
            # x_t so the head can read the residual delta = x_t - x0_pred,
            # which is structurally close to the oracle target's delta
            # (||x0_step - x0_final||^2). Both inputs are detached so
            # gradients only flow into ConfHead parameters (never back into
            # the main generator backbone).
            x_t_detached = noisy_image_or_video.detach()
            if conf_head_with_grad:
                with torch.enable_grad():
                    conf = self.conf_head(
                        pred_x0.detach(),
                        x_t_detached,
                        timestep,
                        num_frame_per_block=num_frame_per_block,
                    )
            else:
                conf = self.conf_head(
                    pred_x0.detach(),
                    x_t_detached,
                    timestep,
                    num_frame_per_block=num_frame_per_block,
                )

        if logits is not None:
            if return_conf:
                return flow_pred, pred_x0, logits, conf
            return flow_pred, pred_x0, logits

        if return_conf:
            return flow_pred, pred_x0, conf

        return flow_pred, pred_x0

    def get_scheduler(self) -> SchedulerInterface:
        """
        Update the current scheduler with the interface's static method
        """
        scheduler = self.scheduler
        scheduler.convert_x0_to_noise = types.MethodType(
            SchedulerInterface.convert_x0_to_noise, scheduler)
        scheduler.convert_noise_to_x0 = types.MethodType(
            SchedulerInterface.convert_noise_to_x0, scheduler)
        scheduler.convert_velocity_to_x0 = types.MethodType(
            SchedulerInterface.convert_velocity_to_x0, scheduler)
        self.scheduler = scheduler
        return scheduler

    def post_init(self):
        """
        A few custom initialization steps that should be called after the object is created.
        Currently, the only one we have is to bind a few methods to scheduler.
        We can gradually add more methods here if needed.
        """
        self.get_scheduler()
