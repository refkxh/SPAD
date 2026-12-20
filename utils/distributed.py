from datetime import timedelta
from functools import partial
import os
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy


def fsdp_state_dict(model):
    fsdp_fullstate_save_policy = FullStateDictConfig(
        offload_to_cpu=True, rank0_only=True
    )
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, fsdp_fullstate_save_policy
    ):
        checkpoint = model.state_dict()

    return checkpoint


def fsdp_wrap(module, sharding_strategy="full", mixed_precision=False, wrap_strategy="size", min_num_params=int(5e7), transformer_module=None, cpu_offload=False):
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_forward_inputs=False
        )
    else:
        mixed_precision_policy = None

    if wrap_strategy == "transformer":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_module
        )
    elif wrap_strategy == "size":
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=min_num_params
        )
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"

    sharding_strategy = {
        "full": ShardingStrategy.FULL_SHARD,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }[sharding_strategy]

    module = FSDP(
        module,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False  # Load ckpt on rank 0 and sync to other ranks
    )
    return module


def barrier():
    if dist.is_initialized():
        dist.barrier()


def launch_distributed_job(backend: str = "nccl"):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])

    if ":" in host:  # IPv6
        init_method = f"tcp://[{host}]:{port}"
    else:  # IPv4
        init_method = f"tcp://{host}:{port}"
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend,
                            init_method=init_method, timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)


class EMA_FSDP:
    """
    EMA shadow for FSDP-wrapped modules — works on FULL_SHARD, HYBRID_SHARD
    and NO_SHARD.

    Why a "full-param" shadow (instead of sharded shadow)?
    -------------------------------------------------------
    The previous, sharded-shadow design (one EMA shard per rank, mirroring
    FSDP's own sharding) silently failed to be persisted to disk: the
    ``full_state_dict`` path tried to ``p.data.copy_(shadow_shard)`` on
    FSDP views whose modifications were not reflected in the FSDP master
    storage, so ``state_dict()`` always returned the *live* (or worse,
    init-time) params instead of the EMA snapshot. Switching to
    ``LOCAL_STATE_DICT`` to bypass this also fails on ``HYBRID_SHARD``
    because ``init_from_local_shards`` requires global rank 0 to be in the
    process group, which is not true for the second hybrid replica group
    (e.g. ``[8..15]``).

    The cleanest and most portable fix is therefore to keep the shadow as
    a **full-parameter** copy (no sharding at all). Memory-wise this costs
    one extra fp32 CPU copy of the trainable backbone, which on a 1.3B
    model is ≈ 5 GiB — well within budget on standard training nodes.

    Mixed-precision correctness (CRITICAL)
    --------------------------------------
    ``fsdp_wrap`` is typically called with ``mixed_precision=True``
    (``MixedPrecision(param_dtype=bfloat16, reduce_dtype=float32)``).
    Under that policy FSDP keeps an fp32 *master* shard internally but
    the parameters exposed via ``summon_full_params`` (and via plain
    ``.named_parameters()``) are the **bfloat16 compute view**, not the
    fp32 master.

    Reading the bf16 compute view into the EMA shadow is silently broken
    when the backbone learning rate is small: with bf16 ULP ≈ |w|·7.8e-3,
    a per-step weight update on the order of lr·|grad| (e.g. 2e-6) is
    far below ULP, so the bf16 view's bit-pattern stays constant for
    thousands of steps even though the fp32 master is being updated.
    The shadow then converges to that fixed bf16-truncated value v, and
    ``0.99·v + 0.01·v == v`` in fp32 (binary-equal), making consecutive
    EMA snapshots numerically identical for the backbone — exactly the
    "EMA frozen" pathology observed in
    ``ema_check_report.json`` for the ``confconv_lr1e-4`` run.

    The fix is to read FSDP-managed parameters via the
    ``StateDictType.FULL_STATE_DICT`` path, which (since PyTorch 2.0)
    rebuilds the unsharded tensor from the **fp32 master shards** rather
    than from the bf16 compute view, regardless of the ``MixedPrecision``
    policy in effect.

    ConfHead handling
    -----------------
    ``conf_head`` is monkey-patched onto ``generator.module.conf_head``
    *after* FSDP wrap (see ``trainer/distillation.py``). Its parameters
    are therefore plain fp32 tensors (replicated on every rank, kept in
    fp32 by the trainer), and FSDP's full state dict will not contain
    them. We snapshot ConfHead via a separate, direct walk of
    ``module.conf_head.named_parameters()`` (also fp32) and merge both
    snapshots into a single shadow dict keyed by the same names that
    ``generator.module.named_parameters()`` would produce, so on-disk
    keys remain backward-compatible with existing inference loaders.

    Storage / device
    ----------------
    Shadow tensors are kept on CPU in fp32 to avoid GPU-memory pressure
    and to give a true high-precision reference irrespective of any
    mixed-precision cast on the live params.
    """

    def __init__(
        self,
        fsdp_module: torch.nn.Module,
        decay: float = 0.999,
        ema_conf_head: bool = True,
    ):
        # ``ema_conf_head=False`` excludes the (monkey-patched, FSDP-external)
        # ConfHead from the EMA shadow entirely: it is neither initialised,
        # updated, nor written back by ``copy_to``. In that mode the live
        # ConfHead is always used at eval / inference time, and
        # ``full_state_dict`` falls back to snapshotting the *live* ConfHead
        # params so the on-disk ``generator_ema`` ckpt still carries a
        # complete ``conf_head.*`` key set (otherwise ``inference.py
        # --use_ema`` would silently fall back to the init-trick defaults).
        # This is the recommended setting when ConfHead is trained from
        # scratch with a large lr multiplier: a slow backbone-shared EMA
        # decay badly lags such a fast-moving head and makes the EMA branch
        # pick a different (usually fewer-step) denoising schedule.
        self.decay = decay
        self.ema_conf_head = ema_conf_head
        self.shadow = {}
        self._init_shadow(fsdp_module)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_fsdp_prefix(k: str) -> str:
        """Strip FSDP/DDP wrapping infixes so keys match the on-disk
        legacy convention (also used by ``check_ema_consistency.py`` and
        the inference loaders)."""
        if "._fsdp_wrapped_module." in k:
            k = k.replace("._fsdp_wrapped_module.", ".")
        if k.startswith("_fsdp_wrapped_module."):
            k = k[len("_fsdp_wrapped_module."):]
        return k

    @staticmethod
    @torch.no_grad()
    def _gather_fp32_master_full_sd(fsdp_module):
        """Return the fp32-master full state-dict of an FSDP module on
        every rank.

        Uses ``StateDictType.FULL_STATE_DICT`` with ``rank0_only=False``
        so that every rank gets an identical fp32 dict. This bypasses
        the ``MixedPrecision`` bf16 compute view that
        ``summon_full_params`` would otherwise expose.
        """
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(fsdp_module, StateDictType.FULL_STATE_DICT, cfg):
            sd = fsdp_module.state_dict()
        # Detach and force fp32; state_dict() under FULL_STATE_DICT in
        # mixed_precision returns fp32 already, but cast defensively in
        # case a future PyTorch revision changes the default.
        out = {}
        for k, v in sd.items():
            if not torch.is_tensor(v):
                continue
            out[k] = v.detach().to(dtype=torch.float32, device="cpu", copy=True)
        return out

    @staticmethod
    @torch.no_grad()
    def _conf_head_named_params(fsdp_module):
        """Yield ``(name_relative_to_module, param)`` for the ConfHead
        sub-module monkey-patched onto ``generator.module.conf_head``.

        Names are returned as ``"conf_head.<param>"`` so that, combined
        with the FSDP full-sd keys (which already use the same naming
        rooted at ``module``), the merged shadow dict's key set equals
        what ``module.named_parameters()`` would yield.
        """
        inner = getattr(fsdp_module, "module", fsdp_module)
        head = getattr(inner, "conf_head", None)
        if head is None:
            return
        for n, p in head.named_parameters():
            yield f"conf_head.{n}", p

    # ------------------------------------------------------------------
    # core API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _init_shadow(self, fsdp_module):
        # Backbone: fp32 master full sd on every rank.
        bb = self._gather_fp32_master_full_sd(fsdp_module)
        for k, v in bb.items():
            self.shadow[self._strip_fsdp_prefix(k)] = v  # already fp32 cpu clone

        # ConfHead (lives outside FSDP): direct walk, fp32.
        # Skipped entirely when ``ema_conf_head=False``.
        if self.ema_conf_head:
            for n, p in self._conf_head_named_params(fsdp_module):
                self.shadow[n] = p.detach().to(
                    dtype=torch.float32, device="cpu", copy=True
                )

    @torch.no_grad()
    def update(self, fsdp_module):
        d = self.decay
        one_minus_d = 1.0 - d

        # 1) backbone: read fp32 master, then mix into shadow.
        bb = self._gather_fp32_master_full_sd(fsdp_module)
        for k, v in bb.items():
            nk = self._strip_fsdp_prefix(k)
            if nk not in self.shadow:
                # Lazy-init for params that appeared after construction.
                self.shadow[nk] = v
                continue
            self.shadow[nk].mul_(d).add_(v, alpha=one_minus_d)

        # 2) conf_head: plain fp32 replica, no FSDP.
        # Skipped entirely when ``ema_conf_head=False`` (live head is used).
        if self.ema_conf_head:
            for n, p in self._conf_head_named_params(fsdp_module):
                v = p.detach().to(dtype=torch.float32, device="cpu", copy=True)
                if n not in self.shadow:
                    self.shadow[n] = v
                    continue
                self.shadow[n].mul_(d).add_(v, alpha=one_minus_d)

    # Optional helpers ---------------------------------------------------
    def state_dict(self):
        return self.shadow            # picklable

    def load_state_dict(self, sd):
        # Strip any FSDP wrapping infix so dicts written by an older
        # version of this class (whose keys still contained
        # ``_fsdp_wrapped_module.``) load correctly into the new
        # canonical naming. The fp32 dtype/cpu device is preserved.
        self.shadow = {
            self._strip_fsdp_prefix(k): v.clone() for k, v in sd.items()
        }

    @torch.no_grad()
    def copy_to(self, fsdp_module):
        """Load the EMA shadow into the live FSDP-wrapped module.

        Backbone is written via the FSDP full-state-dict load path so
        that the fp32 master is updated (rather than only the bf16
        compute view, which would be lost on the next forward gather).
        ConfHead is copied directly param-by-param.
        """
        # 1) backbone: build a full sd matching the FSDP-managed key
        # naming (i.e. with the ``_fsdp_wrapped_module.`` infix where
        # PyTorch expects it). We start from whatever
        # ``state_dict()`` produces and overwrite values from our shadow.
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(fsdp_module, StateDictType.FULL_STATE_DICT, cfg):
            target_sd = fsdp_module.state_dict()
            for k in list(target_sd.keys()):
                v = target_sd[k]
                if not torch.is_tensor(v):
                    continue
                nk = self._strip_fsdp_prefix(k)
                if nk in self.shadow:
                    target_sd[k] = self.shadow[nk].to(dtype=v.dtype)
            fsdp_module.load_state_dict(target_sd, strict=False)

        # 2) conf_head: direct overwrite (plain fp32 replicas).
        inner = getattr(fsdp_module, "module", fsdp_module)
        head = getattr(inner, "conf_head", None)
        if head is not None:
            head_sd = head.state_dict()
            for n in list(head_sd.keys()):
                key = f"conf_head.{n}"
                if key in self.shadow:
                    head_sd[n] = self.shadow[key].to(
                        dtype=head_sd[n].dtype
                    )
            head.load_state_dict(head_sd, strict=False)

    @torch.no_grad()
    def full_state_dict(self, fsdp_module):
        """Return a rank-0 unsharded state dict mirroring the EMA shadow.

        The returned dict's keys follow the legacy on-disk naming scheme
        (the ``_fsdp_wrapped_module.`` infix is stripped) so that the
        existing inference scripts (``demo.py``,
        ``get_causal_ode_data_kv_optimized.py``,
        ``long_video/app.py``, etc.) continue to load it via
        ``transformer.load_state_dict(state_dict["generator_ema"])``.

        On non-rank-0 ranks the returned dict is empty, matching the
        behaviour of ``fsdp_state_dict`` (``offload_to_cpu=True,
        rank0_only=True``).
        """
        # Only rank 0 writes the ckpt; other ranks can return empty dicts.
        is_rank0 = (not dist.is_initialized()) or (dist.get_rank() == 0)
        if not is_rank0:
            return {}

        out = {}
        for n, t in self.shadow.items():
            out[self._strip_fsdp_prefix(n)] = t.clone()

        # When ConfHead is excluded from the EMA shadow, snapshot the *live*
        # ConfHead params here so the on-disk ``generator_ema`` ckpt still
        # carries a complete ``conf_head.*`` key set. Without this the EMA
        # ckpt would miss those keys and ``inference.py --use_ema`` would
        # silently fall back to the init-trick defaults.
        if not self.ema_conf_head:
            for n, p in self._conf_head_named_params(fsdp_module):
                out[self._strip_fsdp_prefix(n)] = p.detach().to(
                    dtype=torch.float32, device="cpu", copy=True
                )
        return out
