import argparse
import csv
import torch
import os
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from torchvision.io import write_video
from einops import rearrange
import torch.distributed as dist
from torch.utils.data import DataLoader, SequentialSampler, Sampler
from torch.utils.data.distributed import DistributedSampler
import json
import time
import inspect


class EvenDistributedSampler(Sampler):
    """均匀切分 dataset 给每个 rank，不丢弃任何样本。

    与 ``DistributedSampler(drop_last=False)`` 不同的是，本实现不会通过
    重复样本来对齐每张卡的样本数；它只是将索引按照顺序近似均匀地分配
    给每个 rank（前 ``len(dataset) % world_size`` 个 rank 各多处理 1 条）。
    适合推理场景，不需要每个 rank 处理相同数量的样本。
    """

    def __init__(self, dataset, num_replicas: int, rank: int):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

        n = len(dataset)
        base = n // num_replicas
        rem = n % num_replicas
        # 前 rem 个 rank 各多分配一个样本
        if rank < rem:
            self.start = rank * (base + 1)
            self.num_samples = base + 1
        else:
            self.start = rem * (base + 1) + (rank - rem) * base
            self.num_samples = base
        self.end = self.start + self.num_samples

    def __iter__(self):
        return iter(range(self.start, self.end))

    def __len__(self):
        return self.num_samples

from pipeline import (
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
)
from utils.dataset import TextDataset, TextImagePairDataset
from utils.misc import set_seed

from demo_utils.memory import get_cuda_free_memory_gb, DynamicSwapInstaller

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, help="Path to the config file")
parser.add_argument("--checkpoint_path", type=str, help="Path to the checkpoint folder")
parser.add_argument("--data_path", type=str, help="Path to the dataset")
parser.add_argument("--output_folder", type=str, help="Output folder")
parser.add_argument("--prompt_filename_length", type=int, default=100,
                    help="Number of prompt characters used as the output video filename prefix")
parser.add_argument("--num_output_frames", type=int, default=21, help="Number of overlap frames between sliding windows")
parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA parameters")
parser.add_argument("--seed", type=int, default=0, help="Random seed")
parser.add_argument(
    "--match_eval_noise",
    action="store_true",
    help=(
        "诊断用：完全复刻训练时 eval 的噪声构造方式，便于把 inference 与 wandb "
        "eval 视频做像素级对照。开启后，对数据集中第 idx 条 prompt，使用 "
        "`torch.Generator(device).manual_seed(seed + idx)` 显式生成噪声（与 "
        "trainer/opsd.py::evaluate 的 `eval_seed + rank` 一致，eval_seed 即 "
        "--seed，应设为 42）。"
    ),
)
parser.add_argument("--i2v", action="store_true", help="Whether to perform I2V (or T2V by default)")
parser.add_argument("--schedule_mode", type=str, default="conf",
                    choices=["conf", "fixed", "random_pool", "positional"],
                    help="Rebuttal E13/E17: denoising schedule for blocks 1+ (conf = ConfHead, default)")
parser.add_argument("--fixed_tau", type=str, default="1000,750,500,250",
                    help="τ-grid points for --schedule_mode fixed")
parser.add_argument("--schedule_pool", type=str, default=None,
                    help="Folder with nfe_stats_rank*.jsonl of a conf-guided run (random_pool / positional)")
parser.add_argument("--report_timing", action="store_true",
                    help="Only tested on A800, for the Causal Forcing++ latency. Not make claims for other hardware like H100. For the result on H100, refer to the reported results in the Self Forcing paper.")
parser.add_argument("--analyze_attention", action="store_true", help="分析每层 causal attention 的跨帧激活程度")
parser.add_argument("--analyze_output_variation", action="store_true", help="分析每层输出随 timestep 变化的程度")
parser.add_argument(
    "--export_denoising_difficulty",
    action="store_true",
    help=(
        "导出 Figure 2 的逐 prompt/block/timestep endpoint trajectory 原始 CSV；"
        "采集时强制遍历完整 denoising grid，不执行 confidence skipping。"
    ),
)
args = parser.parse_args()

# Initialize distributed inference
if "LOCAL_RANK" in os.environ:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()
    
else:
    device = torch.device("cuda")
    local_rank = 0
    world_size = 1

set_seed(args.seed)

print(f'[Rank {local_rank}] Free VRAM {get_cuda_free_memory_gb(device)} GB')
low_memory = get_cuda_free_memory_gb(device) < 40

torch.set_grad_enabled(False)

config = OmegaConf.load(args.config_path)
default_config = OmegaConf.load("configs/default_config.yaml")
config = OmegaConf.merge(default_config, config)

# Initialize pipeline
if hasattr(config, 'denoising_step_list'):
    # Few-step inference
    pipeline = CausalInferencePipeline(config, device=device)
else:
    # Multi-step diffusion inference
    pipeline = CausalDiffusionInferencePipeline(config, device=device)

if args.checkpoint_path:
    state_dict = torch.load(args.checkpoint_path, map_location="cpu")
    key = 'generator_ema' if args.use_ema else 'generator'
    gen_sd = state_dict[key]

    # Strip FSDP-emitted prefix `model._fsdp_wrapped_module.` from backbone
    # keys (the EMA ckpt is produced by `fsdp_state_dict()` which keeps
    # this prefix; the offline pipeline's wrapper does not have it).
    fixed = {}
    for k, v in gen_sd.items():
        if k.startswith("model._fsdp_wrapped_module."):
            k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
        fixed[k] = v

    missing_keys, unexpected_keys = pipeline.generator.load_state_dict(
        fixed, strict=False
    )
    # Explicit diagnostics: when `adaptive_denoising.enabled=True` the ckpt
    # MUST carry conf_head.*; if those keys end up under `unexpected_keys`
    # it means the offline wrapper was instantiated WITHOUT a ConfHead
    # submodule and the conf-head EMA weights were silently dropped — in
    # that case the offline trajectory diverges from the training-time
    # eval trajectory. We surface this loudly instead of letting it pass.
    if local_rank == 0:
        adaptive_cfg = getattr(config, "adaptive_denoising", None)
        adaptive_enabled = bool(getattr(adaptive_cfg, "enabled", False)) \
            if adaptive_cfg is not None else False
        ch_unexpected = [k for k in unexpected_keys if "conf_head" in k]
        non_ch_unexpected = [k for k in unexpected_keys if "conf_head" not in k]
        ch_missing = [k for k in missing_keys if "conf_head" in k]
        non_ch_missing = [k for k in missing_keys if "conf_head" not in k]
        print(f"[ckpt] loaded {len(fixed) - len(unexpected_keys)} keys; "
              f"missing={len(missing_keys)} unexpected={len(unexpected_keys)}")
        if ch_unexpected:
            print(f"[ckpt][ERROR] {len(ch_unexpected)} conf_head keys in ckpt were "
                  f"DROPPED because the offline generator has no conf_head submodule. "
                  f"Set adaptive_denoising.enabled=true in the inference yaml so the "
                  f"pipeline instantiates conf_head. Sample: {ch_unexpected[:4]}")
        if ch_missing:
            print(f"[ckpt][WARN] {len(ch_missing)} conf_head keys are missing in ckpt → "
                  f"using init-trick defaults. Sample: {ch_missing[:4]}")
        if non_ch_unexpected:
            print(f"[ckpt][WARN] unexpected non-conf_head keys ({len(non_ch_unexpected)}): "
                  f"{non_ch_unexpected[:4]}")
        if non_ch_missing:
            print(f"[ckpt][WARN] missing non-conf_head keys ({len(non_ch_missing)}): "
                  f"{non_ch_missing[:4]}")
        if adaptive_enabled and ch_unexpected:
            raise RuntimeError(
                "Inference yaml has adaptive_denoising.enabled=true but the offline "
                "generator failed to register conf_head submodule; the EMA ckpt's "
                "conf_head.* weights were silently dropped. This causes a divergence "
                "from training-time eval. Check pipeline/causal_inference.py "
                "wrapper instantiation."
            )

pipeline = pipeline.to(torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
else:
    pipeline.text_encoder.to(device=device)
pipeline.generator.to(device=device)
pipeline.vae.to(device=device)

# Rebuttal E13/E17: content-independent schedules for blocks 1+ (block 0
# keeps its static schedule). Default "conf" leaves the pipeline untouched.
if args.schedule_mode != "conf":
    import glob as _glob
    import random as _random
    from collections import Counter as _Counter
    _w2tau = {w: t for t, w in pipeline._tau_to_warped.items()}
    if args.schedule_mode == "fixed":
        _fixed = [int(v) for v in args.fixed_tau.split(",")]
        pipeline.schedule_override = lambda b: _fixed
    else:
        _pool_files = sorted(_glob.glob(os.path.join(args.schedule_pool, "nfe_stats_rank*.jsonl")))
        assert _pool_files, f"no nfe_stats in {args.schedule_pool}"
        _trajs = [json.loads(l)["t_trajectory_per_block"] for f in _pool_files for l in open(f)]
        _trajs = [[[_w2tau[int(t)] for t in blk] for blk in tr] for tr in _trajs]
        if args.schedule_mode == "random_pool":
            _all = [blk for tr in _trajs for blk in tr[1:]]
            _rng = _random.Random(args.seed * 1000 + local_rank)
            pipeline.schedule_override = lambda b: _rng.choice(_all)
        else:  # positional: most common trajectory at each block position
            _pos = {}
            for tr in _trajs:
                for b, blk in enumerate(tr):
                    _pos.setdefault(b, _Counter())[tuple(blk)] += 1
            _mode = {b: list(c.most_common(1)[0][0]) for b, c in _pos.items()}
            pipeline.schedule_override = lambda b: _mode[b]
            if local_rank == 0:
                print("[schedule] positional:", {b: _mode[b] for b in sorted(_mode)})
    if local_rank == 0:
        print(f"[schedule] mode={args.schedule_mode} fixed_tau={args.fixed_tau} pool={args.schedule_pool}")


# Create dataset
if args.i2v:
    assert not dist.is_initialized(), "I2V does not support distributed inference yet"
    transform = transforms.Compose([
        transforms.Resize((480, 832)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    dataset = TextImagePairDataset(args.data_path, transform=transform)
else:
    dataset = TextDataset(prompt_path=args.data_path)
num_prompts = len(dataset)
if local_rank == 0:
    print(f"Number of prompts: {num_prompts}")

if args.report_timing and num_prompts < 2:
    print(f"[WARN] --report_timing requires at least 2 prompts "
          f"(got {num_prompts}); timing disabled.")
    args.report_timing = False

if dist.is_initialized():
    sampler = EvenDistributedSampler(dataset, num_replicas=world_size, rank=local_rank)
    print(f"[Rank {local_rank}/{world_size}] processing {len(sampler)} prompts "
          f"(indices [{sampler.start}, {sampler.end}))")
else:
    sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

# Create output directory (only on main process to avoid race conditions)
if local_rank == 0:
    os.makedirs(args.output_folder, exist_ok=True)

if dist.is_initialized():
    dist.barrier()

# Start each requested raw-data export from a clean CSV. Multi-rank runs use
# independent files to avoid concurrent writes; the files can be concatenated
# directly because they share the same header and contain no run metadata.
denoising_difficulty_fields = [
    "prompt_id",
    "block_id",
    "timestep",
    "endpoint_mse",
    "oracle_confidence",
    "predicted_confidence",
    "motion_stat",
]
denoising_difficulty_path = None
if args.export_denoising_difficulty:
    raw_filename = (
        "denoising_difficulty_raw.csv"
        if world_size == 1
        else f"denoising_difficulty_raw_rank{local_rank}.csv"
    )
    denoising_difficulty_path = os.path.join(args.output_folder, raw_filename)
    with open(denoising_difficulty_path, "w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=denoising_difficulty_fields).writeheader()


def encode(self, videos: torch.Tensor) -> torch.Tensor:
    device, dtype = videos[0].device, videos[0].dtype
    scale = [self.mean.to(device=device, dtype=dtype),
             1.0 / self.std.to(device=device, dtype=dtype)]
    output = [
        self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
        for u in videos
    ]

    output = torch.stack(output, dim=0)
    return output


def make_output_path(output_folder: str, prompt: str, prompt_filename_length: int) -> str:
    return os.path.join(output_folder, f'{str(prompt)[:prompt_filename_length]}.mp4')


sample_timing_entries = []

pbar = tqdm(
    dataloader,
    total=len(dataloader),
    desc=f"Rank {local_rank}/{world_size}",
    position=local_rank,
    leave=True,
    dynamic_ncols=True,
)
for i, batch_data in enumerate(pbar):
    idx = batch_data['idx'].item()

    if isinstance(batch_data, dict):
        batch = batch_data
    elif isinstance(batch_data, list):
        batch = batch_data[0]  # First (and only) item in the batch

    all_video = []
    num_generated_frames = 0  # Number of generated (latent) frames
    
    
    if args.i2v:
        assert config.num_frame_per_block == 1, "Current I2V only supports the frame-wise model."
        # For image-to-video, batch contains image and caption
        prompt = batch['prompts'][0]  # Get caption from batch
        output_path = make_output_path(args.output_folder, prompt, args.prompt_filename_length)
        if os.path.exists(output_path) and not args.export_denoising_difficulty:
            print('Video has been generated. Pass!')
            continue
        # Process the image
        image = batch['image'].squeeze(0).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)

        # Encode the input image as the first latent
        initial_latent = pipeline.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
        prompts = [prompt] 
        sampled_noise = torch.randn(
            [1, args.num_output_frames - 1, 16, 60, 104], device=device, dtype=torch.bfloat16
        )
    else:
        # For text-to-video, batch is just the text prompt
        prompt = batch['prompts'][0]
        output_path = make_output_path(args.output_folder, prompt, args.prompt_filename_length)
        if os.path.exists(output_path) and not args.export_denoising_difficulty:
            print('Video has been generated. Pass!')
            continue
        extended_prompt = batch['extended_prompts'][0] if 'extended_prompts' in batch else None
        if extended_prompt is not None:
            prompts = [extended_prompt] 
        else:
            prompts = [prompt] 

        initial_latent = None
        if args.match_eval_noise:
            # Replicate trainer/opsd.py::evaluate noise: an explicit per-device
            # Generator seeded by (seed + dataset_idx), so this matches eval
            # rank=idx's video pixel-for-pixel (same prompt order as
            # eval_prompts/demos.txt).
            _gen = torch.Generator(device=device).manual_seed(args.seed + idx)
            sampled_noise = torch.randn(
                [1, args.num_output_frames, 16, 60, 104],
                device=device, dtype=torch.bfloat16, generator=_gen,
            )
        else:
            sampled_noise = torch.randn(
                [1, args.num_output_frames, 16, 60, 104], device=device, dtype=torch.bfloat16
            )

    # === 分析：推理前设置分析器 ===
    if args.analyze_attention or args.analyze_output_variation:
        from utils.analysis import CausalAttentionAnalyzer
        analysis_output_dir = os.path.join(args.output_folder, 'analysis')
        analyzer = CausalAttentionAnalyzer(
            num_layers=30,
            num_frames=args.num_output_frames,
            frame_seq_length=1560,
            num_heads=12,
            head_dim=128,
            output_dir=analysis_output_dir,
            analyze_attention=args.analyze_attention,
            analyze_output_variation=args.analyze_output_variation,
        )
        pipeline.set_analyzer(analyzer)
        analyzer.reset()
        analyzer.activate()

    sample_report_timing = args.report_timing and i >= 1
    # Always request `report_timing` (when the pipeline supports it) so it
    # records `last_generation_time` (diffusion generation time, EXCLUDING
    # VAE decode). We additionally time the full call ourselves (INCLUDING
    # VAE decode). `CausalDiffusionInferencePipeline.inference` has no
    # `report_timing` arg, so we probe the signature to stay compatible.
    inference_kwargs = dict(
        noise=sampled_noise,
        text_prompts=prompts,
        return_latents=True,
        initial_latent=initial_latent,
    )
    inference_parameters = inspect.signature(pipeline.inference).parameters
    if "report_timing" in inference_parameters:
        inference_kwargs["report_timing"] = True
        pipeline.last_generation_time = None  # reset before each call
    if args.export_denoising_difficulty:
        if "collect_denoising_difficulty" not in inference_parameters:
            raise ValueError(
                "--export_denoising_difficulty only supports the few-step "
                "CausalInferencePipeline (config must define denoising_step_list)."
            )
        inference_kwargs["collect_denoising_difficulty"] = True
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_start_time = time.perf_counter()
    video, latents = pipeline.inference(**inference_kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_start_time
    # Generation time excluding VAE decode (measured inside the pipeline).
    generation_seconds_excl_vae = getattr(pipeline, "last_generation_time", None)
    # VAE decode time = end-to-end minus generation (guard against None).
    vae_seconds = (
        inference_seconds - generation_seconds_excl_vae
        if generation_seconds_excl_vae is not None else None
    )
    if sample_report_timing:
        latency = pipeline.first_chunk_time
        elapsed = pipeline.last_generation_time
        num_pixel_frames = video.shape[1]
        fps = num_pixel_frames / elapsed if elapsed > 0 else float('inf')
        print(f"[Sample {i}] {num_pixel_frames} frames, "
              f"latency ↓ {latency:.2f}s, FPS ↑ {fps:.2f}")
        # Only tested on A800, for the Causal Forcing++ paper latency & throughput.
        # Not make claims for other hardware like H100.
        # For the result on H100, refer to the reported results in the Self Forcing paper.
        # We do not guarantee that our FPS/latency measurement protocol is identical to that used in the Self Forcing paper.

    if args.export_denoising_difficulty:
        difficulty_records = getattr(
            pipeline, "last_denoising_difficulty_records", None
        )
        if difficulty_records is None:
            raise RuntimeError(
                "Denoising-difficulty collection was requested but the pipeline "
                "did not return any records."
            )
        with open(
            denoising_difficulty_path, "a", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=denoising_difficulty_fields)
            for record in difficulty_records:
                writer.writerow({
                    "prompt_id": int(idx),
                    "block_id": record["block_id"],
                    "timestep": record["timestep"],
                    "endpoint_mse": record["endpoint_mse"],
                    "oracle_confidence": record["oracle_confidence"],
                    "predicted_confidence": record["predicted_confidence"],
                    "motion_stat": record["motion_stat"],
                })
        print(
            f"[DenoisingDifficulty][Rank {local_rank}] idx={idx} "
            f"saved {len(difficulty_records)} rows to {denoising_difficulty_path}"
        )

    # === NFE statistics: print + persist to a jsonl per rank ===
    # Pulled from the just-finished pipeline call. We only count generator
    # forwards that produced a denoised_pred (KV-cache refresh forwards
    # excluded). When `use_conf_exit=True` and ConfHead drives the inner
    # loop, NFE per block is variable; otherwise it equals
    # len(denoising_step_list).
    nfe_total = getattr(pipeline, "last_nfe_total", None)
    nfe_per_block = getattr(pipeline, "last_nfe_per_block", None)
    t_trajectory = getattr(pipeline, "last_t_trajectory_per_block", None)
    if nfe_total is not None:
        num_blocks_for_log = len(nfe_per_block) if nfe_per_block is not None else 0
        avg_nfe_per_block = (nfe_total / num_blocks_for_log) if num_blocks_for_log > 0 else 0.0
        print(
            f"[NFE][Rank {local_rank}] idx={idx} blocks={num_blocks_for_log} "
            f"NFE_total={nfe_total} NFE_avg/block={avg_nfe_per_block:.2f} "
            f"per_block={nfe_per_block}"
        )

        # Append to a per-rank jsonl so multi-rank runs don't clobber each
        # other. Caller can later concatenate / aggregate.
        try:
            nfe_log_path = os.path.join(
                args.output_folder, f"nfe_stats_rank{local_rank}.jsonl"
            )
            entry = {
                "idx": int(idx),
                "rank": int(local_rank),
                "prompt": prompt,
                "num_blocks": int(num_blocks_for_log),
                "nfe_total": int(nfe_total),
                "nfe_avg_per_block": float(avg_nfe_per_block),
                "nfe_per_block": list(nfe_per_block) if nfe_per_block is not None else [],
                "t_trajectory_per_block": list(t_trajectory) if t_trajectory is not None else [],
            }
            with open(nfe_log_path, "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[NFE][Rank {local_rank}] WARN: failed to write nfe jsonl: {e}")

    num_pixel_frames_for_timing = int(video.shape[1])
    # The first sample on each rank includes warmup cost (CUDA context,
    # cudnn/flash-attn autotune, lazy allocations, torch.compile of
    # flex_attention, etc.), so it is flagged and excluded from the averages.
    is_warmup = (len(sample_timing_entries) == 0)
    timing_entry = {
        "idx": int(idx),
        "rank": int(local_rank),
        "sample_i": int(i),
        "prompt": prompt,
        "is_warmup": bool(is_warmup),
        "inference_seconds_incl_vae": float(inference_seconds),
        "generation_seconds_excl_vae": float(generation_seconds_excl_vae)
        if generation_seconds_excl_vae is not None else None,
        "vae_seconds": float(vae_seconds) if vae_seconds is not None else None,
        "num_pixel_frames": num_pixel_frames_for_timing,
        "seconds_per_frame_incl_vae": float(inference_seconds / num_pixel_frames_for_timing)
        if num_pixel_frames_for_timing > 0 else None,
        "nfe_total": int(nfe_total) if nfe_total is not None else None,
    }
    sample_timing_entries.append(timing_entry)
    try:
        timing_log_path = os.path.join(
            args.output_folder, f"inference_timing_rank{local_rank}.jsonl"
        )
        with open(timing_log_path, "a") as f:
            f.write(json.dumps(timing_entry, ensure_ascii=False) + "\n")
        counted = [e for e in sample_timing_entries if not e["is_warmup"]]
        if counted:
            rank_avg = sum(e["inference_seconds_incl_vae"] for e in counted) / len(counted)
            rank_avg_str = f"{rank_avg:.3f}s"
        else:
            rank_avg_str = "n/a(warmup)"
        gen_str = (
            f"{generation_seconds_excl_vae:.3f}s"
            if generation_seconds_excl_vae is not None else "n/a"
        )
        print(
            f"[Timing][Rank {local_rank}] idx={idx} warmup={is_warmup} "
            f"incl_vae={inference_seconds:.3f}s excl_vae={gen_str} "
            f"rank_avg(excl warmup)={rank_avg_str} "
            f"count={len(counted)}"
        )
    except Exception as e:
        print(f"[Timing][Rank {local_rank}] WARN: failed to write timing jsonl: {e}")

    # === 分析：推理后保存分析结果 ===
    if args.analyze_attention or args.analyze_output_variation:
        safe_tag = prompt[:50].replace(' ', '_').replace('/', '_')
        analyzer.save_results(tag=f"prompt_{i}_{safe_tag}")
        analyzer.deactivate()
        pipeline.set_analyzer(None)  # 清除分析器
    current_video = rearrange(video, 'b t c h w -> b t h w c').cpu()
    all_video.append(current_video)
    num_generated_frames += latents.shape[1]

    # Final output video
    clean_latent = latents[0].cpu() 
    video = 255.0 * torch.cat(all_video, dim=1)

    # Clear VAE cache
    pipeline.vae.model.clear_cache()

    write_video(output_path, video[0], fps=16)


if dist.is_initialized():
    gathered_timing_entries = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_timing_entries, sample_timing_entries)
    all_timing_entries = [
        entry
        for rank_entries in gathered_timing_entries
        for entry in (rank_entries or [])
    ]
else:
    all_timing_entries = list(sample_timing_entries)

if local_rank == 0:
    all_timing_entries = sorted(
        all_timing_entries, key=lambda x: (x["rank"], x["sample_i"])
    )

    def _mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    # Exclude each rank's first (warmup) sample from the averages.
    counted_entries = [e for e in all_timing_entries if not e.get("is_warmup", False)]
    total_samples = len(all_timing_entries)
    num_counted = len(counted_entries)
    num_warmup_excluded = total_samples - num_counted

    avg_incl_vae = _mean([e["inference_seconds_incl_vae"] for e in counted_entries])
    avg_excl_vae = _mean([e["generation_seconds_excl_vae"] for e in counted_entries])
    avg_vae = _mean([e["vae_seconds"] for e in counted_entries])

    counted_frames = sum(e["num_pixel_frames"] for e in counted_entries)
    total_incl_vae = sum(
        e["inference_seconds_incl_vae"] for e in counted_entries
    )
    total_excl_vae = sum(
        e["generation_seconds_excl_vae"] for e in counted_entries
        if e["generation_seconds_excl_vae"] is not None
    )
    avg_seconds_per_frame_incl_vae = (
        total_incl_vae / counted_frames if counted_frames > 0 else None
    )
    avg_seconds_per_frame_excl_vae = (
        total_excl_vae / counted_frames if counted_frames > 0 else None
    )

    summary = {
        "num_samples_total": total_samples,
        "num_samples_counted": num_counted,
        "num_warmup_excluded": num_warmup_excluded,
        "world_size": int(world_size),
        "avg_inference_seconds_per_sample_incl_vae": avg_incl_vae,
        "avg_generation_seconds_per_sample_excl_vae": avg_excl_vae,
        "avg_vae_seconds_per_sample": avg_vae,
        "avg_seconds_per_frame_incl_vae": avg_seconds_per_frame_incl_vae,
        "avg_seconds_per_frame_excl_vae": avg_seconds_per_frame_excl_vae,
        "samples": all_timing_entries,
    }
    summary_path = os.path.join(args.output_folder, "inference_timing_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if avg_incl_vae is not None:
        excl_str = f"{avg_excl_vae:.3f}s" if avg_excl_vae is not None else "n/a"
        vae_str = f"{avg_vae:.3f}s" if avg_vae is not None else "n/a"
        print(
            f"[Timing] Saved {summary_path}; "
            f"avg/sample incl_vae={avg_incl_vae:.3f}s excl_vae={excl_str} "
            f"vae={vae_str} counted={num_counted} "
            f"(excluded {num_warmup_excluded} warmup)"
        )
    else:
        print(
            f"[Timing] Saved {summary_path}; no counted samples "
            f"(total={total_samples}, all warmup or empty)"
        )
