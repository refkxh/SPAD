"""
LMDB 清洗脚本：
- 扫描源 LMDB，把所有 `latents` 字节长度等于声明 per-row 长度的"合法行"
  连同对应的 prompts 复制到一个新的目标 LMDB；
- 不合法（帧数不对 / bytes 不对齐 / row 缺失）的条目直接丢弃；
- 目标 LMDB 的 row index 从 0 重新连续编号，并重写 `latents_shape` / `prompts_shape`，
  与训练侧 utils/dataset.py 的读取逻辑兼容；
- 不会修改源 LMDB。

用法:
    python utils/clean_lmdb.py \
        --src /path/to/lmdb_832x480_16fps_81f \
        --dst /path/to/lmdb_832x480_16fps_81f_clean \
        [--map-size-tb 5] \
        [--commit-every 1000] \
        [--dry-run]

dry-run 模式只统计要保留 / 丢弃多少行，不真正写新库。
"""
import argparse
import os
import sys
from collections import Counter

import lmdb
import numpy as np
from tqdm import tqdm


def parse_shape(env, array_name):
    with env.begin() as txn:
        raw = txn.get(f"{array_name}_shape".encode())
        if raw is None:
            return None
        return tuple(map(int, raw.decode().split()))


def clean_one_lmdb(src_path: str,
                   dst_path: str,
                   map_size_bytes: int,
                   commit_every: int = 1000,
                   dry_run: bool = False):
    print(f"\n========== cleaning ==========")
    print(f"src: {src_path}")
    print(f"dst: {dst_path}")

    if not dry_run:
        if os.path.exists(dst_path):
            print(f"[ERR] dst already exists, refuse to overwrite: {dst_path}")
            sys.exit(1)
        os.makedirs(dst_path, exist_ok=False)

    src_env = lmdb.open(src_path, readonly=True, lock=False,
                        readahead=False, meminit=False)

    latents_shape = parse_shape(src_env, "latents")
    prompts_shape = parse_shape(src_env, "prompts")
    if latents_shape is None:
        print("[ERR] no latents_shape in src lmdb")
        sys.exit(1)
    print(f"src latents_shape : {latents_shape}")
    print(f"src prompts_shape : {prompts_shape}")

    n_rows = latents_shape[0]
    per_row_elems = int(np.prod(latents_shape[1:]))
    per_row_bytes = per_row_elems * 2  # fp16
    per_frame_bytes = int(np.prod(latents_shape[2:])) * 2
    print(f"expected per-row bytes : {per_row_bytes}  (fp16, frames={latents_shape[1]})")

    # ===== Pass 1: 扫描，记录合法的 src_index 列表 =====
    print("\n[pass 1] scanning source ...")
    good_indices = []
    bad_indices = []
    missing_indices = []
    frame_hist = Counter()

    with src_env.begin() as txn:
        for i in tqdm(range(n_rows), desc="scan", unit="row"):
            row_bytes = txn.get(f"latents_{i}_data".encode())
            if row_bytes is None:
                missing_indices.append(i)
                continue
            actual = len(row_bytes)
            if actual == per_row_bytes:
                good_indices.append(i)
                frame_hist[latents_shape[1]] += 1
            else:
                bad_indices.append(i)
                if actual % per_frame_bytes == 0:
                    frame_hist[actual // per_frame_bytes] += 1
                else:
                    frame_hist[-1] += 1

    print("\n----- scan summary -----")
    print(f"total rows declared : {n_rows}")
    print(f"good (kept)         : {len(good_indices)}")
    print(f"bad  (dropped)      : {len(bad_indices)}")
    print(f"missing             : {len(missing_indices)}")
    print("frame-count histogram (real_frames -> num_rows):")
    for k in sorted(frame_hist.keys()):
        tag = "OK" if k == latents_shape[1] else (
            "BAD" if k > 0 else "NOT-FRAME-ALIGNED")
        print(f"  frames={k:>3d}  count={frame_hist[k]:>8d}  [{tag}]")

    if dry_run:
        print("\n[dry-run] exit before writing.")
        return

    if len(good_indices) == 0:
        print("[ERR] no good rows, abort.")
        sys.exit(1)

    # ===== Pass 2: 写入目标 lmdb =====
    print("\n[pass 2] writing destination ...")
    dst_env = lmdb.open(dst_path, map_size=map_size_bytes)

    written = 0
    write_txn = dst_env.begin(write=True)
    try:
        with src_env.begin() as rtxn:
            for new_idx, src_idx in enumerate(
                    tqdm(good_indices, desc="copy", unit="row")):
                latent_bytes = rtxn.get(f"latents_{src_idx}_data".encode())
                prompt_bytes = rtxn.get(f"prompts_{src_idx}_data".encode())
                # latents 必有（pass1 已校验）
                write_txn.put(f"latents_{new_idx}_data".encode(), latent_bytes)
                if prompt_bytes is not None:
                    write_txn.put(f"prompts_{new_idx}_data".encode(),
                                  prompt_bytes)
                written += 1
                if written % commit_every == 0:
                    write_txn.commit()
                    write_txn = dst_env.begin(write=True)

        # 写元数据
        new_latents_shape = list(latents_shape)
        new_latents_shape[0] = written
        write_txn.put(b"latents_shape",
                      " ".join(map(str, new_latents_shape)).encode())

        if prompts_shape is not None:
            new_prompts_shape = list(prompts_shape)
            new_prompts_shape[0] = written
            write_txn.put(b"prompts_shape",
                          " ".join(map(str, new_prompts_shape)).encode())

        write_txn.commit()
    except Exception:
        write_txn.abort()
        raise

    print(f"\n[done] wrote {written} rows to {dst_path}")
    print(f"new latents_shape: {new_latents_shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source lmdb dir")
    ap.add_argument("--dst", required=True, help="destination lmdb dir (must NOT exist)")
    ap.add_argument("--map-size-tb", type=float, default=5.0,
                    help="dst lmdb map_size in TB (default 5)")
    ap.add_argument("--commit-every", type=int, default=1000,
                    help="commit write txn every N rows (default 1000)")
    ap.add_argument("--dry-run", action="store_true",
                    help="only scan and print stats, do not write dst")
    args = ap.parse_args()

    map_size_bytes = int(args.map_size_tb * (1024 ** 4))
    clean_one_lmdb(args.src, args.dst,
                   map_size_bytes=map_size_bytes,
                   commit_every=args.commit_every,
                   dry_run=args.dry_run)


if __name__ == "__main__":
    main()
