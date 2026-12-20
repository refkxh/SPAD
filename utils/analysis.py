"""
Causal Attention 分析工具模块。

提供两种分析功能：
1. 每一层 causal attention 的激活程度（自身以外的帧的 attention score 的高低）
2. 每一层的输出随 timestep 变化而变化的程度

使用方式：
    在推理时通过命令行参数 --analyze_attention 和/或 --analyze_output_variation 开启。
    分析结果（纯文本 + 可视化图表）保存到 --output_folder 下的 analysis/ 子目录。
"""

import csv
import os
import math
import torch
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


class CausalAttentionAnalyzer:
    """
    分析器：记录并分析 causal attention 的跨帧激活程度和每层输出随 timestep 的变化。
    
    分析1 - Causal Attention 激活程度：
        对于每一层的 self-attention，计算每个 query token 对"自身帧以外"的 key token 的
        attention score 占比（即跨帧 attention 的强度）。值越高说明该层越依赖其他帧的信息。
    
    分析2 - 输出随 timestep 变化程度：
        在不同 timestep 下记录每层 block 的输出特征，然后计算相邻 timestep 之间输出的
        余弦距离或 L2 距离，衡量每层对 timestep 的敏感度。
    """

    def __init__(
        self,
        num_layers: int = 30,
        num_frames: int = 21,
        frame_seq_length: int = 1560,
        num_heads: int = 12,
        head_dim: int = 128,
        output_dir: str = "analysis_output",
        analyze_attention: bool = False,
        analyze_output_variation: bool = False,
    ):
        self.num_layers = num_layers
        self.num_frames = num_frames
        self.frame_seq_length = frame_seq_length
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.output_dir = output_dir
        self.analyze_attention = analyze_attention
        self.analyze_output_variation = analyze_output_variation

        # 存储 attention 分析结果：{layer_idx: [(chunk_idx, timestep, cross_frame_ratio), ...]}
        self.attention_records: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)

        # 存储每层输出：{layer_idx: {timestep_value: output_tensor}}
        self.layer_outputs: Dict[int, Dict[float, torch.Tensor]] = defaultdict(dict)

        # 当前 timestep（由外部设置）
        self.current_timestep: Optional[float] = None

        # 当前正在处理的帧块索引（推理时由 pipeline 设置）
        self.current_chunk_idx: int = 0

        # 是否处于分析模式
        self._active = False

        if self.analyze_attention or self.analyze_output_variation:
            os.makedirs(output_dir, exist_ok=True)

    @property
    def active(self):
        return self._active and (self.analyze_attention or self.analyze_output_variation)

    def activate(self):
        """激活分析模式"""
        self._active = True

    def deactivate(self):
        """关闭分析模式"""
        self._active = False

    def set_timestep(self, timestep: float):
        """设置当前 timestep"""
        self.current_timestep = timestep

    def reset(self):
        """重置所有记录"""
        self.attention_records.clear()
        self.layer_outputs.clear()
        self.current_timestep = None
        self.current_chunk_idx = 0

    # ==================== Attention 分析（推理路径，KV cache） ====================

    def compute_cross_frame_attention_ratio_kvcache(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        layer_idx: int,
        current_start: int,
        cache_end: int,
    ):
        """
        计算跨帧 attention score 的比例（推理路径，使用 KV cache 时调用）。
        
        在 KV cache 模式下：
        - q 是当前帧块的 query [B, current_tokens, N, D]（已经过 rope）
        - k_cache 是 KV cache 中的 key [B, cache_size, N, D]（已经过 rope）
        - current_start 是当前帧块在全局序列中的起始位置
        - cache_end 是 cache 中有效 key 的结束位置
        
        我们计算当前帧块的 query 对"自身帧以外"的 key 的 attention 占比。
        """
        if not self.active or not self.analyze_attention:
            return

        with torch.no_grad():
            b, sq, n, d = q.shape
            # 当前帧块在全局中的 token 范围
            current_end = current_start + sq

            # 有效的 cache key
            k_valid = k_cache[:, :cache_end]  # [B, cache_end, N, D]

            # 采样少量 query token 来估算
            sample_count = min(64, sq)
            sample_indices = torch.linspace(0, sq - 1, sample_count).long().to(q.device)
            q_sampled = q[:, sample_indices]  # [B, sample, N, D]

            # 对所有 head 分别计算 attention，然后取平均
            # q_sampled: [B, sample, N, D], k_valid: [B, cache_end, N, D]
            # attn_scores: [B, N, sample, cache_end]
            attn_scores = torch.einsum('bsnd,btnd->bnst', q_sampled, k_valid) / math.sqrt(d)
            attn_probs = torch.softmax(attn_scores, dim=-1)  # [B, N, sample, cache_end]

            # 构建同帧 mask：当前帧块的 token 在 cache 中的位置
            same_frame_mask = torch.zeros(cache_end, device=q.device)
            # 当前帧块在 cache 中的位置（cache 可能因为 local attention 被截断）
            # 简单处理：cache 中最后 sq 个 token 是当前帧块的
            cache_current_start = cache_end - sq
            if cache_current_start >= 0:
                same_frame_mask[cache_current_start:cache_end] = 1.0

            # attn_probs: [B, N, sample, cache_end], same_frame_mask: [cache_end]
            same_frame_attn = (attn_probs * same_frame_mask.view(1, 1, 1, -1)).sum(dim=-1).mean()
            total_attn = attn_probs.sum(dim=-1).mean()
            cross_frame_ratio = 1.0 - (same_frame_attn / total_attn).item()

            t_val = self.current_timestep if self.current_timestep is not None else 0.0
            self.attention_records[layer_idx].append(
                (self.current_chunk_idx, t_val, cross_frame_ratio)
            )

    # ==================== 输出变化分析 ====================

    def record_layer_output(
        self,
        output: torch.Tensor,
        layer_idx: int,
        is_teacher_forcing: bool = False,
    ):
        """
        记录每层 block 的输出特征（用于分析随 timestep 的变化）。
        
        Args:
            output: block 输出 [B, S, C]
            layer_idx: 当前层索引
            is_teacher_forcing: 是否为 teacher forcing 模式
        """
        if not self.active or not self.analyze_output_variation:
            return
        if self.current_timestep is None:
            return

        with torch.no_grad():
            if is_teacher_forcing:
                total_seq_len = self.num_frames * self.frame_seq_length
                feat = output[:, total_seq_len:total_seq_len * 2].detach()
            else:
                feat = output.detach()

            seq_len = feat.shape[1]
            hidden_dim = feat.shape[-1]

            # 对所有 token 取均值特征，减少存储 [B, C]
            feat_mean = feat.mean(dim=1)  # [B, C]

            # 用 (chunk_idx, timestep) 作为 key，只保留第一个 batch
            key = (self.current_chunk_idx, self.current_timestep)
            self.layer_outputs[layer_idx][key] = feat_mean[0].cpu()

    # ==================== 结果输出 ====================

    def summarize_attention(self) -> str:
        """
        生成 attention 分析的纯文本摘要。
        按帧块和 timestep 展示每层的跨帧 attention 比例。
        """
        lines = []
        lines.append("=" * 80)
        lines.append("Causal Attention 跨帧激活程度分析（推理）")
        lines.append("=" * 80)

        # 按层汇总：每层在所有 (chunk, timestep) 上的平均跨帧 attention 比例
        lines.append(f"\n{'层索引':>8} | {'跨帧Attn比例(全局均值)':>24} | {'记录数':>8}")
        lines.append("-" * 80)

        for layer_idx in sorted(self.attention_records.keys()):
            records = self.attention_records[layer_idx]
            ratios = [r[2] for r in records]
            avg_ratio = sum(ratios) / len(ratios)
            lines.append(
                f"{layer_idx:>8} | {avg_ratio:>24.4f} | {len(ratios):>8}"
            )

        # 按 timestep 汇总：每个 timestep 上所有层的平均跨帧 attention 比例
        lines.append(f"\n{'Timestep':>12} | {'跨帧Attn比例(所有层均值)':>28} | {'记录数':>8}")
        lines.append("-" * 80)

        timestep_records: Dict[float, List[float]] = defaultdict(list)
        for layer_idx in sorted(self.attention_records.keys()):
            for chunk_idx, t_val, ratio in self.attention_records[layer_idx]:
                timestep_records[t_val].append(ratio)

        for t_val in sorted(timestep_records.keys(), reverse=True):
            ratios = timestep_records[t_val]
            avg = sum(ratios) / len(ratios)
            lines.append(f"{t_val:>12.1f} | {avg:>28.4f} | {len(ratios):>8}")

        lines.append("\n" + "=" * 80)
        lines.append("说明：跨帧Attn比例越高，表示该层越依赖其他帧的信息（causal attention 越活跃）")
        lines.append("")
        return "\n".join(lines)

    def _compute_variation_data(self):
        """
        计算所有 chunk 平均后的 variation 数据。
        返回 {layer_idx: {(t1, t2): {"cos_dist": float, "l2_dist": float, "relative_change": float}}}，
        以及排序后的 timestep 列表。
        """
        layers = sorted(self.layer_outputs.keys())
        if not layers:
            return {}, []

        # 收集所有 chunk
        all_chunks = set()
        for layer_idx in layers:
            for (chunk_idx, t_val) in self.layer_outputs[layer_idx]:
                all_chunks.add(chunk_idx)
        all_chunks = sorted(all_chunks)

        if not all_chunks:
            return {}, []

        # 收集所有 timestep（取所有 chunk 的并集）
        all_timesteps = set()
        for layer_idx in layers:
            for (ci, t_val) in self.layer_outputs[layer_idx]:
                all_timesteps.add(t_val)
        sorted_timesteps = sorted(all_timesteps, reverse=True)

        if len(sorted_timesteps) < 2:
            return {}, sorted_timesteps

        # 对每层、每个 timestep 区间，取所有 chunk 的平均
        variation_data = {}
        for layer_idx in layers:
            variation_data[layer_idx] = {}
            for i in range(len(sorted_timesteps) - 1):
                t1, t2 = sorted_timesteps[i], sorted_timesteps[i + 1]
                cos_dists = []
                l2_dists = []
                rel_changes = []

                for chunk_idx in all_chunks:
                    key1 = (chunk_idx, t1)
                    key2 = (chunk_idx, t2)
                    if key1 in self.layer_outputs[layer_idx] and key2 in self.layer_outputs[layer_idx]:
                        feat1 = self.layer_outputs[layer_idx][key1].float()
                        feat2 = self.layer_outputs[layer_idx][key2].float()
                        cos_sim = torch.nn.functional.cosine_similarity(
                            feat1.unsqueeze(0), feat2.unsqueeze(0)
                        ).item()
                        cos_dists.append(1.0 - cos_sim)
                        l2_dist = (feat1 - feat2).norm().item()
                        l2_dists.append(l2_dist)
                        feat_norm = feat1.norm().item()
                        rel_changes.append(l2_dist / (feat_norm + 1e-8))

                if cos_dists:
                    variation_data[layer_idx][(t1, t2)] = {
                        "cos_dist": sum(cos_dists) / len(cos_dists),
                        "l2_dist": sum(l2_dists) / len(l2_dists),
                        "relative_change": sum(rel_changes) / len(rel_changes),
                    }

        return variation_data, sorted_timesteps

    def summarize_output_variation(self) -> str:
        """
        生成输出变化分析的纯文本摘要。
        计算每层输出在不同 timestep 之间的变化程度（所有 chunk 取平均）。
        """
        lines = []
        lines.append("=" * 80)
        lines.append("每层输出随 Timestep 变化程度分析（推理，所有帧块平均）")
        lines.append("=" * 80)

        variation_data, sorted_timesteps = self._compute_variation_data()
        if not variation_data or len(sorted_timesteps) < 2:
            lines.append("\n数据不足，无法分析。")
            return "\n".join(lines)

        for layer_idx in sorted(variation_data.keys()):
            layer_data = variation_data[layer_idx]
            if not layer_data:
                continue

            lines.append(f"\n--- 第 {layer_idx} 层 ---")
            lines.append(f"{'Timestep区间':>25} | {'余弦距离':>12} | {'L2距离':>12} | {'相对变化率':>12}")
            lines.append("-" * 70)

            for i in range(len(sorted_timesteps) - 1):
                t1, t2 = sorted_timesteps[i], sorted_timesteps[i + 1]
                if (t1, t2) in layer_data:
                    d = layer_data[(t1, t2)]
                    lines.append(
                        f"{t1:>10.1f} -> {t2:>10.1f} | {d['cos_dist']:>12.6f} | {d['l2_dist']:>12.4f} | {d['relative_change']:>12.6f}"
                    )

        lines.append("\n" + "=" * 80)
        lines.append("说明：余弦距离越大/L2距离越大，表示该层输出对 timestep 越敏感")
        lines.append("")
        return "\n".join(lines)

    def save_raw_attention_records(self, tag: str = "inference"):
        """逐条保存未跨 block、timestep 或样本平均的 attention 指标。"""
        if not self.analyze_attention or not self.attention_records:
            return

        output_path = os.path.join(self.output_dir, f"attention_raw_{tag}.csv")
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "layer_id",
                    "record_index",
                    "block_id",
                    "timestep",
                    "cross_block_ratio",
                ],
            )
            writer.writeheader()
            for layer_id in sorted(self.attention_records.keys()):
                for record_index, (block_id, timestep, ratio) in enumerate(
                    self.attention_records[layer_id]
                ):
                    writer.writerow(
                        {
                            "layer_id": layer_id,
                            "record_index": record_index,
                            "block_id": block_id,
                            "timestep": timestep,
                            "cross_block_ratio": ratio,
                        }
                    )
        print(f"[分析] Attention 原始记录已保存至: {output_path}")

    def save_text_report(self, tag: str = "inference"):
        """保存纯文本分析报告"""
        report_path = os.path.join(self.output_dir, f"analysis_{tag}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            if self.analyze_attention and self.attention_records:
                f.write(self.summarize_attention())
                f.write("\n\n")
            if self.analyze_output_variation and self.layer_outputs:
                f.write(self.summarize_output_variation())
        print(f"[分析] 纯文本报告已保存至: {report_path}")

    def save_visualization(self, tag: str = "inference"):
        """保存可视化图表"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            print("[分析] matplotlib 未安装，跳过可视化输出。使用纯文本报告。")
            return

        if self.analyze_attention and self.attention_records:
            self._plot_attention_heatmap(tag, plt, np)

        if self.analyze_output_variation and self.layer_outputs:
            self._plot_output_variation(tag, plt, np)

    def _plot_attention_heatmap(self, tag: str, plt, np):
        """绘制跨帧 attention 比例的热力图（层 x timestep）"""
        layers = sorted(self.attention_records.keys())
        if not layers:
            return

        # 收集所有 timestep
        all_timesteps = set()
        for layer_idx in layers:
            for chunk_idx, t_val, ratio in self.attention_records[layer_idx]:
                all_timesteps.add(t_val)
        sorted_timesteps = sorted(all_timesteps, reverse=True)

        if not sorted_timesteps:
            return

        # 构建热力图：行=层，列=timestep
        heatmap_data = np.zeros((len(layers), len(sorted_timesteps)))
        for li, layer_idx in enumerate(layers):
            # 按 timestep 分组取均值
            t_to_ratios: Dict[float, List[float]] = defaultdict(list)
            for chunk_idx, t_val, ratio in self.attention_records[layer_idx]:
                t_to_ratios[t_val].append(ratio)
            for ti, t_val in enumerate(sorted_timesteps):
                if t_val in t_to_ratios:
                    heatmap_data[li, ti] = sum(t_to_ratios[t_val]) / len(t_to_ratios[t_val])

        fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [3, 1]})

        # 左图：热力图
        ax = axes[0]
        im = ax.imshow(heatmap_data, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel('Layer Index', fontsize=12)
        ax.set_title(f'Cross-Frame Attention Ratio per Layer & Timestep ({tag})', fontsize=13)

        if len(sorted_timesteps) <= 25:
            ax.set_xticks(range(len(sorted_timesteps)))
            ax.set_xticklabels([f'{t:.0f}' for t in sorted_timesteps], fontsize=7, rotation=45, ha='right')
        else:
            tick_step = max(1, len(sorted_timesteps) // 15)
            tick_positions = list(range(0, len(sorted_timesteps), tick_step))
            ax.set_xticks(tick_positions)
            ax.set_xticklabels([f'{sorted_timesteps[i]:.0f}' for i in tick_positions], fontsize=7, rotation=45, ha='right')

        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([str(l) for l in layers], fontsize=8)
        plt.colorbar(im, ax=ax, label='Cross-Frame Attn Ratio')

        # 右图：每层的平均跨帧 attention 比例柱状图
        ax2 = axes[1]
        avg_ratios = [heatmap_data[li].mean() for li in range(len(layers))]
        bars = ax2.barh(range(len(layers)), avg_ratios, color='steelblue', alpha=0.8)
        ax2.set_xlabel('Avg Cross-Frame Attn Ratio', fontsize=12)
        ax2.set_ylabel('Layer Index', fontsize=12)
        ax2.set_title('Per-Layer Average', fontsize=13)
        ax2.set_yticks(range(len(layers)))
        ax2.set_yticklabels([str(l) for l in layers], fontsize=8)
        ax2.set_xlim(0, max(avg_ratios) * 1.2 if max(avg_ratios) > 0 else 1)
        ax2.invert_yaxis()
        for bar, ratio in zip(bars, avg_ratios):
            ax2.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2.,
                     f'{ratio:.3f}', ha='left', va='center', fontsize=7)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, f"attention_cross_frame_{tag}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[分析] Attention 分析图已保存至: {save_path}")

    def _plot_output_variation(self, tag: str, plt, np):
        """绘制每层输出随 timestep 变化的热力图（所有 chunk 取平均，使用对数色标）"""
        from matplotlib.colors import LogNorm, SymLogNorm

        variation_data, sorted_timesteps = self._compute_variation_data()
        if not variation_data or len(sorted_timesteps) < 2:
            return

        layers = sorted(variation_data.keys())
        intervals = [(sorted_timesteps[i], sorted_timesteps[i + 1])
                     for i in range(len(sorted_timesteps) - 1)]

        # 构建热力图数据
        heatmap_data = np.zeros((len(layers), len(intervals)))
        for li, layer_idx in enumerate(layers):
            for ii, (t1, t2) in enumerate(intervals):
                if (t1, t2) in variation_data[layer_idx]:
                    heatmap_data[li, ii] = variation_data[layer_idx][(t1, t2)]["cos_dist"]

        # 使用对数色标，避免极端值导致其他区域颜色一致
        # 将零值替换为极小正数以兼容 LogNorm
        heatmap_positive = np.where(heatmap_data > 0, heatmap_data, np.nan)
        valid_values = heatmap_positive[~np.isnan(heatmap_positive)]
        if len(valid_values) == 0:
            return

        vmin = float(np.nanmin(valid_values))
        vmax = float(np.nanmax(valid_values))
        # 确保 vmin > 0 且 vmin < vmax
        if vmin <= 0:
            vmin = 1e-8
        if vmin >= vmax:
            vmin = vmax / 10.0

        # 将零值填充为 vmin（避免 LogNorm 报错）
        heatmap_plot = np.where(heatmap_data > 0, heatmap_data, vmin)

        fig, ax = plt.subplots(figsize=(max(12, len(intervals) * 0.6), max(8, len(layers) * 0.3)))
        im = ax.imshow(
            heatmap_plot, aspect='auto', cmap='YlOrRd', interpolation='nearest',
            norm=LogNorm(vmin=vmin, vmax=vmax)
        )
        ax.set_xlabel('Timestep Interval', fontsize=12)
        ax.set_ylabel('Layer Index', fontsize=12)
        ax.set_title(f'Output Variation (Cosine Distance, Log Scale, All Chunks Avg) ({tag})', fontsize=13)

        if len(intervals) <= 20:
            ax.set_xticks(range(len(intervals)))
            ax.set_xticklabels(
                [f'{t1:.0f}->{t2:.0f}' for t1, t2 in intervals],
                fontsize=7, rotation=45, ha='right'
            )
        else:
            tick_step = max(1, len(intervals) // 15)
            tick_positions = list(range(0, len(intervals), tick_step))
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(
                [f'{intervals[i][0]:.0f}->{intervals[i][1]:.0f}' for i in tick_positions],
                fontsize=7, rotation=45, ha='right'
            )

        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([str(l) for l in layers], fontsize=8)
        cbar = plt.colorbar(im, ax=ax, label='Cosine Distance (log scale)')
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, f"output_variation_{tag}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[分析] 输出变化分析图已保存至: {save_path}")

    def save_results(self, tag: str = "inference"):
        """保存原始记录、文本摘要和可视化结果。"""
        if not self.active:
            return
        self.save_raw_attention_records(tag)
        self.save_text_report(tag)
        self.save_visualization(tag)
