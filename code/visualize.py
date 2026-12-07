"""
visualize.py — 离线论文级高清图表与实证表格自动生成模块

完全基于 results/<exp_name>/ 下的轻量 JSON 产物运行（无需 GPU 或模型权重）：
1. fig1_convergence_efficiency.png : 同口径未平滑 NLL (固定训练子集 vs 验证集) + Val BLEU-4 + 训练/解码效率
2. fig2_length_buckets.png         : 按源句词数分桶的测试集 BLEU-4（横轴显式标注各桶样本数 N）
3. fig3_attention_heatmaps.png     : 同一例句下 M3 Bahdanau Attention vs M4/M5 Cross-Attention 热力图对比
4. fig4_gradient_diagnostics.png   : 训练期裁剪前全局梯度范数 + 源输入 Embedding 位置梯度 L2 范数诊断
5. fig5_ablations_beam.png         : 生成优化消融收益对比 + 单句 Beam Search 候选路径得分演进
6. 自动导出主结果表 (main_results_table.md) 与 Case Study + Failure Case 剖析表 (case_study_table.md)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import load_json, ensure_dir


# 统一学术配色与清晰显示名称
MODEL_LABELS: Dict[str, str] = {
    "m1_lstm": "M1: Vanilla LSTM",
    "m2_gru": "M2: Vanilla GRU",
    "m3_lstm_attn": "M3: LSTM + Attn",
    "m4_transformer": "M4: Transformer (Post-LN)",
    "m4_transformer_preln": "M4-PreLN: Transformer",
    "m5_modern_transformer": "M5: Modern Transformer",
    "m4_transformer_ls0": "M4 (No Label Smoothing)",
    "m4_transformer_word": "M4 (Word-level)",
}

MAIN_MODELS = [
    "m1_lstm",
    "m2_gru",
    "m3_lstm_attn",
    "m4_transformer",
    "m4_transformer_preln",
    "m5_modern_transformer",
]

PALETTE = {
    "m1_lstm": "#D95F02",
    "m2_gru": "#E6AB02",
    "m3_lstm_attn": "#1B9E77",
    "m4_transformer": "#386CB0",
    "m4_transformer_preln": "#7570B3",
    "m5_modern_transformer": "#E7298A",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load_existing_histories(results_dir: Path, names: List[str]) -> Dict[str, Any]:
    out = {}
    for n in names:
        p = results_dir / n / "history.json"
        if p.exists():
            out[n] = load_json(p)
    return out


def _load_existing_metrics(results_dir: Path, names: List[str], tag: str = "test_greedy") -> Dict[str, Any]:
    out = {}
    for n in names:
        p = results_dir / n / f"metrics_{tag}.json"
        if p.exists():
            out[n] = load_json(p)
    return out


def plot_fig1_convergence_and_efficiency(results_dir: Path, fig_dir: Path) -> None:
    histories = _load_existing_histories(results_dir, MAIN_MODELS)
    metrics = _load_existing_metrics(results_dir, MAIN_MODELS, tag="test_greedy")
    if not histories:
        print("[Vis] Skip Fig 1 (no history.json found).")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # 子图 1：同口径未平滑 NLL（实线 Val NLL vs 虚线固定训练子集 Train-Eval NLL）
    ax = axes[0]
    for name, h in histories.items():
        epochs = [r["epoch"] for r in h["history"]]
        val_nll = [r["val_nll_loss"] for r in h["history"]]
        tr_nll = [r["train_eval_nll_loss"] for r in h["history"]]
        color = PALETTE.get(name, None)
        label = MODEL_LABELS.get(name, name)
        ax.plot(epochs, val_nll, color=color, linewidth=2.0, label=f"{label} (Val)")
        ax.plot(epochs, tr_nll, color=color, linewidth=1.2, linestyle="--", alpha=0.65)
    ax.set_title("Unsmoothed NLL Convergence\n(Solid: Val, Dashed: Fixed Train Subset)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Unsmoothed NLL Loss (per non-PAD token)")
    ax.legend(loc="upper right", frameon=True)

    # 子图 2：Validation BLEU-4 收敛曲线（仅绘制实际执行 BLEU 评估的轮次）
    ax = axes[1]
    for name, h in histories.items():
        pts = [(r["epoch"], r["val_bleu4"]) for r in h["history"] if r["val_bleu4"] is not None]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(
            xs, ys, marker="o", markersize=3.2, linewidth=1.9,
            color=PALETTE.get(name, None), label=MODEL_LABELS.get(name, name)
        )
    ax.set_title("Validation BLEU-4 Trajectory (Greedy)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation BLEU-4")
    ax.legend(loc="lower right", frameon=True)

    # 子图 3：单轮训练耗时（左轴）与测试集批量解码吞吐（右轴）
    ax = axes[2]
    names = list(histories.keys())
    x = np.arange(len(names))
    ep_times = [histories[n]["avg_epoch_time_sec"] for n in names]
    short_labels = [MODEL_LABELS[n].split(":")[0] for n in names]
    bars1 = ax.bar(x - 0.18, ep_times, width=0.36, color="#4C72B0", label="Train Time / Epoch (s)")
    ax.set_ylabel("Avg Train Time / Epoch (s)", color="#4C72B0")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=15)
    ax.set_title("Training Time vs. Greedy Decoding Throughput")

    if metrics:
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        throughputs = [metrics[n]["decode_sentences_per_sec"] if n in metrics else 0.0 for n in names]
        ax2.bar(x + 0.18, throughputs, width=0.36, color="#55A868", label="Test Decode (sent/s)")
        ax2.set_ylabel("Test Decode Throughput (sent/s)", color="#55A868")
        ax2.grid(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True)
    else:
        ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = fig_dir / "fig1_convergence_efficiency.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vis] Saved {out_path}")


def plot_fig2_length_buckets(results_dir: Path, fig_dir: Path) -> None:
    metrics = _load_existing_metrics(results_dir, MAIN_MODELS, tag="test_greedy")
    if not metrics:
        print("[Vis] Skip Fig 2 (no test_greedy metrics found).")
        return

    first_m = next(iter(metrics.values()))
    buckets = first_m["length_buckets"]
    x_labels = [f"{b['bucket']} words\n(N={b['count']})" for b in buckets]
    x = np.arange(len(buckets))

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for name, m in metrics.items():
        ys = [b["bleu4"] for b in m["length_buckets"]]
        ax.plot(
            x, ys, marker="o", linewidth=2.1, markersize=6,
            color=PALETTE.get(name, None), label=MODEL_LABELS.get(name, name)
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Source Sentence Length Bucket (German Words)")
    ax.set_ylabel("Test BLEU-4 (Greedy)")
    ax.set_title("Does Architecture / Attention Gain Scale with Source Sentence Length?")
    ax.legend(loc="best", frameon=True)

    plt.tight_layout()
    out_path = fig_dir / "fig2_length_buckets.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vis] Saved {out_path}")


def plot_fig3_attention_heatmaps(results_dir: Path, fig_dir: Path, example_rank: int = 0) -> None:
    candidates = ["m3_lstm_attn", "m4_transformer", "m5_modern_transformer"]
    loaded = []
    for name in candidates:
        p = results_dir / name / "attention_examples_test.json"
        if p.exists():
            items = load_json(p)
            if items and example_rank < len(items):
                loaded.append((name, items[example_rank]))

    if not loaded:
        print("[Vis] Skip Fig 3 (no attention_examples_test.json found).")
        return

    n_plots = len(loaded)
    fig, axes = plt.subplots(1, n_plots, figsize=(5.8 * n_plots, 5.2))
    if n_plots == 1:
        axes = [axes]

    for ax, (name, item) in zip(axes, loaded):
        mat = np.array(item["attention"])
        src_toks = [t.replace("▁", " ") for t in item["src_tokens"]]
        pred_toks = [t.replace("▁", " ") for t in item["pred_tokens"]]
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=max(0.5, float(mat.max())))
        ax.set_xticks(np.arange(len(src_toks)))
        ax.set_xticklabels(src_toks, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(pred_toks)))
        ax.set_yticklabels(pred_toks, fontsize=8)
        ax.set_xlabel("Source Tokens (DE)")
        ax.set_ylabel("Generated Tokens (EN)")
        ax.set_title(f"{MODEL_LABELS.get(name, name)}\nPred: {item['pred_text'][:48]}")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ref_text = loaded[0][1]["ref_text"]
    src_text = loaded[0][1]["src_text"]
    fig.suptitle(f"Cross-Attention Alignment (Test #{loaded[0][1]['idx']})\nSrc: {src_text} | Ref: {ref_text}", fontsize=10, y=1.02)
    plt.tight_layout()
    out_path = fig_dir / "fig3_attention_heatmaps.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vis] Saved {out_path}")


def plot_fig4_gradient_diagnostics(results_dir: Path, fig_dir: Path) -> None:
    histories = _load_existing_histories(results_dir, MAIN_MODELS)
    if not histories:
        print("[Vis] Skip Fig 4 (no history.json found).")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # 左图：训练期裁剪前全局梯度 L2 范数
    ax = axes[0]
    for name, h in histories.items():
        epochs = [r["epoch"] for r in h["history"]]
        gnorms = [r["grad_norm_mean"] for r in h["history"]]
        ax.plot(
            epochs, gnorms, linewidth=1.9,
            color=PALETTE.get(name, None), label=MODEL_LABELS.get(name, name)
        )
    ax.set_title("Pre-Clipping Global Gradient L2 Norm During Training")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Global Grad L2 Norm")
    ax.legend(loc="upper right", frameon=True)

    # 右图：统一口径源输入 Embedding 梯度范数（相对归一化敏感度分布，排除 PAD/BOS/EOS）
    ax = axes[1]
    sample_n = 0
    for name, h in histories.items():
        diag = h.get("source_embedding_grad_diag")
        if not diag:
            continue
        sample_n = max(sample_n, diag.get("num_samples", 0))
        xs = diag["rel_bin_centers"]
        ys = diag["relative_grad_norm_mean"]
        ax.plot(
            xs, ys, marker="s", markersize=4.5, linewidth=2.0,
            color=PALETTE.get(name, None), label=MODEL_LABELS.get(name, name)
        )
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title(
        f"Normalized Input Embedding Gradient ||dL/de_i||_2 Across Source Positions\n"
        f"(Same Unsmoothed NLL, Excl. PAD/BOS/EOS, N={sample_n})"
    )
    ax.set_xlabel("Relative Source Position (0.0 = Start, 1.0 = End)")
    ax.set_ylabel("Relative Gradient Norm (Normalized by Sentence Mean)")
    ax.legend(loc="best", frameon=True)

    plt.tight_layout()
    out_path = fig_dir / "fig4_gradient_diagnostics.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vis] Saved {out_path}")


def plot_fig5_ablations_and_beam(results_dir: Path, fig_dir: Path) -> None:
    # 收集可用的消融结果（Beam Search、Label Smoothing、Word vs BPE）
    ablation_items = []
    m4_base = results_dir / "m4_transformer" / "metrics_test_greedy.json"
    if m4_base.exists():
        m4 = load_json(m4_base)
        ablation_items.append(("M4 BPE\n(LS=0.1, Greedy)", m4["bleu4"], m4["rouge_l"]))

        # 查找任意 M4 test_beam* 结果
        for p in sorted((results_dir / "m4_transformer").glob("metrics_test_beam*.json")):
            mb = load_json(p)
            ablation_items.append((f"M4 BPE\n(Beam k={mb['beam_size']})", mb["bleu4"], mb["rouge_l"]))
            break

    m4_ls0 = results_dir / "m4_transformer_ls0" / "metrics_test_greedy.json"
    if m4_ls0.exists():
        m = load_json(m4_ls0)
        ablation_items.append(("M4 BPE\n(LS=0.0, Greedy)", m["bleu4"], m["rouge_l"]))

    m4_word = results_dir / "m4_transformer_word" / "metrics_test_greedy.json"
    if m4_word.exists():
        m = load_json(m4_word)
        ablation_items.append(("M4 Word-level\n(LS=0.1, Greedy)", m["bleu4"], m["rouge_l"]))

    # 查找 Beam Search 轨迹文件
    trace_files = list(results_dir.glob("*/beam_trace_*.json"))
    if not ablation_items and not trace_files:
        print("[Vis] Skip Fig 5 (no ablation metrics or beam trace found).")
        return

    n_cols = 2 if (ablation_items and trace_files) else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(7.2 * n_cols, 4.8), constrained_layout=True)
    if n_cols == 1:
        axes = [axes]
    ax_idx = 0

    if ablation_items:
        ax = axes[ax_idx]
        ax_idx += 1
        labels = [it[0] for it in ablation_items]
        b4s = [it[1] for it in ablation_items]
        rls = [it[2] for it in ablation_items]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, b4s, width=0.35, color="#386CB0", label="Test BLEU-4")
        ax.bar(x + 0.18, rls, width=0.35, color="#1B9E77", label="Test ROUGE-L")
        for i, (b, r) in enumerate(zip(b4s, rls)):
            ax.text(i - 0.18, b + 0.4, f"{b:.1f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + 0.18, r + 0.4, f"{r:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Score")
        ax.set_title("Generation Quality Ablations on Test Set")
        ax.legend(loc="lower right", frameon=True)

    if trace_files:
        ax = axes[ax_idx]
        trace_data = load_json(trace_files[0])
        steps = [s["step"] for s in trace_data["trace"]]
        k = trace_data["beam_size"]
        for rank in range(k):
            ys = [
                s["beams"][rank]["norm_score"] if rank < len(s["beams"]) else np.nan
                for s in trace_data["trace"]
            ]
            ax.plot(steps, ys, marker="o", markersize=3.5, linewidth=1.8, label=f"Beam Rank #{rank+1}")
        ax.set_xlabel("Decoding Step")
        ax.set_ylabel("Length-Normalized Log-Prob Score")
        ax.set_title(
            f"Beam Search Trajectory (k={k}, alpha={trace_data['length_penalty']})\n"
            f"Beam: {trace_data['beam_text'][:45]}"
        )
        ax.legend(loc="best", frameon=True)

    out_path = fig_dir / "fig5_ablations_beam.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vis] Saved {out_path}")


def export_markdown_tables(results_dir: Path, fig_dir: Path) -> None:
    """自动生成主结果 Markdown 表与包含 Failure Case 的 Case Study 表。"""
    histories = _load_existing_histories(results_dir, MAIN_MODELS)
    metrics = _load_existing_metrics(results_dir, MAIN_MODELS, tag="test_greedy")

    if metrics:
        ref_params = (
            metrics["m4_transformer"]["param_stats"]["total_unique_params"]
            if "m4_transformer" in metrics
            else next(iter(metrics.values()))["param_stats"]["total_unique_params"]
        )
        lines = [
            "# 主结果对比表（测试集，统一 Greedy 解码）\n",
            "| 模型 | 唯一总参数 (M) | 非嵌入参数 (M) | 相对 M4 | 单轮耗时 (s) | 最佳轮次 | Val BLEU-4 | Test BLEU-1 | Test BLEU-2 | Test BLEU-4 | Test ROUGE-L | Test BERTScore (F1) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for name in MAIN_MODELS:
            if name not in metrics:
                continue
            m = metrics[name]
            h = histories.get(name, {})
            ps = m["param_stats"]
            diff = 100.0 * (ps["total_unique_params"] - ref_params) / ref_params
            ep_sec = h.get("avg_epoch_time_sec", "-")
            bs = f"{m['bertscore_f1']:.4f}" if m["bertscore_f1"] is not None else "N/A"
            lines.append(
                f"| {MODEL_LABELS[name]} | {ps['total_m']:.4f} | {ps['non_embedding_m']:.4f} | "
                f"{diff:+.2f}% | {ep_sec} | {m['best_epoch']} | {m['best_val_bleu4']:.2f} | "
                f"{m['bleu1']:.2f} | {m['bleu2']:.2f} | {m['bleu4']:.2f} | {m['rouge_l']:.2f} | {bs} |"
            )
        (fig_dir / "main_results_table.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"[Vis] Saved {fig_dir / 'main_results_table.md'}")

    # 自动整理 Case Study 候选样本（包含改进明显样本 + 改进后仍译错的 Failure Case）
    pred_models = [n for n in ["m1_lstm", "m3_lstm_attn", "m4_transformer", "m5_modern_transformer"]
                   if (results_dir / n / "predictions_test_greedy.json").exists()]
    if len(pred_models) >= 2:
        preds_by_model = {
            n: load_json(results_dir / n / "predictions_test_greedy.json") for n in pred_models
        }
        n_samples = len(preds_by_model[pred_models[0]])
        # 简易词重叠率用于筛选“差异大例句”和“全员失败短例”
        def word_overlap(a: str, b: str) -> float:
            sa, sb = set(a.lower().split()), set(b.lower().split())
            return len(sa & sb) / max(1, len(sb))

        scored = []
        for i in range(n_samples):
            ref = preds_by_model[pred_models[0]][i]["ref"]
            src_len = preds_by_model[pred_models[0]][i]["src_word_len"]
            s_first = word_overlap(preds_by_model[pred_models[0]][i]["pred"], ref)
            s_last = word_overlap(preds_by_model[pred_models[-1]][i]["pred"], ref)
            scored.append((i, src_len, s_first, s_last, s_last - s_first))

        # 挑选 3 条改进最明显的例句 + 2 条短句但改进后依然低分的 Failure Case 候选
        improved = sorted([x for x in scored if x[1] >= 10], key=lambda x: x[4], reverse=True)[:3]
        failures = sorted([x for x in scored if 6 <= x[1] <= 14], key=lambda x: x[3])[:2]

        md = ["# Case Study 与 Failure Case 候选样本\n"]
        for title, group in [("典型改善案例（长句 / 复杂结构）", improved), ("Failure Case 候选（改进后仍译错的短例）", failures)]:
            md.append(f"## {title}\n")
            for idx, slen, sf, sl, _ in group:
                base = preds_by_model[pred_models[0]][idx]
                md.append(f"### Test #{idx} (Source words: {slen})")
                md.append(f"- **Source (DE)**: {base['src']}")
                md.append(f"- **Reference (EN)**: {base['ref']}")
                for mname in pred_models:
                    md.append(f"- **{MODEL_LABELS[mname]}**: {preds_by_model[mname][idx]['pred']}")
                md.append("")
        (fig_dir / "case_study_table.md").write_text("\n".join(md), encoding="utf-8")
        print(f"[Vis] Saved {fig_dir / 'case_study_table.md'}")


def main():
    parser = argparse.ArgumentParser(description="Generate all publication-ready figures and tables")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--fig-dir", type=str, default="results/figures")
    parser.add_argument("--attn-rank", type=int, default=0)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    fig_dir = ensure_dir(args.fig_dir)

    plot_fig1_convergence_and_efficiency(results_dir, fig_dir)
    plot_fig2_length_buckets(results_dir, fig_dir)
    plot_fig3_attention_heatmaps(results_dir, fig_dir, example_rank=args.attn_rank)
    plot_fig4_gradient_diagnostics(results_dir, fig_dir)
    plot_fig5_ablations_and_beam(results_dir, fig_dir)
    export_markdown_tables(results_dir, fig_dir)


if __name__ == "__main__":
    main()
