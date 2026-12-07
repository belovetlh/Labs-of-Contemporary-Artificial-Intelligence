"""
smoke_test.py — 本地 CPU 全流程端到端单元测试与冒烟验证

验证项目：
1. 6 个主对照模型（M1~M5、M4-PreLN）在 8,000 词表下的唯一可训练参数精确对齐；
2. 前向传播、反向传播与统一源输入 Embedding 梯度钩子校验；
3. Transformer 严格因果掩码零泄露单元测试（扰动未来 token，前缀预测差异严格为 0）；
4. 源序列 PAD 掩码零注意力权重校验；
5. 端到端离线流水线验证：合成数据训练 2 epoch（含 eval_bleu_every=2 按次早停验证）
   -> Greedy & Beam Search 解码 -> 评估脚本 -> 可视化脚本全自动生成 5 张图与 Markdown 表，
   最后自动清理临时目录。
"""

import shutil
import sys
import tempfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import torch

from config import get_config, PAD_ID, BOS_ID
from evaluate import evaluate_checkpoint
from models import build_model, is_transformer_model
from train import run_single_experiment, run_validation_beam_search_tuning
from utils import count_unique_parameters, set_seed
from visualize import (
    plot_fig1_convergence_and_efficiency,
    plot_fig2_length_buckets,
    plot_fig3_attention_heatmaps,
    plot_fig4_gradient_diagnostics,
    plot_fig5_ablations_and_beam,
    export_markdown_tables,
)


def verify_parameter_alignment(vocab_size: int = 8000):
    print("=" * 88)
    print(f"[Test 1] Unique Trainable Parameter Alignment (Shared Vocab = {vocab_size})")
    print("=" * 88)
    names = [
        "m1_lstm",
        "m2_gru",
        "m3_lstm_attn",
        "m4_transformer",
        "m4_transformer_preln",
        "m5_modern_transformer",
    ]
    models = {}
    stats = {}
    for name in names:
        cfg = get_config(name)
        m = build_model(cfg, vocab_size, vocab_size)
        models[name] = m
        stats[name] = count_unique_parameters(m)

    ref = stats["m4_transformer"]["total_unique_params"]
    print(f"{'Model':24s} | {'Total Unique':>12s} | {'Embedding':>10s} | {'Backbone':>10s} | {'vs M4':>8s}")
    print("-" * 88)
    for name in names:
        s = stats[name]
        diff_pct = 100.0 * (s["total_unique_params"] - ref) / ref
        print(
            f"{name:24s} | {s['total_unique_params']:12,d} | "
            f"{s['embedding_m']:9.4f}M | {s['non_embedding_m']:9.4f}M | {diff_pct:+7.2f}%"
        )
        assert abs(diff_pct) <= 1.0, f"{name} param diff {diff_pct:.2f}% exceeds 1.0%!"
    return models


def verify_forward_backward_and_masks(models):
    print("\n" + "=" * 88)
    print("[Test 2] Forward / Backward / PAD Mask / Causal Zero-Leakage / Embedding Grad Checks")
    print("=" * 88)
    set_seed(42)
    B, S, T = 2, 12, 10
    src = torch.randint(4, 100, (B, S))
    src[1, 8:] = PAD_ID
    src_lengths = torch.tensor([12, 8], dtype=torch.long)

    tgt = torch.randint(4, 100, (B, T))
    tgt[:, 0] = BOS_ID
    tgt[1, 7:] = PAD_ID

    tgt_perturbed = tgt.clone()
    tgt_perturbed[:, 4:] = (tgt[:, 4:] + 17) % 90 + 4

    for name, model in models.items():
        model.train()
        model.zero_grad()
        out = model(src, tgt, src_lengths=src_lengths, retain_src_emb_grad=True)
        assert out.shape == (B, T - 1, 8000), f"{name} bad shape: {out.shape}"
        out.sum().backward()

        emb_tensor = (
            model._last_src_emb if is_transformer_model(model) else model.encoder._last_src_emb
        )
        assert emb_tensor is not None and emb_tensor.grad is not None, f"{name} missing src emb grad"
        grad_norm = emb_tensor.grad.norm().item()
        assert grad_norm > 0, f"{name} zero src emb grad!"

        model.eval()
        with torch.no_grad():
            if is_transformer_model(model):
                logits_a, cross_attn = model(src, tgt, src_lengths=src_lengths, return_attention=True)
                logits_b = model(src, tgt_perturbed, src_lengths=src_lengths)
                prefix_diff = (logits_a[:, :4] - logits_b[:, :4]).abs().max().item()
                future_diff = (logits_a[:, 4:] - logits_b[:, 4:]).abs().max().item()
                pad_attn_sum = cross_attn[1, :, :, 8:].abs().sum().item()
                assert prefix_diff == 0.0, f"{name} CAUSAL LEAKAGE! prefix_diff={prefix_diff}"
                assert future_diff > 0.0, f"{name} future positions unexpectedly identical!"
                assert pad_attn_sum == 0.0, f"{name} attended to PAD tokens!"
                print(
                    f"PASS {name:22s} | grad_norm={grad_norm:8.2f} | "
                    f"causal_prefix_diff={prefix_diff:.1e} | pad_attn_sum={pad_attn_sum:.1e}"
                )
            elif name == "m3_lstm_attn":
                logits_a, attn = model(src, tgt, src_lengths=src_lengths, return_attention=True)
                pad_attn_sum = attn[1, :, 8:].abs().sum().item()
                assert pad_attn_sum == 0.0, f"{name} attended to PAD tokens!"
                print(
                    f"PASS {name:22s} | grad_norm={grad_norm:8.2f} | pad_attn_sum={pad_attn_sum:.1e}"
                )
            else:
                print(f"PASS {name:22s} | grad_norm={grad_norm:8.2f} | (Vanilla RNN)")


def verify_end_to_end_pipeline():
    print("\n" + "=" * 88)
    print("[Test 3] End-to-End Offline Pipeline (Train -> Eval Greedy & Beam -> Visualize)")
    print("=" * 88)
    tmp_dir = Path(tempfile.mkdtemp(prefix="seq2seq_smoke_"))
    try:
        out_dir = tmp_dir / "results"
        ckpt_dir = tmp_dir / "checkpoints"
        fig_dir = out_dir / "figures"

        # 挑选 3 个代表性架构（M1 LSTM、M3 LSTM+Attn、M4 Transformer）各跑 2 轮极小模型冒烟
        for exp_name in ("m1_lstm", "m3_lstm_attn", "m4_transformer"):
            cfg = get_config(exp_name)
            cfg.output_dir = str(out_dir)
            cfg.checkpoint_dir = str(ckpt_dir)
            cfg.max_epochs = 2
            cfg.batch_size = 32
            cfg.num_workers = 0
            cfg.eval_bleu_every = 2  # 验证非 BLEU 轮次跳过早停计数与不覆写 checkpoint
            cfg.patience_evals = 2
            cfg.max_decode_len = 24
            # 缩小维度仅用于本地 CPU 极速跑通流程
            cfg.emb_dim = 32
            cfg.hid_dim = 32
            cfg.attn_dim = 32
            cfg.d_model = 32
            cfg.d_ff = 64
            cfg.n_heads = 2
            cfg.num_encoder_layers = 1
            cfg.num_decoder_layers = 1
            cfg.rnn_layers = 1

            summary = run_single_experiment(cfg, synthetic=True)
            assert summary["history"][0]["val_bleu4"] is None, "Epoch 1 should skip BLEU when eval_bleu_every=2"
            assert summary["history"][0]["no_improve_evals"] == 0, "Skipped epoch must not increment patience"
            assert summary["history"][1]["val_bleu4"] is not None, "Epoch 2 must evaluate BLEU"
            assert summary["best_epoch"] == 2

            evaluate_checkpoint(
                exp_name=exp_name,
                split="test",
                beam_size=1,
                output_dir=str(out_dir),
                checkpoint_dir=str(ckpt_dir),
                run_bertscore=False,  # 本地离线跳过 DeBERTa 下载
                synthetic=True,
                extract_attn_indices=[0, 1],
            )

        # 验证 M4 的验证集 Beam 调优 + 测试集 Beam 轨迹导出
        run_validation_beam_search_tuning(
            exp_name="m4_transformer",
            output_dir=str(out_dir),
            checkpoint_dir=str(ckpt_dir),
            synthetic=True,
        )
        evaluate_checkpoint(
            exp_name="m4_transformer",
            split="test",
            beam_size=3,
            length_penalty=0.6,
            output_dir=str(out_dir),
            checkpoint_dir=str(ckpt_dir),
            run_bertscore=False,
            synthetic=True,
            extract_beam_trace_idx=0,
        )

        # 验证全部 5 张图表 + Markdown 表格成功生成
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_fig1_convergence_and_efficiency(out_dir, fig_dir)
        plot_fig2_length_buckets(out_dir, fig_dir)
        plot_fig3_attention_heatmaps(out_dir, fig_dir)
        plot_fig4_gradient_diagnostics(out_dir, fig_dir)
        plot_fig5_ablations_and_beam(out_dir, fig_dir)
        export_markdown_tables(out_dir, fig_dir)

        expected_files = [
            "fig1_convergence_efficiency.png",
            "fig2_length_buckets.png",
            "fig3_attention_heatmaps.png",
            "fig4_gradient_diagnostics.png",
            "fig5_ablations_beam.png",
            "main_results_table.md",
            "case_study_table.md",
        ]
        for fname in expected_files:
            p = fig_dir / fname
            assert p.exists() and p.stat().st_size > 0, f"Missing or empty visualization output: {fname}"
        print("\n[Test 3] All 5 figures and 2 Markdown tables generated & verified!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    models = verify_parameter_alignment(vocab_size=8000)
    verify_forward_backward_and_masks(models)
    verify_end_to_end_pipeline()
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")
