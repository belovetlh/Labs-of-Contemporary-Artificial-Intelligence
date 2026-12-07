"""
train.py — 统一训练、实测计时基准 (--benchmark) 与验证集 Beam 调优 (--tune-beam) CLI 入口

使用示例（仅凭提交包内 code/ 即可独立复现）：
1. 实测 GPU 单轮与验证集解码计时基准：
   python code/train.py --benchmark
2. 训练单个模型：
   python code/train.py --exp m4_transformer
3. 按批次训练（P0 核心必达 / P1 扩展变体与消融）：
   python code/train.py --batch p0
   python code/train.py --batch p1
4. 仅在验证集上搜索最优 Beam Search 参数（零重训、零测试集泄露）：
   python code/train.py --tune-beam --exp m4_transformer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import torch

from config import ExperimentConfig, get_config, get_experiment_presets
from data import (
    load_multi30k_splits,
    make_synthetic_splits,
    get_fixed_train_eval_subset,
    build_tokenizer,
    create_dataloader,
)
from evaluate import evaluate_checkpoint
from models import build_model
from trainer import train_model, evaluate_greedy_bleu, evaluate_unsmoothed_nll
from utils import (
    set_seed,
    get_device,
    count_unique_parameters,
    Timer,
    save_json,
    ensure_dir,
)


def prepare_data_and_tokenizer(cfg: ExperimentConfig, synthetic: bool = False):
    """
    严格按防泄露协议加载数据与拟合分词器：
    1. 加载官方划分（绝不修改 train/validation/test）；
    2. 分词器仅在 train_pairs 上 fit 并冻结；
    3. 冻结后在 train 与 validation 上只读统计 OOV 与平均序列长度（绝不碰 test）。
    """
    splits = (
        make_synthetic_splits(seed=cfg.seed)
        if synthetic
        else load_multi30k_splits(cfg.dataset_name, cfg.src_lang, cfg.tgt_lang)
    )
    train_pairs = splits["train"]
    val_pairs = splits["validation"]

    bpe_vocab = 200 if synthetic else cfg.bpe_vocab_size
    word_min_freq = 1 if synthetic else cfg.word_min_freq

    tokenizer = build_tokenizer(
        tokenizer_type=cfg.tokenizer_type,
        train_pairs=train_pairs,
        bpe_vocab_size=bpe_vocab,
        word_min_freq=word_min_freq,
    )

    tokenizer_stats = {
        "tokenizer_type": cfg.tokenizer_type,
        "is_shared_vocab": tokenizer.is_shared_vocab,
        "train": tokenizer.compute_split_stats(train_pairs),
        "validation": tokenizer.compute_split_stats(val_pairs),
    }

    train_eval_pairs = get_fixed_train_eval_subset(
        train_pairs, size=cfg.train_eval_subset_size, seed=cfg.seed
    )

    train_loader = create_dataloader(
        train_pairs,
        tokenizer,
        batch_size=cfg.batch_size,
        shuffle=True,
        max_seq_len=cfg.max_seq_len,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )
    train_eval_loader = create_dataloader(
        train_eval_pairs,
        tokenizer,
        batch_size=cfg.batch_size,
        shuffle=False,
        max_seq_len=cfg.max_seq_len,
        num_workers=0,
    )
    val_loader = create_dataloader(
        val_pairs,
        tokenizer,
        batch_size=cfg.batch_size,
        shuffle=False,
        max_seq_len=cfg.max_seq_len,
        num_workers=0,
    )
    val_refs = [p[1] for p in val_pairs]

    return tokenizer, tokenizer_stats, train_loader, train_eval_loader, val_loader, val_refs


def run_benchmark(
    batch_size: int = 64,
    synthetic: bool = False,
    output_dir: str = "results",
) -> Dict[str, Any]:
    """
    §5.1 实测计时基准：在当前目标设备上实测
    1) M1 (Vanilla LSTM) 1 个完整 epoch 训练时间 + 1 次验证集批量解码时间；
    2) M4 (Handcrafted Transformer) 1 个完整 epoch 训练时间 + 1 次验证集批量解码时间。
    用于校准 Kaggle 算力预算与 eval_bleu_every 间隔，拒绝拍脑袋估时。
    """
    device = get_device()
    print(f"[Benchmark] Running empirical 1-epoch + val-decode benchmark on {device}...")
    results: Dict[str, Any] = {"device": str(device), "batch_size": batch_size, "models": {}}

    for name in ("m1_lstm", "m4_transformer"):
        cfg = get_config(name)
        cfg.batch_size = batch_size
        cfg.num_workers = 0 if synthetic else 2
        set_seed(cfg.seed)

        tokenizer, tok_stats, train_loader, _, val_loader, val_refs = prepare_data_and_tokenizer(
            cfg, synthetic=synthetic
        )
        model = build_model(cfg, tokenizer.src_vocab_size, tokenizer.tgt_vocab_size).to(device)
        pstats = count_unique_parameters(model)

        criterion = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=cfg.label_smoothing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

        model.train()
        with Timer(use_cuda=(device.type == "cuda")) as train_t:
            for batch in train_loader:
                src = batch["src"].to(device)
                tgt = batch["tgt"].to(device)
                src_lengths = batch["src_lengths"].to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(
                    src, tgt, src_lengths=src_lengths, teacher_forcing_ratio=cfg.teacher_forcing_ratio
                )
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

        with Timer(use_cuda=(device.type == "cuda")) as nll_t:
            evaluate_unsmoothed_nll(model, val_loader, device)

        _, _, dec_sec = evaluate_greedy_bleu(
            model, val_loader, tokenizer, val_refs, device, max_decode_len=cfg.max_decode_len
        )

        entry = {
            "total_unique_params": pstats["total_unique_params"],
            "steps_per_epoch": len(train_loader),
            "train_1epoch_sec": round(train_t.elapsed, 2),
            "val_nll_sec": round(nll_t.elapsed, 2),
            "val_greedy_decode_sec": round(dec_sec, 2),
            "est_35epochs_min": round((train_t.elapsed + nll_t.elapsed + dec_sec) * 35 / 60.0, 2),
        }
        results["models"][name] = entry
        print(
            f"  {name:16s} | train 1ep={entry['train_1epoch_sec']:6.2f}s | "
            f"val NLL={entry['val_nll_sec']:5.2f}s | val decode={entry['val_greedy_decode_sec']:5.2f}s | "
            f"est 35ep={entry['est_35epochs_min']:5.2f} min"
        )

    save_json(results, Path(output_dir) / "benchmark.json")
    return results


def run_validation_beam_search_tuning(
    exp_name: str,
    output_dir: str = "results",
    checkpoint_dir: str = "checkpoints",
    synthetic: bool = False,
) -> Dict[str, Any]:
    """
    严格仅在 validation 集上搜索最优 (beam_size, length_penalty)，
    零测试集泄露、零重训成本（复用同一份 best.pt 权重）。
    """
    grid = [
        (1, 0.0),
        (3, 0.6),
        (3, 0.8),
        (3, 1.0),
        (5, 0.6),
        (5, 0.8),
        (5, 1.0),
    ]
    rows = []
    best_row = None
    for k, alpha in grid:
        m = evaluate_checkpoint(
            exp_name=exp_name,
            split="validation",
            beam_size=k,
            length_penalty=alpha,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            run_bertscore=False,  # 验证集快速调参只需 BLEU-4 / ROUGE-L
            synthetic=synthetic,
            extract_attn_indices=None,
            extract_beam_trace_idx=None,
        )
        row = {
            "beam_size": k,
            "length_penalty": alpha,
            "val_bleu1": m["bleu1"],
            "val_bleu2": m["bleu2"],
            "val_bleu4": m["bleu4"],
            "val_rouge_l": m["rouge_l"],
            "decode_time_sec": m["decode_time_sec"],
            "decode_sentences_per_sec": m["decode_sentences_per_sec"],
        }
        rows.append(row)
        if best_row is None or row["val_bleu4"] > best_row["val_bleu4"]:
            best_row = row

    summary = {"exp_name": exp_name, "best_on_validation": best_row, "grid": rows}
    save_json(summary, Path(output_dir) / exp_name / "beam_val_grid.json")
    print(
        f"[BeamTune:{exp_name}] Best on validation: "
        f"beam_size={best_row['beam_size']}, alpha={best_row['length_penalty']}, "
        f"val_BLEU4={best_row['val_bleu4']:.2f}"
    )
    return summary


def run_single_experiment(cfg: ExperimentConfig, synthetic: bool = False) -> Dict[str, Any]:
    set_seed(cfg.seed)
    device = get_device()
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.checkpoint_dir)

    tokenizer, tokenizer_stats, train_loader, train_eval_loader, val_loader, val_refs = (
        prepare_data_and_tokenizer(cfg, synthetic=synthetic)
    )
    print(
        f"[Data:{cfg.exp_name}] tokenizer={cfg.tokenizer_type} | "
        f"vocab=({tokenizer.src_vocab_size}, {tokenizer.tgt_vocab_size}) | "
        f"val_avg_len=({tokenizer_stats['validation']['src_avg_len']}, "
        f"{tokenizer_stats['validation']['tgt_avg_len']}) | "
        f"val_OOV=({tokenizer_stats['validation']['src_oov_rate_pct']}%, "
        f"{tokenizer_stats['validation']['tgt_oov_rate_pct']}%)"
    )

    model = build_model(cfg, tokenizer.src_vocab_size, tokenizer.tgt_vocab_size)
    param_stats = count_unique_parameters(model)

    return train_model(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        val_loader=val_loader,
        val_refs=val_refs,
        tokenizer=tokenizer,
        device=device,
        param_stats=param_stats,
        tokenizer_stats=tokenizer_stats,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train Seq2Seq models on Multi30k (De -> En)")
    parser.add_argument("--exp", type=str, default=None, help="Single experiment preset name")
    parser.add_argument("--batch", type=str, default=None, choices=["p0", "p1", "all"], help="Run a batch of presets")
    parser.add_argument("--benchmark", action="store_true", help="Run 1-epoch + val-decode empirical timing benchmark")
    parser.add_argument("--tune-beam", action="store_true", help="Grid-search Beam Search on validation split only")
    parser.add_argument("--synthetic", action="store_true", help="Offline synthetic data mode for smoke testing")

    # 可选超参覆盖（验证集调参使用）
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--eval-bleu-every", type=int, default=None)
    parser.add_argument("--patience-evals", type=int, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--teacher-forcing", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.benchmark:
        run_benchmark(
            batch_size=args.batch_size or 64,
            synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
        return

    if args.tune_beam:
        if not args.exp:
            raise ValueError("--tune-beam requires --exp <exp_name>")
        run_validation_beam_search_tuning(
            exp_name=args.exp,
            output_dir=args.output_dir,
            checkpoint_dir=args.checkpoint_dir,
            synthetic=args.synthetic,
        )
        return

    exp_names: List[str] = []
    presets = get_experiment_presets()
    if args.exp:
        exp_names = [args.exp]
    elif args.batch == "p0":
        exp_names = [k for k, v in presets.items() if v.priority == "P0"]
    elif args.batch == "p1":
        exp_names = [k for k, v in presets.items() if v.priority == "P1"]
    elif args.batch == "all":
        exp_names = list(presets.keys())
    else:
        raise ValueError("Please specify --exp <name>, --batch p0|p1|all, --benchmark, or --tune-beam.")

    for name in exp_names:
        cfg = get_config(name)
        cfg.output_dir = args.output_dir
        cfg.checkpoint_dir = args.checkpoint_dir
        if args.lr is not None:
            cfg.lr = args.lr
        if args.dropout is not None:
            cfg.dropout = args.dropout
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size
        if args.max_epochs is not None:
            cfg.max_epochs = args.max_epochs
        if args.eval_bleu_every is not None:
            cfg.eval_bleu_every = args.eval_bleu_every
        if args.patience_evals is not None:
            cfg.patience_evals = args.patience_evals
        if args.label_smoothing is not None:
            cfg.label_smoothing = args.label_smoothing
        if args.teacher_forcing is not None:
            cfg.teacher_forcing_ratio = args.teacher_forcing
        if args.seed is not None:
            cfg.seed = args.seed
        if args.num_workers is not None:
            cfg.num_workers = args.num_workers
        elif args.synthetic:
            cfg.num_workers = 0

        run_single_experiment(cfg, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
