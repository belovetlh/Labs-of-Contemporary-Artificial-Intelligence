"""
trainer.py — 统一训练引擎、同口径未平滑 NLL 评估、按次早停与源输入 Embedding 梯度诊断

严格落实实验规划中的 4 条核心工程规范：
1. 训练损失 (train_opt_loss) 可含 Label Smoothing / Dropout / Teacher Forcing<1；
   但用于衡量过拟合差距的 train_eval_nll_loss（固定训练子集）与 val_nll_loss / val_ppl
   均在 eval() 模式下使用真实目标前缀与严格未平滑标准 NLL (label_smoothing=0.0)，按非 PAD token 平均；
2. 早停 (Early Stopping) 与最佳 Checkpoint 保存严格按“实际执行 Val BLEU-4 的次数”计数，
   非 BLEU 评估轮次跳过早停计数且不覆盖最佳权重；
3. 记录梯度裁剪前的每轮全局梯度 L2 范数 (grad_norm_mean / max)；
4. 提供统一口径的源输入 Embedding 梯度范数诊断函数 measure_source_embedding_gradients：
   在 eval 模式下关闭 cuDNN RNN 限制，对同一批句子与同一未平滑 NLL 损失计算 ||dL/de_i||_2（排除 PAD）。
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import ExperimentConfig, PAD_ID, BOS_ID, EOS_ID
from data import BaseSeq2SeqTokenizer
from decoding import greedy_decode_batch
from models import is_transformer_model
from utils import Timer, save_json, ensure_dir


# 统一 BLEU 分词正则（验证与测试阶段严格同口径）
_BLEU_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def bleu_tokenize(text: str) -> List[str]:
    return _BLEU_TOKEN_RE.findall(text.strip())


def compute_corpus_bleu_scores(
    cands: List[str],
    refs: List[str],
) -> Dict[str, float]:
    """
    计算语料级 BLEU-1, BLEU-2, BLEU-4（0~100 分制）。
    同时优先使用 nltk.translate.bleu_score.corpus_bleu；若本地离线未装 nltk 则自动退化为内置精确实现。
    """
    hyp_toks = [bleu_tokenize(c) for c in cands]
    ref_toks = [[bleu_tokenize(r)] for r in refs]

    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

        smooth = SmoothingFunction().method1
        b1 = corpus_bleu(ref_toks, hyp_toks, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=smooth)
        b2 = corpus_bleu(ref_toks, hyp_toks, weights=(0.5, 0.5, 0.0, 0.0), smoothing_function=smooth)
        b4 = corpus_bleu(ref_toks, hyp_toks, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
        return {
            "bleu1": round(b1 * 100.0, 2),
            "bleu2": round(b2 * 100.0, 2),
            "bleu4": round(b4 * 100.0, 2),
        }
    except ImportError:
        # 轻量纯 Python 兜底（仅用于极简无 nltk 冒烟环境）
        from collections import Counter

        def _ngram_bleu(max_n: int) -> float:
            precisions = []
            hyp_len = sum(len(h) for h in hyp_toks)
            ref_len = sum(len(r[0]) for r in ref_toks)
            if hyp_len == 0:
                return 0.0
            for n in range(1, max_n + 1):
                clipped, total = 0, 0
                for h, r_list in zip(hyp_toks, ref_toks):
                    r = r_list[0]
                    h_ng = Counter(tuple(h[i : i + n]) for i in range(max(0, len(h) - n + 1)))
                    r_ng = Counter(tuple(r[i : i + n]) for i in range(max(0, len(r) - n + 1)))
                    total += sum(h_ng.values())
                    for k, v in h_ng.items():
                        clipped += min(v, r_ng.get(k, 0))
                precisions.append((clipped + 1e-9) / (total + 1e-9))
            bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(1, hyp_len))
            return bp * math.exp(sum(math.log(p) for p in precisions) / max_n)

        return {
            "bleu1": round(_ngram_bleu(1) * 100.0, 2),
            "bleu2": round(_ngram_bleu(2) * 100.0, 2),
            "bleu4": round(_ngram_bleu(4) * 100.0, 2),
        }


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: ExperimentConfig,
    steps_per_epoch: int,
):
    """构建 AdamW 优化器与学习率调度器（Transformer 默认 Linear Warmup + Cosine Decay）。"""
    is_tf = is_transformer_model(model)
    betas = (0.9, 0.98) if is_tf else (0.9, 0.999)
    eps = 1e-9 if is_tf else 1e-8

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        betas=betas,
        eps=eps,
        weight_decay=cfg.weight_decay,
    )

    total_steps = max(1, cfg.max_epochs * steps_per_epoch)
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    if cfg.scheduler == "warmup_cosine":
        def lr_lambda(current_step: int) -> float:
            if warmup_steps > 0 and current_step < warmup_steps:
                return float(current_step + 1) / float(warmup_steps)
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        step_per_batch = True
    elif cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=cfg.lr * 0.02
        )
        step_per_batch = True
    elif cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
        )
        step_per_batch = False
    else:
        raise ValueError(f"Unsupported scheduler: {cfg.scheduler}")

    return optimizer, scheduler, step_per_batch


@torch.no_grad()
def evaluate_unsmoothed_nll(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """
    严格统一口径的未平滑 NLL 评估：
    - model.eval() 模式（关闭 Dropout）
    - 真实目标前缀（100% Teacher Forcing）
    - label_smoothing=0.0，严格按非 PAD token 总数加权平均
    返回: (avg_nll_loss, perplexity)
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        src_lengths = batch["src_lengths"].to(device)

        logits = model(src, tgt, src_lengths=src_lengths, teacher_forcing_ratio=1.0)
        targets = tgt[:, 1:].contiguous()
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        total_loss += float(loss.item())
        total_tokens += int((targets != PAD_ID).sum().item())

    avg_nll = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_nll, 20.0))
    return avg_nll, ppl


@torch.no_grad()
def evaluate_greedy_bleu(
    model: nn.Module,
    dataloader: DataLoader,
    tokenizer: BaseSeq2SeqTokenizer,
    raw_refs: List[str],
    device: torch.device,
    max_decode_len: int = 64,
) -> Tuple[Dict[str, float], List[str], float]:
    """在验证集上批量贪婪解码并计算 BLEU-1/2/4，同步返回解码耗时（秒）。"""
    model.eval()
    preds_text: List[str] = []

    with Timer(use_cuda=(device.type == "cuda")) as t:
        for batch in dataloader:
            src = batch["src"].to(device)
            src_lengths = batch["src_lengths"].to(device)
            pred_ids, _ = greedy_decode_batch(
                model, src, src_lengths=src_lengths, max_len=max_decode_len
            )
            for seq in pred_ids:
                preds_text.append(tokenizer.decode_tgt(seq, skip_special=True))

    scores = compute_corpus_bleu_scores(preds_text, raw_refs)
    return scores, preds_text, t.elapsed


def measure_source_embedding_gradients(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int = 4,
    num_rel_bins: int = 10,
) -> Dict[str, Any]:
    """
    图 4 统一梯度诊断测量函数（避免双向 Vanilla RNN 测错对象）：
    - 在 model.eval() + 关闭 cuDNN（允许 RNN 在 eval 模式下反向传播且彻底关闭 Dropout）下，
    - 使用同一批句子、真实目标前缀（100% TF）与严格未平滑标准 NLL 损失，
    - 计算损失对每个源位置输入 Embedding 向量 e_i 的梯度 L2 范数 ||dL/de_i||_2，
    - 严格排除 PAD（以及首尾 BOS/EOS，仅统计真实内容源词位置，并在 metadata 中明示），
      归一化到相对源句位置 [0, 1] 聚合为 num_rel_bins 个分桶。
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="mean")

    bin_values: List[List[float]] = [[] for _ in range(num_rel_bins)]
    bin_normed_values: List[List[float]] = [[] for _ in range(num_rel_bins)]
    sample_count = 0

    with torch.backends.cudnn.flags(enabled=False):
        for b_idx, batch in enumerate(dataloader):
            if b_idx >= max_batches:
                break
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            src_lengths = batch["src_lengths"].to(device)

            model.zero_grad(set_to_none=True)
            logits = model(
                src,
                tgt,
                src_lengths=src_lengths,
                teacher_forcing_ratio=1.0,
                retain_src_emb_grad=True,
            )
            targets = tgt[:, 1:].contiguous()
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()

            emb = model._last_src_emb if is_transformer_model(model) else model.encoder._last_src_emb
            assert emb is not None and emb.grad is not None
            # [B, S]
            grad_norms = emb.grad.detach().norm(dim=-1).cpu().numpy()
            src_np = src.detach().cpu().numpy()
            lens_np = src_lengths.detach().cpu().numpy()

            for i in range(src.size(0)):
                valid_len = int(lens_np[i])
                # 排除首部 BOS 与尾部 EOS（只保留真实内容源词）；若极短句则保留全部非 PAD
                content_indices = [
                    pos for pos in range(valid_len)
                    if src_np[i, pos] not in (PAD_ID, BOS_ID, EOS_ID)
                ]
                if len(content_indices) < 2:
                    continue
                sample_count += 1
                norms = np.array([grad_norms[i, pos] for pos in content_indices], dtype=np.float64)
                mean_norm = float(norms.mean()) + 1e-12
                L = len(content_indices)
                for rank, val in enumerate(norms):
                    rel_pos = rank / float(L - 1)  # 0.0 (句首) -> 1.0 (句尾)
                    bin_id = min(num_rel_bins - 1, int(rel_pos * num_rel_bins))
                    bin_values[bin_id].append(float(val))
                    bin_normed_values[bin_id].append(float(val / mean_norm))

    model.zero_grad(set_to_none=True)

    return {
        "measurement": "L2 norm of d(Unsmoothed_NLL)/d(src_input_embedding_e_i), excluding PAD/BOS/EOS",
        "num_samples": sample_count,
        "num_rel_bins": num_rel_bins,
        "rel_bin_centers": [round((i + 0.5) / num_rel_bins, 2) for i in range(num_rel_bins)],
        "raw_grad_norm_mean": [
            round(float(np.mean(vals)), 6) if vals else 0.0 for vals in bin_values
        ],
        "relative_grad_norm_mean": [
            round(float(np.mean(vals)), 4) if vals else 0.0 for vals in bin_normed_values
        ],
    }


def train_model(
    model: nn.Module,
    cfg: ExperimentConfig,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    val_refs: List[str],
    tokenizer: BaseSeq2SeqTokenizer,
    device: torch.device,
    param_stats: Dict[str, Any],
    tokenizer_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """
    完整统一训练主循环：
    - 按 epoch 记录 train_opt_loss、train_eval_nll_loss、val_nll_loss、val_ppl、val_bleu4、
      epoch_time_sec、grad_norm_mean/max；
    - 早停严格按“实际执行 Val BLEU-4 的连续未改善次数”计数；
    - 保存验证集最佳模型权重到 checkpoints/<exp_name>/best.pt（不含在提交包中），
      保存完整训练历史到 results/<exp_name>/history.json。
    """
    model = model.to(device)
    train_criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID,
        label_smoothing=cfg.label_smoothing,
        reduction="sum",
    )
    optimizer, scheduler, step_per_batch = build_optimizer_and_scheduler(
        model, cfg, steps_per_epoch=len(train_loader)
    )

    exp_out_dir = ensure_dir(Path(cfg.output_dir) / cfg.exp_name)
    ckpt_dir = ensure_dir(Path(cfg.checkpoint_dir) / cfg.exp_name)
    best_ckpt_path = ckpt_dir / "best.pt"

    # 持久化冻结后的分词器，供 evaluate.py 完全一致复现
    tok_filename = "tokenizer_bpe.json" if cfg.tokenizer_type == "bpe" else "tokenizer_word.json"
    tokenizer.save(exp_out_dir / tok_filename)

    history: List[Dict[str, Any]] = []
    best_val_bleu4 = -1.0
    best_epoch = 0
    no_improve_evals = 0
    total_train_time = 0.0

    print(
        f"\n[Train] Start '{cfg.exp_name}' on {device} | "
        f"params={param_stats['total_unique_params']:,d} ({param_stats['total_m']:.4f}M) | "
        f"lr={cfg.lr}, ls={cfg.label_smoothing}, eval_bleu_every={cfg.eval_bleu_every}, "
        f"patience_evals={cfg.patience_evals}"
    )

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        opt_loss_sum = 0.0
        opt_tokens = 0
        grad_norms: List[float] = []

        with Timer(use_cuda=(device.type == "cuda")) as epoch_timer:
            for batch in train_loader:
                src = batch["src"].to(device)
                tgt = batch["tgt"].to(device)
                src_lengths = batch["src_lengths"].to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(
                    src,
                    tgt,
                    src_lengths=src_lengths,
                    teacher_forcing_ratio=cfg.teacher_forcing_ratio,
                )
                targets = tgt[:, 1:].contiguous()
                non_pad = int((targets != PAD_ID).sum().item())
                loss_sum = train_criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                loss = loss_sum / max(1, non_pad)
                loss.backward()

                # 记录裁剪前的全局梯度 L2 范数
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
                grad_norms.append(gnorm)
                optimizer.step()

                if step_per_batch:
                    scheduler.step()

                opt_loss_sum += float(loss_sum.item())
                opt_tokens += non_pad

        epoch_time = epoch_timer.elapsed
        total_train_time += epoch_time
        train_opt_loss = opt_loss_sum / max(1, opt_tokens)

        # 同口径评估：固定训练子集 vs 验证集（均在 eval 模式 + 未平滑 NLL）
        train_eval_nll, train_eval_ppl = evaluate_unsmoothed_nll(model, train_eval_loader, device)
        val_nll, val_ppl = evaluate_unsmoothed_nll(model, val_loader, device)

        if not step_per_batch:
            scheduler.step(val_nll)

        # 仅在实际 BLEU 评估轮次计算 Val BLEU-4、更新最佳权重并推进早停计数
        should_eval_bleu = (epoch % cfg.eval_bleu_every == 0) or (epoch == cfg.max_epochs)
        val_bleu4: Optional[float] = None
        val_decode_time: Optional[float] = None
        is_best = False

        if should_eval_bleu:
            bleu_dict, _, dec_sec = evaluate_greedy_bleu(
                model, val_loader, tokenizer, val_refs, device, max_decode_len=cfg.max_decode_len
            )
            val_bleu4 = bleu_dict["bleu4"]
            val_decode_time = round(dec_sec, 3)

            if val_bleu4 > best_val_bleu4:
                best_val_bleu4 = val_bleu4
                best_epoch = epoch
                no_improve_evals = 0
                is_best = True
                torch.save(
                    {
                        "exp_name": cfg.exp_name,
                        "config": cfg.to_dict(),
                        "epoch": epoch,
                        "best_val_bleu4": best_val_bleu4,
                        "val_nll_loss": val_nll,
                        "param_stats": param_stats,
                        "tokenizer_file": tok_filename,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            else:
                no_improve_evals += 1

        current_lr = optimizer.param_groups[0]["lr"]
        record = {
            "epoch": epoch,
            "epoch_time_sec": round(epoch_time, 3),
            "lr": current_lr,
            "train_opt_loss": round(train_opt_loss, 5),
            "train_eval_nll_loss": round(train_eval_nll, 5),
            "train_eval_ppl": round(train_eval_ppl, 3),
            "val_nll_loss": round(val_nll, 5),
            "val_ppl": round(val_ppl, 3),
            "val_bleu4": val_bleu4,
            "val_decode_time_sec": val_decode_time,
            "grad_norm_mean": round(float(np.mean(grad_norms)), 4),
            "grad_norm_max": round(float(np.max(grad_norms)), 4),
            "no_improve_evals": no_improve_evals,
            "is_best": is_best,
        }
        history.append(record)

        bleu_str = f"{val_bleu4:6.2f}" if val_bleu4 is not None else "  skip"
        star = " *" if is_best else ""
        print(
            f"Ep {epoch:02d}/{cfg.max_epochs:02d} | {epoch_time:5.1f}s | "
            f"tr_opt={train_opt_loss:.4f} | tr_nll={train_eval_nll:.4f} | "
            f"val_nll={val_nll:.4f} (ppl={val_ppl:5.2f}) | val_BLEU4={bleu_str} | "
            f"gnorm={record['grad_norm_mean']:.2f}{star}"
        )

        if should_eval_bleu and no_improve_evals >= cfg.patience_evals:
            print(
                f"[EarlyStop] Triggered at epoch {epoch} "
                f"({no_improve_evals} consecutive BLEU evaluations without improvement; "
                f"best epoch={best_epoch}, best val BLEU-4={best_val_bleu4:.2f})"
            )
            break

    # 载入最佳权重并在固定验证子集上测量源输入 Embedding 梯度范数（供图 4 对比）
    best_payload = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"])
    grad_diag = measure_source_embedding_gradients(model, val_loader, device, max_batches=4)

    summary = {
        "exp_name": cfg.exp_name,
        "description": cfg.description,
        "priority": cfg.priority,
        "config": cfg.to_dict(),
        "param_stats": param_stats,
        "tokenizer_stats": tokenizer_stats,
        "best_epoch": best_epoch,
        "best_val_bleu4": best_val_bleu4,
        "epochs_ran": len(history),
        "avg_epoch_time_sec": round(total_train_time / max(1, len(history)), 3),
        "total_train_time_sec": round(total_train_time, 2),
        "history": history,
        "source_embedding_grad_diag": grad_diag,
    }
    save_json(summary, exp_out_dir / "history.json")
    return summary
