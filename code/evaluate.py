"""
evaluate.py — 统一测试/验证评估脚本（BLEU-1/2/4, SacreBLEU, ROUGE-L, DeBERTa-large BERTScore, 句长分桶）

严格遵守防泄露协议：
- 验证集调优解码参数（如 Beam Search 的 beam_size / alpha）时，传 --split validation；
- 测试集仅在所有模型与超参定型后，传 --split test 执行一次性统一最终评估；
- BERTScore 严格执行指导文件第 6 页指定代码：
    model_type="microsoft/deberta-large-mnli", lang="en", 默认参数，返回 Average F1。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np
import torch

from config import ExperimentConfig
from data import (
    load_multi30k_splits,
    make_synthetic_splits,
    load_tokenizer,
    create_dataloader,
    WordLevelTokenizer,
)
from decoding import decode_batch, beam_search_decode_single
from models import build_model
from trainer import compute_corpus_bleu_scores
from utils import get_device, set_seed, Timer, save_json, load_json


def compute_sacrebleu(cands: List[str], refs: List[str]) -> float:
    try:
        import sacrebleu
        return round(float(sacrebleu.corpus_bleu(cands, [refs]).score), 2)
    except ImportError:
        return -1.0


def compute_rouge_l(cands: List[str], refs: List[str]) -> float:
    """使用 rouge-score 计算平均 ROUGE-L F1（0~100 分制）。"""
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        f1s = [scorer.score(r, c)["rougeL"].fmeasure for c, r in zip(cands, refs)]
        return round(float(np.mean(f1s)) * 100.0, 2)
    except ImportError:
        # 极简离线 LCS 兜底（仅用于未安装 rouge-score 的本地冒烟环境）
        def lcs_len(a: List[str], b: List[str]) -> int:
            dp = [0] * (len(b) + 1)
            for x in a:
                prev = 0
                for j, y in enumerate(b, 1):
                    tmp = dp[j]
                    dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
                    prev = tmp
            return dp[-1]

        f1s = []
        for c, r in zip(cands, refs):
            ct, rt = c.lower().split(), r.lower().split()
            if not ct or not rt:
                f1s.append(0.0)
                continue
            l = lcs_len(ct, rt)
            p, rec = l / len(ct), l / len(rt)
            f1s.append((2 * p * rec / (p + rec)) if (p + rec) > 0 else 0.0)
        return round(float(np.mean(f1s)) * 100.0, 2)


def compute_bertscore_deberta(cands: List[str], refs: List[str]) -> Dict[str, float]:
    """
    严格按照指导文件第 6 页指定配置计算 BERTScore：
    - backbone: microsoft/deberta-large-mnli
    - lang: "en"
    - 使用默认参数，核心返回值为 Average F1
    注：兼容新版 transformers/tokenizers 中 deberta-large-mnli 的 model_max_length=1e30
    在 enable_truncation 时触发 OverflowError 的上游兼容性问题，钳制为模型原生上限 512
    （Multi30k 句长远小于 512，不影响任何 token 切分与分数结果）。
    """
    from bert_score import BERTScorer

    scorer = BERTScorer(
        model_type="microsoft/deberta-large-mnli",
        lang="en",
    )
    tok = getattr(scorer, "_tokenizer", None)
    if tok is not None and getattr(tok, "model_max_length", 512) > 100000:
        tok.model_max_length = 512

    P, R, F1 = scorer.score(cands, refs, verbose=True)
    return {
        "bertscore_precision": round(float(P.mean().item()), 4),
        "bertscore_recall": round(float(R.mean().item()), 4),
        "bertscore_f1": round(float(F1.mean().item()), 4),
    }


def compute_length_bucket_metrics(
    src_texts: List[str],
    cands: List[str],
    refs: List[str],
) -> List[Dict[str, Any]]:
    """
    按德语源句词数分桶计算 BLEU-4，并显式记录每桶样本数 N（图 2 数据源）。
    """
    buckets = [
        ("<=8", 0, 8),
        ("9-12", 9, 12),
        ("13-16", 13, 16),
        (">=17", 17, 10**9),
    ]
    src_word_lens = [len(WordLevelTokenizer.tokenize_text(s)) for s in src_texts]
    results = []
    for label, lo, hi in buckets:
        idxs = [i for i, l in enumerate(src_word_lens) if lo <= l <= hi]
        if not idxs:
            results.append({"bucket": label, "count": 0, "bleu4": 0.0})
            continue
        b_cands = [cands[i] for i in idxs]
        b_refs = [refs[i] for i in idxs]
        bleu = compute_corpus_bleu_scores(b_cands, b_refs)
        results.append({
            "bucket": label,
            "count": len(idxs),
            "bleu1": bleu["bleu1"],
            "bleu2": bleu["bleu2"],
            "bleu4": bleu["bleu4"],
        })
    return results


def evaluate_checkpoint(
    exp_name: str,
    split: str = "test",
    beam_size: int = 1,
    length_penalty: float = 0.6,
    output_dir: str = "results",
    checkpoint_dir: str = "checkpoints",
    run_bertscore: bool = True,
    synthetic: bool = False,
    extract_attn_indices: List[int] | None = None,
    extract_beam_trace_idx: int | None = None,
) -> Dict[str, Any]:
    """加载指定实验的最佳 Checkpoint，并在 validation 或 test 上完成统一评估与产物保存。"""
    device = get_device()
    exp_dir = Path(output_dir) / exp_name
    ckpt_path = Path(checkpoint_dir) / exp_name / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ExperimentConfig(**payload["config"])
    set_seed(cfg.seed)

    # 加载冻结的训练期分词器
    tok_path = exp_dir / payload["tokenizer_file"]
    tokenizer = load_tokenizer(cfg.tokenizer_type, tok_path)

    # 加载官方数据集划分
    splits = make_synthetic_splits(seed=cfg.seed) if synthetic else load_multi30k_splits(
        cfg.dataset_name, cfg.src_lang, cfg.tgt_lang
    )
    pairs = splits[split]
    src_texts = [p[0] for p in pairs]
    ref_texts = [p[1] for p in pairs]

    loader = create_dataloader(
        pairs,
        tokenizer,
        batch_size=cfg.batch_size,
        shuffle=False,
        max_seq_len=cfg.max_seq_len,
        num_workers=0,
    )

    model = build_model(cfg, tokenizer.src_vocab_size, tokenizer.tgt_vocab_size).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    # 1. 解码生成全部译文并精确计时
    cands: List[str] = []
    with Timer(use_cuda=(device.type == "cuda")) as dec_timer:
        for batch in loader:
            src = batch["src"].to(device)
            src_lengths = batch["src_lengths"].to(device)
            pred_ids, _ = decode_batch(
                model,
                src,
                src_lengths=src_lengths,
                beam_size=beam_size,
                length_penalty=length_penalty,
                max_len=cfg.max_decode_len,
                return_attention=False,
            )
            for seq in pred_ids:
                cands.append(tokenizer.decode_tgt(seq, skip_special=True))

    decode_sec = dec_timer.elapsed
    throughput = len(cands) / max(1e-6, decode_sec)

    # 2. 计算 BLEU-1 / BLEU-2 / BLEU-4 / SacreBLEU / ROUGE-L
    bleu_scores = compute_corpus_bleu_scores(cands, ref_texts)
    sacrebleu_score = compute_sacrebleu(cands, ref_texts)
    rouge_l = compute_rouge_l(cands, ref_texts)
    length_buckets = compute_length_bucket_metrics(src_texts, cands, ref_texts)

    # 3. 计算官方指定 DeBERTa-large BERTScore
    bert_metrics = (
        compute_bertscore_deberta(cands, ref_texts)
        if run_bertscore
        else {"bertscore_precision": None, "bertscore_recall": None, "bertscore_f1": None}
    )

    tag = f"{split}_greedy" if beam_size <= 1 else f"{split}_beam{beam_size}_a{length_penalty}"
    metrics = {
        "exp_name": exp_name,
        "split": split,
        "decoding": "greedy" if beam_size <= 1 else f"beam(k={beam_size}, alpha={length_penalty})",
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "num_samples": len(cands),
        "best_epoch": payload["epoch"],
        "best_val_bleu4": payload["best_val_bleu4"],
        "param_stats": payload["param_stats"],
        "decode_time_sec": round(decode_sec, 3),
        "decode_sentences_per_sec": round(throughput, 2),
        "bleu1": bleu_scores["bleu1"],
        "bleu2": bleu_scores["bleu2"],
        "bleu4": bleu_scores["bleu4"],
        "sacrebleu": sacrebleu_score,
        "rouge_l": rouge_l,
        **bert_metrics,
        "length_buckets": length_buckets,
    }
    save_json(metrics, exp_dir / f"metrics_{tag}.json")

    # 保存逐句预测结果，供离线 Case Study 与跨模型对齐分析
    pred_records = [
        {
            "idx": i,
            "src": src_texts[i],
            "ref": ref_texts[i],
            "pred": cands[i],
            "src_word_len": len(WordLevelTokenizer.tokenize_text(src_texts[i])),
        }
        for i in range(len(cands))
    ]
    save_json(pred_records, exp_dir / f"predictions_{tag}.json")

    # 4. 可选：导出指定例句的注意力对齐权重（供图 3 热力图）
    if extract_attn_indices and beam_size <= 1:
        attn_exports = []
        for idx in extract_attn_indices:
            if not (0 <= idx < len(pairs)):
                continue
            s_ids = tokenizer.encode_src(src_texts[idx], add_special=True)[: cfg.max_seq_len]
            src_t = torch.tensor([s_ids], dtype=torch.long, device=device)
            len_t = torch.tensor([len(s_ids)], dtype=torch.long, device=device)
            p_ids, attn_maps = decode_batch(
                model, src_t, len_t, beam_size=1, max_len=cfg.max_decode_len, return_attention=True
            )
            if attn_maps is not None:
                pred_toks = tokenizer.ids_to_tokens_tgt(p_ids[0] + [2])  # 含 EOS 步
                src_toks = tokenizer.ids_to_tokens_src(s_ids)
                mat = attn_maps[0]
                attn_exports.append({
                    "idx": idx,
                    "src_text": src_texts[idx],
                    "ref_text": ref_texts[idx],
                    "pred_text": tokenizer.decode_tgt(p_ids[0], skip_special=True),
                    "src_tokens": src_toks[: mat.shape[1]],
                    "pred_tokens": pred_toks[: mat.shape[0]],
                    "attention": np.round(mat, 4).tolist(),
                })
        if attn_exports:
            save_json(attn_exports, exp_dir / f"attention_examples_{split}.json")

    # 5. 可选：导出单句 Beam Search 候选路径轨迹（供图 5 可视化）
    if extract_beam_trace_idx is not None and beam_size > 1 and 0 <= extract_beam_trace_idx < len(pairs):
        idx = extract_beam_trace_idx
        s_ids = tokenizer.encode_src(src_texts[idx], add_special=True)[: cfg.max_seq_len]
        src_t = torch.tensor([s_ids], dtype=torch.long, device=device)
        len_t = torch.tensor([len(s_ids)], dtype=torch.long, device=device)
        best_ids, trace = beam_search_decode_single(
            model, src_t, len_t, beam_size=beam_size, length_penalty=length_penalty,
            max_len=cfg.max_decode_len, return_trace=True
        )
        # 同步附带该句 Greedy 解码输出，直观展示 Beam 如何纠正 Greedy 短视
        greedy_ids, _ = decode_batch(model, src_t, len_t, beam_size=1, max_len=cfg.max_decode_len)
        for step_item in (trace or []):
            for b in step_item["beams"]:
                b["text"] = tokenizer.decode_tgt(b["tokens"], skip_special=True)
        save_json(
            {
                "idx": idx,
                "src_text": src_texts[idx],
                "ref_text": ref_texts[idx],
                "greedy_text": tokenizer.decode_tgt(greedy_ids[0], skip_special=True),
                "beam_text": tokenizer.decode_tgt(best_ids, skip_special=True),
                "beam_size": beam_size,
                "length_penalty": length_penalty,
                "trace": trace,
            },
            exp_dir / f"beam_trace_{tag}_idx{idx}.json",
        )

    print(
        f"[Eval:{tag}] {exp_name:22s} | BLEU-1={metrics['bleu1']:5.2f} | "
        f"BLEU-2={metrics['bleu2']:5.2f} | BLEU-4={metrics['bleu4']:5.2f} | "
        f"ROUGE-L={metrics['rouge_l']:5.2f} | BERTScore-F1={metrics['bertscore_f1']} | "
        f"{throughput:.1f} sent/s"
    )
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained Seq2Seq checkpoint")
    parser.add_argument("--exp", type=str, required=True, help="Experiment name (e.g., m4_transformer)")
    parser.add_argument("--split", type=str, default="test", choices=["validation", "test"])
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--skip-bertscore", action="store_true", help="Skip DeBERTa BERTScore (fast val tuning)")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic data for smoke test")
    parser.add_argument("--attn-indices", type=int, nargs="*", default=[0, 12, 25, 42, 77])
    parser.add_argument("--beam-trace-idx", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(
        exp_name=args.exp,
        split=args.split,
        beam_size=args.beam_size,
        length_penalty=args.length_penalty,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        run_bertscore=not args.skip_bertscore,
        synthetic=args.synthetic,
        extract_attn_indices=args.attn_indices,
        extract_beam_trace_idx=args.beam_trace_idx,
    )
