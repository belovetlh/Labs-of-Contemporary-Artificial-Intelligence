"""
decoding.py — 批量自回归解码引擎（Batched Greedy Search & Beam Search + 轨迹/注意力导出）

核心功能：
1. greedy_decode_batch：支持 RNN 系列与 Transformer 系列的批量贪婪解码（早停至全 batch 生成 EOS），
   可选返回注意力对齐矩阵（M3 Bahdanau Attention 或 M4/M5 最后一层多头平均 Cross-Attention）；
2. beam_search_decode_batch：带 Google NMT 长度惩罚 ((5 + |Y|) / 6)^alpha 的集束搜索，
   同一份 Checkpoint 直接支持 Greedy vs Beam 严格单变量对照；
3. beam_search_trace_single：单句 Beam Search 详细轨迹记录，用于图 5 候选路径可视化。
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import PAD_ID, BOS_ID, EOS_ID
from models import is_transformer_model


def _length_penalty(length: int, alpha: float) -> float:
    """Google NMT 长度惩罚因子：((5 + |Y|) / 6)^alpha。"""
    if alpha <= 0.0:
        return 1.0
    return ((5.0 + float(length)) / 6.0) ** alpha


def _trim_to_eos(seq: List[int]) -> List[int]:
    """截断至首个 EOS（不含开头 BOS 与结尾 EOS/PAD）。"""
    out = []
    for tok in seq:
        if tok == EOS_ID:
            break
        if tok not in (PAD_ID, BOS_ID):
            out.append(int(tok))
    return out


@torch.no_grad()
def greedy_decode_batch(
    model: nn.Module,
    src: torch.Tensor,
    src_lengths: Optional[torch.Tensor] = None,
    max_len: int = 64,
    return_attention: bool = False,
) -> Tuple[List[List[int]], Optional[List[np.ndarray]]]:
    """
    批量贪婪解码（统一支持 RNN / RNN+Attention / Transformer / Modern Transformer）。
    返回:
        pred_ids: 长度为 B 的列表，每项为不含 BOS/EOS 的生成 token ID 列表；
        attn_maps: 若 return_attention=True 且模型支持注意力，返回长度为 B 的数组列表，
                   每项形状 [T_gen, S_valid]（对应每个生成词对每个非 PAD 源词的注意力分布）。
    """
    model.eval()
    device = src.device
    B, S = src.shape

    if is_transformer_model(model):
        memory, src_mask = model.encode(src, src_lengths=src_lengths)
        ys = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            logits = model.decode(ys, memory, src_mask, return_attention=False)
            next_tok = logits[:, -1, :].argmax(dim=-1)  # [B]
            next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == EOS_ID)
            if finished.all():
                break

        pred_ids = [_trim_to_eos(ys[i, 1:].tolist()) for i in range(B)]

        attn_maps = None
        if return_attention:
            # 用完整生成前缀再前向一次，一次性提取最后一层 Cross-Attention（对所有 head 取平均）
            _, cross_attn = model.decode(ys[:, :-1], memory, src_mask, return_attention=True)
            # cross_attn: [B, n_heads, T_gen, S] -> 平均多头 -> [B, T_gen, S]
            avg_attn = cross_attn.mean(dim=1).cpu().numpy()
            attn_maps = []
            for i in range(B):
                s_len = int(src_lengths[i].item()) if src_lengths is not None else int((src[i] != PAD_ID).sum().item())
                t_len = max(1, len(pred_ids[i]) + 1)  # 包含结束步
                t_len = min(t_len, avg_attn.shape[1])
                attn_maps.append(avg_attn[i, :t_len, :s_len])
        return pred_ids, attn_maps

    else:
        # RNN / RNN+Attention 批量逐步解码
        enc_memory, state, src_valid_mask = model.encode(src, src_lengths=src_lengths)
        input_token = torch.full((B,), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        generated: List[torch.Tensor] = []
        attn_steps: List[torch.Tensor] = []

        for _ in range(max_len):
            logits, state, attn_w = model.decode_step(
                input_token, state, enc_memory, src_valid_mask
            )
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
            generated.append(next_tok)
            if return_attention and attn_w is not None:
                attn_steps.append(attn_w.detach().cpu())

            input_token = next_tok
            finished = finished | (next_tok == EOS_ID)
            if finished.all():
                break

        gen_tensor = torch.stack(generated, dim=1)  # [B, steps]
        pred_ids = [_trim_to_eos(gen_tensor[i].tolist()) for i in range(B)]

        attn_maps = None
        if return_attention and len(attn_steps) > 0:
            # [B, steps, S]
            stacked = torch.stack(attn_steps, dim=1).numpy()
            attn_maps = []
            for i in range(B):
                s_len = int(src_lengths[i].item()) if src_lengths is not None else int((src[i] != PAD_ID).sum().item())
                t_len = min(max(1, len(pred_ids[i]) + 1), stacked.shape[1])
                attn_maps.append(stacked[i, :t_len, :s_len])
        return pred_ids, attn_maps


def _select_rnn_state(state, indices: torch.Tensor):
    """按 beam 索引重排 RNN 隐藏状态（支持 LSTM 元组与 GRU 单张量）。"""
    if isinstance(state, tuple):
        return tuple(s.index_select(1, indices) for s in state)
    return state.index_select(1, indices)


@torch.no_grad()
def beam_search_decode_single(
    model: nn.Module,
    src_1: torch.Tensor,
    src_len_1: Optional[torch.Tensor] = None,
    beam_size: int = 3,
    length_penalty: float = 0.6,
    max_len: int = 64,
    return_trace: bool = False,
) -> Tuple[List[int], Optional[List[Dict[str, Any]]]]:
    """
    单句集束搜索（Beam Search + Google NMT 长度惩罚），支持返回每步候选轨迹供可视化。
    src_1: [1, S]
    """
    if beam_size <= 1 and not return_trace:
        preds, _ = greedy_decode_batch(model, src_1, src_len_1, max_len=max_len)
        return preds[0], None

    model.eval()
    device = src_1.device
    is_tf = is_transformer_model(model)
    trace: List[Dict[str, Any]] = []

    if is_tf:
        memory, src_mask = model.encode(src_1, src_lengths=src_len_1)
        # 初始只有 1 条 beam: [BOS]
        beams: List[Tuple[List[int], float, bool]] = [([BOS_ID], 0.0, False)]

        for step in range(max_len):
            active_indices = [i for i, b in enumerate(beams) if not b[2]]
            if not active_indices:
                break

            # 把当前活跃 beams 打包成一次批量 decode 前向，显著加速
            active_seqs = torch.tensor(
                [beams[i][0] for i in active_indices], dtype=torch.long, device=device
            )  # [A, L]
            A = active_seqs.size(0)
            mem_rep = memory.expand(A, -1, -1)
            mask_rep = src_mask.expand(A, -1, -1, -1)
            logits = model.decode(active_seqs, mem_rep, mask_rep, return_attention=False)
            log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # [A, V]
            topk_lp, topk_ids = torch.topk(log_probs, k=beam_size, dim=-1)

            candidates: List[Tuple[List[int], float, bool]] = [
                b for b in beams if b[2]
            ]
            for local_idx, beam_idx in enumerate(active_indices):
                seq, score, _ = beams[beam_idx]
                for k_i in range(beam_size):
                    tok = int(topk_ids[local_idx, k_i].item())
                    new_score = score + float(topk_lp[local_idx, k_i].item())
                    candidates.append((seq + [tok], new_score, tok == EOS_ID))

            # 按长度惩罚后的得分排序保留 top beam_size
            candidates.sort(
                key=lambda x: x[1] / _length_penalty(max(1, len(x[0]) - 1), length_penalty),
                reverse=True,
            )
            beams = candidates[:beam_size]

            if return_trace:
                trace.append({
                    "step": step + 1,
                    "beams": [
                        {
                            "tokens": b[0][1:],
                            "raw_log_prob": round(b[1], 4),
                            "norm_score": round(
                                b[1] / _length_penalty(max(1, len(b[0]) - 1), length_penalty), 4
                            ),
                            "finished": b[2],
                        }
                        for b in beams
                    ],
                })

            if all(b[2] for b in beams):
                break

        best_seq = beams[0][0][1:]
        return _trim_to_eos(best_seq), (trace if return_trace else None)

    else:
        # RNN / RNN+Attention 单句 Beam Search
        enc_memory, init_state, src_valid_mask = model.encode(src_1, src_lengths=src_len_1)

        def expand_memory(mem, k: int):
            if isinstance(mem, tuple):
                return tuple(m.expand(k, -1, -1) for m in mem)
            return mem.expand(k, -1, -1)

        # 每条 beam 存 (token_ids, raw_log_prob, finished, rnn_state_with_B1)
        beams_rnn = [([BOS_ID], 0.0, False, init_state)]

        for step in range(max_len):
            active = [(i, b) for i, b in enumerate(beams_rnn) if not b[2]]
            if not active:
                break

            A = len(active)
            inp = torch.tensor([b[0][-1] for _, b in active], dtype=torch.long, device=device)
            if isinstance(init_state, tuple):
                batch_state = (
                    torch.cat([b[3][0] for _, b in active], dim=1),
                    torch.cat([b[3][1] for _, b in active], dim=1),
                )
            else:
                batch_state = torch.cat([b[3] for _, b in active], dim=1)

            logits, next_batch_state, _ = model.decode_step(
                inp, batch_state, expand_memory(enc_memory, A), src_valid_mask.expand(A, -1)
            )
            log_probs = F.log_softmax(logits, dim=-1)
            topk_lp, topk_ids = torch.topk(log_probs, k=beam_size, dim=-1)

            candidates = [b for b in beams_rnn if b[2]]
            for local_idx, (_, b) in enumerate(active):
                seq, score, _, _ = b
                if isinstance(next_batch_state, tuple):
                    st_i = (
                        next_batch_state[0][:, local_idx : local_idx + 1, :],
                        next_batch_state[1][:, local_idx : local_idx + 1, :],
                    )
                else:
                    st_i = next_batch_state[:, local_idx : local_idx + 1, :]

                for k_i in range(beam_size):
                    tok = int(topk_ids[local_idx, k_i].item())
                    new_score = score + float(topk_lp[local_idx, k_i].item())
                    candidates.append((seq + [tok], new_score, tok == EOS_ID, st_i))

            candidates.sort(
                key=lambda x: x[1] / _length_penalty(max(1, len(x[0]) - 1), length_penalty),
                reverse=True,
            )
            beams_rnn = candidates[:beam_size]

            if return_trace:
                trace.append({
                    "step": step + 1,
                    "beams": [
                        {
                            "tokens": b[0][1:],
                            "raw_log_prob": round(b[1], 4),
                            "norm_score": round(
                                b[1] / _length_penalty(max(1, len(b[0]) - 1), length_penalty), 4
                            ),
                            "finished": b[2],
                        }
                        for b in beams_rnn
                    ],
                })

            if all(b[2] for b in beams_rnn):
                break

        best_seq = beams_rnn[0][0][1:]
        return _trim_to_eos(best_seq), (trace if return_trace else None)


@torch.no_grad()
def decode_batch(
    model: nn.Module,
    src: torch.Tensor,
    src_lengths: Optional[torch.Tensor] = None,
    beam_size: int = 1,
    length_penalty: float = 0.6,
    max_len: int = 64,
    return_attention: bool = False,
) -> Tuple[List[List[int]], Optional[List[np.ndarray]]]:
    """统一解码入口：beam_size=1 走高效 Batched Greedy；beam_size>1 走 Beam Search。"""
    if beam_size <= 1:
        return greedy_decode_batch(
            model, src, src_lengths=src_lengths, max_len=max_len, return_attention=return_attention
        )

    preds: List[List[int]] = []
    B = src.size(0)
    for i in range(B):
        s_i = src[i : i + 1]
        l_i = src_lengths[i : i + 1] if src_lengths is not None else None
        p_i, _ = beam_search_decode_single(
            model,
            s_i,
            src_len_1=l_i,
            beam_size=beam_size,
            length_penalty=length_penalty,
            max_len=max_len,
            return_trace=False,
        )
        preds.append(p_i)
    return preds, None
