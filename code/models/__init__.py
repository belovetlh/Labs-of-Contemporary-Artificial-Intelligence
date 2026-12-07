"""
models/__init__.py — 模型工厂函数与全系列唯一参数量自动校验工具
"""

from __future__ import annotations

from typing import Dict, Any

import torch.nn as nn

from config import ExperimentConfig
from models.rnn_seq2seq import RNNSeq2Seq
from models.rnn_attention import RNNAttentionSeq2Seq
from models.transformer import HandcraftedTransformerSeq2Seq
from models.modern_transformer import ModernTransformerSeq2Seq


def is_transformer_model(model: nn.Module) -> bool:
    return isinstance(model, (HandcraftedTransformerSeq2Seq, ModernTransformerSeq2Seq))


def build_model(
    cfg: ExperimentConfig,
    src_vocab_size: int,
    tgt_vocab_size: int,
) -> nn.Module:
    """根据 ExperimentConfig 实例化对应 Seq2Seq 模型。"""
    if cfg.model_type in ("rnn_lstm", "rnn_gru"):
        cell_type = "lstm" if cfg.model_type == "rnn_lstm" else "gru"
        return RNNSeq2Seq(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            emb_dim=cfg.emb_dim,
            hid_dim=cfg.hid_dim,
            n_layers=cfg.rnn_layers,
            dropout=cfg.dropout,
            cell_type=cell_type,
            bidirectional_encoder=cfg.bidirectional_encoder,
            weight_tying=cfg.weight_tying,
        )
    elif cfg.model_type == "rnn_lstm_attn":
        return RNNAttentionSeq2Seq(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            emb_dim=cfg.emb_dim,
            hid_dim=cfg.hid_dim,
            attn_dim=cfg.attn_dim,
            n_layers=cfg.rnn_layers,
            dropout=cfg.dropout,
            bidirectional_encoder=cfg.bidirectional_encoder,
            weight_tying=cfg.weight_tying,
        )
    elif cfg.model_type == "transformer":
        return HandcraftedTransformerSeq2Seq(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            num_encoder_layers=cfg.num_encoder_layers,
            num_decoder_layers=cfg.num_decoder_layers,
            d_ff=cfg.d_ff,
            dropout=cfg.dropout,
            max_len=max(256, cfg.max_seq_len + 16),
            norm_first=cfg.norm_first,
            weight_tying=cfg.weight_tying,
        )
    elif cfg.model_type == "modern_transformer":
        return ModernTransformerSeq2Seq(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            num_encoder_layers=cfg.num_encoder_layers,
            num_decoder_layers=cfg.num_decoder_layers,
            d_ff=cfg.d_ff,
            dropout=cfg.dropout,
            max_len=max(256, cfg.max_seq_len + 16),
            weight_tying=cfg.weight_tying,
        )
    else:
        raise ValueError(f"Unsupported model_type: {cfg.model_type}")
