"""
transformer.py — 完全手写标准 Transformer Seq2Seq（支持 M4 Post-LN 与 M4-PreLN 单变量切换）

参考文献：
- Vaswani A., et al. Attention Is All You Need. NeurIPS, 2017. (Post-LN 标准结构)
- Xiong R., et al. On Layer Normalization in the Transformer Architecture. ICML, 2020. (Pre-LN 变体)

核心特点：
1. 不调用 torch.nn.Transformer / nn.MultiheadAttention，从零手写：
   - SinusoidalPositionalEncoding（正弦/余弦位置编码）
   - MultiHeadAttention（缩放点积多头注意力，支持 Self-Attention 与 Cross-Attention 复用）
   - PositionWiseFFN（两层全连接 + ReLU）
   - EncoderLayer / DecoderLayer（支持 Post-LN 与 Pre-LN 严格单变量切换）
2. 支持返回 Decoder 最后一层 Cross-Attention 权重 [B, n_heads, T, S] 供热力图可视化；
3. 支持 retain_src_emb_grad=True 与 RNN 系列共用同一套输入 Embedding 梯度诊断口径。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from config import PAD_ID
from data import make_src_pad_mask, make_tgt_mask


class SinusoidalPositionalEncoding(nn.Module):
    """固定正弦/余弦位置编码（Vaswani et al., 2017）。"""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # [d_model/2]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 注册为 buffer：随模型迁移到 GPU，但不参与梯度更新
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model]
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """手写缩放点积多头注意力（同时复用为 Self-Attention 与 Cross-Attention）。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        输入:
            query: [B, L_q, d_model]
            key:   [B, L_k, d_model]
            value: [B, L_k, d_model]
            mask:  可广播到 [B, n_heads, L_q, L_k] 的 bool 掩码（True=允许关注，False=屏蔽）
        返回:
            out:          [B, L_q, d_model]
            attn_weights: [B, n_heads, L_q, L_k]（softmax 后的干净注意力权重）
        """
        B, L_q, _ = query.shape
        L_k = key.size(1)

        # 1. 线性映射并拆分为多头: [B, L, d_model] -> [B, n_heads, L, d_k]
        Q = self.w_q(query).view(B, L_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)

        # 2. 缩放点积打分: [B, n_heads, L_q, L_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            neg_inf = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(~mask, neg_inf)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_probs = self.attn_dropout(attn_weights)

        # 3. 加权求和并拼回多头: [B, n_heads, L_q, d_k] -> [B, L_q, d_model]
        context = torch.matmul(attn_probs, V)
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        out = self.w_o(context)
        return out, attn_weights


class PositionWiseFFN(nn.Module):
    """逐位置前馈网络（Linear -> ReLU -> Dropout -> Linear）。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(x))))


class TransformerEncoderLayer(nn.Module):
    """单个手写 Encoder 层，支持 Post-LN (norm_first=False) 与 Pre-LN (norm_first=True)。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = False,
    ):
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        if self.norm_first:
            # Pre-LN: x + Dropout(Sublayer(LN(x)))
            norm_x = self.norm1(x)
            attn_out, _ = self.self_attn(norm_x, norm_x, norm_x, mask=src_mask)
            x = x + self.dropout1(attn_out)
            x = x + self.dropout2(self.ffn(self.norm2(x)))
        else:
            # Post-LN: LN(x + Dropout(Sublayer(x)))
            attn_out, _ = self.self_attn(x, x, x, mask=src_mask)
            x = self.norm1(x + self.dropout1(attn_out))
            x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x


class TransformerDecoderLayer(nn.Module):
    """单个手写 Decoder 层（Masked Self-Attn + Cross-Attn + FFN）。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = False,
    ):
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.norm_first:
            # 1. Masked Self-Attention
            ny = self.norm1(y)
            sa_out, _ = self.self_attn(ny, ny, ny, mask=tgt_mask)
            y = y + self.dropout1(sa_out)
            # 2. Cross-Attention（Q 来自 Decoder，K/V 来自 Encoder memory）
            ny = self.norm2(y)
            ca_out, cross_attn = self.cross_attn(ny, memory, memory, mask=src_mask)
            y = y + self.dropout2(ca_out)
            # 3. FFN
            y = y + self.dropout3(self.ffn(self.norm3(y)))
        else:
            sa_out, _ = self.self_attn(y, y, y, mask=tgt_mask)
            y = self.norm1(y + self.dropout1(sa_out))
            ca_out, cross_attn = self.cross_attn(y, memory, memory, mask=src_mask)
            y = self.norm2(y + self.dropout2(ca_out))
            y = self.norm3(y + self.dropout3(self.ffn(y)))
        return y, cross_attn


class HandcraftedTransformerSeq2Seq(nn.Module):
    """
    完全手写标准 Transformer Seq2Seq：
    - norm_first=False -> M4 (Standard Post-LN)
    - norm_first=True  -> M4-PreLN (严格单变量 Pre-LN 消融)
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.2,
        max_len: int = 256,
        norm_first: bool = False,
        weight_tying: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.tgt_vocab_size = tgt_vocab_size
        self.norm_first = norm_first

        tie_src_tgt = weight_tying and (src_vocab_size == tgt_vocab_size)
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_ID)
        self.tgt_embedding = (
            self.src_embedding
            if tie_src_tgt
            else nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_ID)
        )
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, norm_first=norm_first)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, n_heads, d_ff, dropout, norm_first=norm_first)
            for _ in range(num_decoder_layers)
        ])

        # Pre-LN 架构在 Encoder/Decoder 末端各加一层 Final LN（Xiong et al., 2020）
        self.enc_final_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()
        self.dec_final_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()

        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        if weight_tying:
            self.fc_out.weight = self.tgt_embedding.weight

        self._last_src_emb: Optional[torch.Tensor] = None
        self._init_parameters()

    def _init_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # 保持 PAD 位置嵌入向量为全 0
        with torch.no_grad():
            self.src_embedding.weight[PAD_ID].zero_()
            self.tgt_embedding.weight[PAD_ID].zero_()

    def encode(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        retain_src_emb_grad: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """编码整句源序列，返回 (memory [B, S, d_model], src_mask [B, 1, 1, S])。"""
        src_mask = make_src_pad_mask(src, pad_id=PAD_ID)
        raw_emb = self.src_embedding(src)  # [B, S, d_model]
        if retain_src_emb_grad:
            raw_emb.retain_grad()
            self._last_src_emb = raw_emb
        else:
            self._last_src_emb = None

        x = self.pos_encoding(raw_emb * math.sqrt(self.d_model))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        memory = self.enc_final_norm(x)
        return memory, src_mask

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        """
        解码目标前缀序列 tgt_in [B, T_in]，返回 logits [B, T_in, tgt_vocab_size]。
        若 return_attention=True，同步返回最后一层 Cross-Attention 权重 [B, n_heads, T_in, S]。
        """
        if tgt_mask is None:
            tgt_mask = make_tgt_mask(tgt_in, pad_id=PAD_ID)

        y = self.pos_encoding(self.tgt_embedding(tgt_in) * math.sqrt(self.d_model))
        last_cross_attn = None
        for layer in self.decoder_layers:
            y, last_cross_attn = layer(y, memory, src_mask, tgt_mask)

        y = self.dec_final_norm(y)
        logits = self.fc_out(y)
        if return_attention:
            return logits, last_cross_attn
        return logits

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 1.0,
        retain_src_emb_grad: bool = False,
        return_attention: bool = False,
    ):
        """
        并行前向传播（100% Teacher Forcing + 因果掩码）：
            tgt_in = tgt[:, :-1] -> 预测 logits [B, T-1, tgt_vocab_size]，与 tgt[:, 1:] 对齐。
        """
        memory, src_mask = self.encode(
            src, src_lengths=src_lengths, retain_src_emb_grad=retain_src_emb_grad
        )
        tgt_in = tgt[:, :-1]
        return self.decode(
            tgt_in, memory, src_mask, return_attention=return_attention
        )
