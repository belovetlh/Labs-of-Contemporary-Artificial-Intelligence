"""
modern_transformer.py — M5 手写 Modern Transformer 组合变体（Pre-LN + RMSNorm + RoPE + SwiGLU）

参考文献：
- Xiong R., et al. On Layer Normalization in the Transformer Architecture. ICML, 2020. (Pre-LN)
- Zhang B., Sennrich R. Root Mean Square Layer Normalization. NeurIPS, 2019. (RMSNorm)
- Shazeer N. GLU Variants Improve Transformer. arXiv:2002.05202, 2020. (SwiGLU)
- Su J., et al. RoFormer: Enhanced Transformer with Rotary Position Embedding. Neurocomputing, 2024. (RoPE)

设计细节说明：
1. RMSNorm：去除均值中心化与偏置项，仅按均方根缩放，计算更简洁；
2. RoPE（旋转位置编码）：在 Encoder Self-Attention 与 Decoder Masked Self-Attention 的 Q/K 上施加旋转变换，
   替代传统的加法式正弦绝对位置编码；Cross-Attention 跨语言词序对齐不具有固定平移不变距离，
   因此不施加 RoPE（源/目标表示已由各自的自注意力层编码了位置上下文）；
3. SwiGLU：SiLU(x W_gate) * (x W_up) 后经 W_down 映射；中间宽度 d_ff 设为约 (2/3)*512 ≈ 344，
   使三矩阵 SwiGLU 与 M4 两矩阵 ReLU FFN 参数量基本等量。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import PAD_ID
from data import make_src_pad_mask, make_tgt_mask


class RMSNorm(nn.Module):
    """均方根层归一化（Zhang & Sennrich, NeurIPS 2019）。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    """旋转位置编码 RoPE（Su et al., RoFormer）。"""

    def __init__(self, head_dim: int, max_len: int = 512, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE requires even head_dim"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        t = torch.arange(max_len, dtype=torch.float)
        freqs = torch.outer(t, inv_freq)  # [max_len, head_dim/2]
        # 沿最后一维复制成 [max_len, head_dim]，方便与 rotate_half 逐元素相乘
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos().unsqueeze(0).unsqueeze(0))  # [1, 1, max_len, head_dim]
        self.register_buffer("sin_cached", emb.sin().unsqueeze(0).unsqueeze(0))

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.size(-1) // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([-x2, x1], dim=-1)

    def apply_rotary(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n_heads, L, head_dim]
        L = x.size(2)
        cos = self.cos_cached[:, :, :L, :].to(dtype=x.dtype)
        sin = self.sin_cached[:, :, :L, :].to(dtype=x.dtype)
        return (x * cos) + (self._rotate_half(x) * sin)


class ModernMultiHeadAttention(nn.Module):
    """支持可选 RoPE 的手写多头注意力（Self-Attention 开启 RoPE，Cross-Attention 关闭 RoPE）。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        rope: Optional[RotaryEmbedding] = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.rope = rope

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L_q, _ = query.shape
        L_k = key.size(1)

        Q = self.w_q(query).view(B, L_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)

        if self.rope is not None:
            Q = self.rope.apply_rotary(Q)
            K = self.rope.apply_rotary(K)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            neg_inf = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(~mask, neg_inf)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_probs = self.attn_dropout(attn_weights)
        context = torch.matmul(attn_probs, V)
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        return self.w_o(context), attn_weights


class SwiGLUFFN(nn.Module):
    """SwiGLU 门控前馈网络（Shazeer, 2020）。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))


class ModernEncoderLayer(nn.Module):
    """Pre-RMSNorm + RoPE Self-Attention + SwiGLU Encoder 层。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        rope: RotaryEmbedding,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = ModernMultiHeadAttention(d_model, n_heads, dropout, rope=rope)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        nx = self.norm1(x)
        attn_out, _ = self.self_attn(nx, nx, nx, mask=src_mask)
        x = x + self.dropout1(attn_out)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x


class ModernDecoderLayer(nn.Module):
    """Pre-RMSNorm + RoPE Masked Self-Attention + Cross-Attention + SwiGLU Decoder 层。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        rope: RotaryEmbedding,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = ModernMultiHeadAttention(d_model, n_heads, dropout, rope=rope)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.cross_attn = ModernMultiHeadAttention(d_model, n_heads, dropout, rope=None)
        self.dropout2 = nn.Dropout(dropout)

        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ny = self.norm1(y)
        sa_out, _ = self.self_attn(ny, ny, ny, mask=tgt_mask)
        y = y + self.dropout1(sa_out)

        ny = self.norm2(y)
        ca_out, cross_attn = self.cross_attn(ny, memory, memory, mask=src_mask)
        y = y + self.dropout2(ca_out)

        y = y + self.dropout3(self.ffn(self.norm3(y)))
        return y, cross_attn


class ModernTransformerSeq2Seq(nn.Module):
    """M5: 现代架构组合变体（Pre-LN + RMSNorm + RoPE + SwiGLU）。"""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 344,
        dropout: float = 0.2,
        max_len: int = 256,
        weight_tying: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.tgt_vocab_size = tgt_vocab_size

        tie_src_tgt = weight_tying and (src_vocab_size == tgt_vocab_size)
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_ID)
        self.tgt_embedding = (
            self.src_embedding
            if tie_src_tgt
            else nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_ID)
        )
        self.emb_dropout = nn.Dropout(dropout)

        # 所有自注意力层共享同一份预计算的 RoPE 旋转频率表
        self.rope = RotaryEmbedding(head_dim=d_model // n_heads, max_len=max_len)

        self.encoder_layers = nn.ModuleList([
            ModernEncoderLayer(d_model, n_heads, d_ff, dropout, rope=self.rope)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            ModernDecoderLayer(d_model, n_heads, d_ff, dropout, rope=self.rope)
            for _ in range(num_decoder_layers)
        ])

        self.enc_final_norm = RMSNorm(d_model)
        self.dec_final_norm = RMSNorm(d_model)

        self.fc_out = nn.Linear(d_model, tgt_vocab_size, bias=False)
        if weight_tying:
            self.fc_out.weight = self.tgt_embedding.weight

        self._last_src_emb: Optional[torch.Tensor] = None
        self._init_parameters()

    def _init_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.src_embedding.weight[PAD_ID].zero_()
            self.tgt_embedding.weight[PAD_ID].zero_()

    def encode(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        retain_src_emb_grad: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src_mask = make_src_pad_mask(src, pad_id=PAD_ID)
        raw_emb = self.src_embedding(src)
        if retain_src_emb_grad:
            raw_emb.retain_grad()
            self._last_src_emb = raw_emb
        else:
            self._last_src_emb = None

        x = self.emb_dropout(raw_emb * math.sqrt(self.d_model))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.enc_final_norm(x), src_mask

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        if tgt_mask is None:
            tgt_mask = make_tgt_mask(tgt_in, pad_id=PAD_ID)

        y = self.emb_dropout(self.tgt_embedding(tgt_in) * math.sqrt(self.d_model))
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
        memory, src_mask = self.encode(
            src, src_lengths=src_lengths, retain_src_emb_grad=retain_src_emb_grad
        )
        tgt_in = tgt[:, :-1]
        return self.decode(
            tgt_in, memory, src_mask, return_attention=return_attention
        )
