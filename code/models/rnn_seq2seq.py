"""
rnn_seq2seq.py — M1 (Vanilla Bi-LSTM Seq2Seq) 与 M2 (Vanilla Bi-GRU Seq2Seq)

核心结构说明：
1. Encoder（编码器）：双向多层 LSTM/GRU，使用 pack_padded_sequence 跳过 <pad> 时间步，
   仅将每层前向与后向的最终隐藏状态拼接后，经线性桥接层 (Bridge) 投影为 Decoder 的初始状态。
   （不向 Decoder 暴露中间时间步输出，体现经典 Seq2Seq 的固定维度上下文向量瓶颈）
2. Decoder（解码器）：严格单向多层 LSTM/GRU，逐步自回归生成下一词 logits。
3. Weight Tying：在共享词表时，Encoder Embedding、Decoder Embedding 与输出分类头三方共享权重，
   并通过 out_proj(hid_dim -> emb_dim) 解耦隐藏维度与词向量维度，便于不同模型精确对齐参数量。
4. 梯度诊断钩子：支持 retain_src_emb_grad=True，统一保留源输入 Embedding 的梯度用于图 4 诊断。
"""

from __future__ import annotations

import random
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from config import PAD_ID

RNNState = Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]


class RNNEncoder(nn.Module):
    """双向多层 RNN 编码器（支持 LSTM 与 GRU）。"""

    def __init__(
        self,
        embedding: nn.Embedding,
        hid_dim: int,
        n_layers: int = 2,
        dropout: float = 0.3,
        cell_type: str = "lstm",
        bidirectional: bool = True,
    ):
        super().__init__()
        assert cell_type in ("lstm", "gru"), f"Unsupported cell_type: {cell_type}"
        self.embedding = embedding
        self.emb_dim = embedding.embedding_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.cell_type = cell_type
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.dropout = nn.Dropout(dropout)
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=self.emb_dim,
            hidden_size=hid_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # 状态桥接层：把双向每层拼接后的 [2 * hid_dim] 映射回单向 Decoder 的 [hid_dim]
        if bidirectional:
            self.bridge_h = nn.Linear(hid_dim * 2, hid_dim)
            if cell_type == "lstm":
                self.bridge_c = nn.Linear(hid_dim * 2, hid_dim)

        self._last_src_emb: Optional[torch.Tensor] = None

    def _merge_bidirectional_state(
        self, state: torch.Tensor, bridge: nn.Linear
    ) -> torch.Tensor:
        """
        将双向状态 [2*L, B, H] 转为单向 Decoder 初始状态 [L, B, H]：
        - 偶数索引 0, 2, ... 为每层前向终态
        - 奇数索引 1, 3, ... 为每层后向终态
        """
        fwd = state[0::2]  # [L, B, H]
        bwd = state[1::2]  # [L, B, H]
        cat = torch.cat([fwd, bwd], dim=-1)  # [L, B, 2H]
        return torch.tanh(bridge(cat))  # [L, B, H]

    def forward(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        retain_src_emb_grad: bool = False,
    ) -> Tuple[torch.Tensor, RNNState]:
        """
        输入:
            src: [B, S]
            src_lengths: [B]（每个样本不含 PAD 的有效长度）
        返回:
            outputs: [B, S, num_directions * H]
            dec_init_state: LSTM 为 (h_0, c_0)，GRU 为 h_0，形状均为 [L, B, H]
        """
        B, S = src.shape
        raw_emb = self.embedding(src)  # [B, S, E]
        if retain_src_emb_grad:
            raw_emb.retain_grad()
            self._last_src_emb = raw_emb
        else:
            self._last_src_emb = None

        emb = self.dropout(raw_emb)

        if src_lengths is not None:
            lengths_cpu = src_lengths.detach().cpu().clamp(min=1, max=S)
            packed = pack_padded_sequence(
                emb, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            packed_out, state = self.rnn(packed)
            outputs, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=S
            )
        else:
            outputs, state = self.rnn(emb)

        if self.bidirectional:
            if self.cell_type == "lstm":
                h, c = state
                h = self._merge_bidirectional_state(h, self.bridge_h)
                c = self._merge_bidirectional_state(c, self.bridge_c)
                dec_init_state: RNNState = (h, c)
            else:
                dec_init_state = self._merge_bidirectional_state(state, self.bridge_h)
        else:
            dec_init_state = state

        return outputs, dec_init_state


class RNNDecoder(nn.Module):
    """单向多层 RNN 解码器（每次前向处理 1 个时间步）。"""

    def __init__(
        self,
        embedding: nn.Embedding,
        tgt_vocab_size: int,
        hid_dim: int,
        n_layers: int = 2,
        dropout: float = 0.3,
        cell_type: str = "lstm",
        weight_tying: bool = True,
    ):
        super().__init__()
        assert cell_type in ("lstm", "gru")
        self.embedding = embedding
        self.emb_dim = embedding.embedding_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.cell_type = cell_type

        self.dropout = nn.Dropout(dropout)
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=self.emb_dim,
            hidden_size=hid_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # 输出投影：当开启权重共享且 hid_dim != emb_dim 时，先投影到 emb_dim 再与 embedding 共享权重
        if weight_tying:
            self.out_proj = (
                nn.Linear(hid_dim, self.emb_dim) if hid_dim != self.emb_dim else nn.Identity()
            )
            self.fc_out = nn.Linear(self.emb_dim, tgt_vocab_size)
            self.fc_out.weight = embedding.weight
        else:
            self.out_proj = nn.Identity()
            self.fc_out = nn.Linear(hid_dim, tgt_vocab_size)

    def forward(
        self,
        input_token: torch.Tensor,
        state: RNNState,
    ) -> Tuple[torch.Tensor, RNNState]:
        """
        输入:
            input_token: [B]（当前时间步的输入词 ID）
            state: 上一步隐藏状态
        返回:
            logits: [B, tgt_vocab_size]
            next_state: 更新后的隐藏状态
        """
        emb = self.dropout(self.embedding(input_token.unsqueeze(1)))  # [B, 1, E]
        output, next_state = self.rnn(emb, state)  # output: [B, 1, H]
        feat = self.dropout(self.out_proj(output.squeeze(1)))  # [B, E or H]
        logits = self.fc_out(feat)  # [B, tgt_vocab_size]
        return logits, next_state


class RNNSeq2Seq(nn.Module):
    """
    经典 Vanilla RNN Seq2Seq（无 Attention）：
    - 支持 LSTM (M1) 与 GRU (M2)
    - 统一接口：forward(src, tgt, src_lengths, teacher_forcing_ratio) -> logits [B, T-1, tgt_vocab]
      与目标标签 tgt[:, 1:] 精确一一对齐。
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        emb_dim: int = 256,
        hid_dim: int = 256,
        n_layers: int = 2,
        dropout: float = 0.3,
        cell_type: str = "lstm",
        bidirectional_encoder: bool = True,
        weight_tying: bool = True,
    ):
        super().__init__()
        self.cell_type = cell_type
        self.tgt_vocab_size = tgt_vocab_size

        # Shared BPE 场景下源目共用同一张词表嵌入；独立词表时各自建表
        tie_src_tgt = weight_tying and (src_vocab_size == tgt_vocab_size)
        src_emb = nn.Embedding(src_vocab_size, emb_dim, padding_idx=PAD_ID)
        tgt_emb = src_emb if tie_src_tgt else nn.Embedding(tgt_vocab_size, emb_dim, padding_idx=PAD_ID)

        self.encoder = RNNEncoder(
            embedding=src_emb,
            hid_dim=hid_dim,
            n_layers=n_layers,
            dropout=dropout,
            cell_type=cell_type,
            bidirectional=bidirectional_encoder,
        )
        self.decoder = RNNDecoder(
            embedding=tgt_emb,
            tgt_vocab_size=tgt_vocab_size,
            hid_dim=hid_dim,
            n_layers=n_layers,
            dropout=dropout,
            cell_type=cell_type,
            weight_tying=weight_tying,
        )

    def encode(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        retain_src_emb_grad: bool = False,
    ) -> Tuple[torch.Tensor, RNNState, torch.Tensor]:
        """编码源句，返回 (enc_outputs, dec_init_state, src_valid_mask[B, S])。"""
        enc_outputs, dec_init_state = self.encoder(
            src, src_lengths=src_lengths, retain_src_emb_grad=retain_src_emb_grad
        )
        src_valid_mask = src != PAD_ID  # [B, S]
        return enc_outputs, dec_init_state, src_valid_mask

    def decode_step(
        self,
        input_token: torch.Tensor,
        state: RNNState,
        enc_outputs: Optional[torch.Tensor] = None,
        src_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, RNNState, Optional[torch.Tensor]]:
        """单步解码统一接口（供 decoding.py 的 Greedy / Beam Search 调用）。"""
        logits, next_state = self.decoder(input_token, state)
        return logits, next_state, None

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.5,
        retain_src_emb_grad: bool = False,
    ) -> torch.Tensor:
        """
        输入:
            src: [B, S]
            tgt: [B, T] (包含 <bos> 与 <eos>)
        返回:
            logits: [B, T-1, tgt_vocab_size]，对应预测目标 tgt[:, 1:]
        """
        B, T = tgt.shape
        steps = T - 1
        all_logits = torch.zeros(B, steps, self.tgt_vocab_size, device=src.device)

        _, state, _ = self.encode(
            src, src_lengths=src_lengths, retain_src_emb_grad=retain_src_emb_grad
        )

        # 第 0 步解码输入为 <bos> = tgt[:, 0]
        input_token = tgt[:, 0]
        use_tf_always = (not self.training) or (teacher_forcing_ratio >= 1.0)

        for t in range(steps):
            logits, state = self.decoder(input_token, state)
            all_logits[:, t, :] = logits

            if t + 1 < steps:
                if use_tf_always:
                    input_token = tgt[:, t + 1]
                elif teacher_forcing_ratio <= 0.0:
                    input_token = logits.argmax(dim=-1)
                else:
                    use_tf = random.random() < teacher_forcing_ratio
                    input_token = tgt[:, t + 1] if use_tf else logits.argmax(dim=-1)

        return all_logits
