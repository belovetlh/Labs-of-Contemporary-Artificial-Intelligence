"""
rnn_attention.py — M3 (Bi-LSTM + Bahdanau Additive Attention Seq2Seq)

核心结构说明：
1. 编码器复用 RNNEncoder（双向 2 层 LSTM），保留每个源位置的完整隐状态序列 enc_outputs [B, S, 2H]；
2. Bahdanau (Additive) Attention：
      score(s_{t-1}, h_i) = v^T tanh(W_s s_{t-1} + W_h h_i)
   - 工程优化：W_h(enc_outputs) 在编码完成后预先计算一次并缓存，避免在解码时间步循环中重复矩阵乘；
   - 使用 src_valid_mask 严格将 <pad> 位置分数屏蔽为 -1e9，确保注意力权重只在真实源词上归一化；
3. 解码器每步将 [当前词向量 emb, 当前上下文向量 context] 拼接送入单向 2 层 LSTM，
   并将 [LSTM 输出, context] 融合投影到词表 logits，同时返回注意力权重 attn_weights [B, S] 供热力图可视化。
"""

from __future__ import annotations

import random
from typing import Optional, Tuple

import torch
import torch.nn as nn

from config import PAD_ID
from models.rnn_seq2seq import RNNEncoder, RNNState


class BahdanauAttention(nn.Module):
    """加性注意力机制（Bahdanau et al., ICLR 2015）。"""

    def __init__(self, enc_out_dim: int, dec_hid_dim: int, attn_dim: int):
        super().__init__()
        self.w_h = nn.Linear(enc_out_dim, attn_dim, bias=False)
        self.w_s = nn.Linear(dec_hid_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_encoder(self, enc_outputs: torch.Tensor) -> torch.Tensor:
        """预计算源端投影 W_h(h_i): [B, S, enc_out_dim] -> [B, S, attn_dim]。"""
        return self.w_h(enc_outputs)

    def forward(
        self,
        dec_top_hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        enc_proj: torch.Tensor,
        src_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        输入:
            dec_top_hidden: [B, dec_hid_dim]（Decoder 顶层上一时间步隐状态）
            enc_outputs:    [B, S, enc_out_dim]
            enc_proj:       [B, S, attn_dim]（已预计算的 W_h(enc_outputs)）
            src_valid_mask: [B, S]（bool，True=有效词，False=PAD）
        返回:
            context:      [B, enc_out_dim]
            attn_weights: [B, S]
        """
        query_proj = self.w_s(dec_top_hidden).unsqueeze(1)  # [B, 1, attn_dim]
        energy = self.v(torch.tanh(enc_proj + query_proj)).squeeze(-1)  # [B, S]
        energy = energy.masked_fill(~src_valid_mask, -1e9)
        attn_weights = torch.softmax(energy, dim=-1)  # [B, S]
        # [B, 1, S] @ [B, S, enc_out_dim] -> [B, 1, enc_out_dim] -> [B, enc_out_dim]
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn_weights


class RNNAttentionDecoder(nn.Module):
    """带 Bahdanau 注意力的单向多层 LSTM 解码器。"""

    def __init__(
        self,
        embedding: nn.Embedding,
        tgt_vocab_size: int,
        enc_out_dim: int,
        hid_dim: int,
        attn_dim: int,
        n_layers: int = 2,
        dropout: float = 0.3,
        weight_tying: bool = True,
    ):
        super().__init__()
        self.embedding = embedding
        self.emb_dim = embedding.embedding_dim
        self.enc_out_dim = enc_out_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers

        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(enc_out_dim, hid_dim, attn_dim)

        # LSTM 输入拼接当前词向量与注意力上下文向量：[emb, context]
        self.rnn = nn.LSTM(
            input_size=self.emb_dim + enc_out_dim,
            hidden_size=hid_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # 输出融合层：融合当前隐状态与上下文向量，再投影到词表 logits
        out_in_dim = hid_dim + enc_out_dim
        if weight_tying:
            self.out_proj = nn.Linear(out_in_dim, self.emb_dim)
            self.fc_out = nn.Linear(self.emb_dim, tgt_vocab_size)
            self.fc_out.weight = embedding.weight
        else:
            self.out_proj = nn.Linear(out_in_dim, hid_dim)
            self.fc_out = nn.Linear(hid_dim, tgt_vocab_size)

    def forward(
        self,
        input_token: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        enc_outputs: torch.Tensor,
        enc_proj: torch.Tensor,
        src_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        单步解码：
            input_token: [B]
            state:       (h, c)，各 [L, B, H]
        返回:
            logits:       [B, tgt_vocab_size]
            next_state:   (h_new, c_new)
            attn_weights: [B, S]
        """
        h_prev, _ = state
        # 取解码器最顶层的上一时刻隐状态作为注意力 Query
        context, attn_weights = self.attention(
            dec_top_hidden=h_prev[-1],
            enc_outputs=enc_outputs,
            enc_proj=enc_proj,
            src_valid_mask=src_valid_mask,
        )  # context: [B, 2H], attn_weights: [B, S]

        emb = self.dropout(self.embedding(input_token.unsqueeze(1)))  # [B, 1, E]
        rnn_input = torch.cat([emb, context.unsqueeze(1)], dim=-1)  # [B, 1, E + 2H]
        output, next_state = self.rnn(rnn_input, state)  # output: [B, 1, H]

        fused = torch.cat([output.squeeze(1), context], dim=-1)  # [B, H + 2H]
        feat = self.dropout(torch.tanh(self.out_proj(fused)))  # [B, E or H]
        logits = self.fc_out(feat)  # [B, tgt_vocab_size]
        return logits, next_state, attn_weights


class RNNAttentionSeq2Seq(nn.Module):
    """
    M3: Bi-LSTM + Bahdanau Attention Seq2Seq
    统一接口，与 RNNSeq2Seq 完全兼容，并额外支持导出每步注意力对齐权重。
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        emb_dim: int = 256,
        hid_dim: int = 248,
        attn_dim: int = 248,
        n_layers: int = 2,
        dropout: float = 0.3,
        bidirectional_encoder: bool = True,
        weight_tying: bool = True,
    ):
        super().__init__()
        self.cell_type = "lstm"
        self.tgt_vocab_size = tgt_vocab_size
        enc_out_dim = hid_dim * (2 if bidirectional_encoder else 1)

        tie_src_tgt = weight_tying and (src_vocab_size == tgt_vocab_size)
        src_emb = nn.Embedding(src_vocab_size, emb_dim, padding_idx=PAD_ID)
        tgt_emb = src_emb if tie_src_tgt else nn.Embedding(tgt_vocab_size, emb_dim, padding_idx=PAD_ID)

        self.encoder = RNNEncoder(
            embedding=src_emb,
            hid_dim=hid_dim,
            n_layers=n_layers,
            dropout=dropout,
            cell_type="lstm",
            bidirectional=bidirectional_encoder,
        )
        self.decoder = RNNAttentionDecoder(
            embedding=tgt_emb,
            tgt_vocab_size=tgt_vocab_size,
            enc_out_dim=enc_out_dim,
            hid_dim=hid_dim,
            attn_dim=attn_dim,
            n_layers=n_layers,
            dropout=dropout,
            weight_tying=weight_tying,
        )

    def encode(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        retain_src_emb_grad: bool = False,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], RNNState, torch.Tensor]:
        """
        返回:
            memory: (enc_outputs [B, S, 2H], enc_proj [B, S, attn_dim])
            dec_init_state: (h_0, c_0)
            src_valid_mask: [B, S]
        """
        enc_outputs, dec_init_state = self.encoder(
            src, src_lengths=src_lengths, retain_src_emb_grad=retain_src_emb_grad
        )
        enc_proj = self.decoder.attention.project_encoder(enc_outputs)
        src_valid_mask = src != PAD_ID
        return (enc_outputs, enc_proj), dec_init_state, src_valid_mask

    def decode_step(
        self,
        input_token: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        enc_memory: Tuple[torch.Tensor, torch.Tensor],
        src_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """单步解码统一接口，返回 (logits, next_state, attn_weights[B, S])。"""
        enc_outputs, enc_proj = enc_memory
        return self.decoder(input_token, state, enc_outputs, enc_proj, src_valid_mask)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.5,
        retain_src_emb_grad: bool = False,
        return_attention: bool = False,
    ):
        B, T = tgt.shape
        steps = T - 1
        S = src.shape[1]
        all_logits = torch.zeros(B, steps, self.tgt_vocab_size, device=src.device)
        all_attn = torch.zeros(B, steps, S, device=src.device) if return_attention else None

        enc_memory, state, src_valid_mask = self.encode(
            src, src_lengths=src_lengths, retain_src_emb_grad=retain_src_emb_grad
        )

        input_token = tgt[:, 0]
        use_tf_always = (not self.training) or (teacher_forcing_ratio >= 1.0)

        for t in range(steps):
            logits, state, attn_weights = self.decode_step(
                input_token, state, enc_memory, src_valid_mask
            )
            all_logits[:, t, :] = logits
            if all_attn is not None:
                all_attn[:, t, :] = attn_weights

            if t + 1 < steps:
                if use_tf_always:
                    input_token = tgt[:, t + 1]
                elif teacher_forcing_ratio <= 0.0:
                    input_token = logits.argmax(dim=-1)
                else:
                    use_tf = random.random() < teacher_forcing_ratio
                    input_token = tgt[:, t + 1] if use_tf else logits.argmax(dim=-1)

        if return_attention:
            return all_logits, all_attn
        return all_logits
