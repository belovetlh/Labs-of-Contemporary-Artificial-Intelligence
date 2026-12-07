"""
config.py — 统一实验配置与超参数预设

所有实验共用本文件中的数据结构与预设，确保：
1. 随机种子、特殊 Token ID、评估口径全项目严格一致；
2. 主对比模型（M1~M5、M4-PreLN）维度配置清晰可溯源；
3. 消融实验（Label Smoothing、Word vs BPE、Beam Search）边界明确。
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any

# 全局特殊 Token 索引（所有分词器与模型严格统一）
PAD_TOKEN = "[PAD]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
UNK_TOKEN = "[UNK]"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


@dataclass
class ExperimentConfig:
    # 实验元信息
    exp_name: str = "m4_transformer"
    priority: str = "P0"  # P0: 核心必达批次；P1: 扩展变体与消融批次
    description: str = ""

    # 数据与分词配置（严禁修改官方 train/validation/test 划分）
    dataset_name: str = "bentrevett/multi30k"
    src_lang: str = "de"
    tgt_lang: str = "en"
    tokenizer_type: str = "bpe"  # "bpe" (Shared BPE) | "word" (Word-level)
    bpe_vocab_size: int = 8000
    word_min_freq: int = 2
    max_seq_len: int = 128

    # 模型架构类型
    # 可选: "rnn_lstm" | "rnn_gru" | "rnn_lstm_attn" | "transformer" | "modern_transformer"
    model_type: str = "transformer"
    weight_tying: bool = True  # Shared BPE 下源/目标 Embedding 与输出线性头三方共享权重

    # RNN 专属超参数（具体维度以唯一可训练参数实测对齐到 M4 基准为准）
    emb_dim: int = 256
    hid_dim: int = 256
    attn_dim: int = 256
    rnn_layers: int = 2
    bidirectional_encoder: bool = True
    teacher_forcing_ratio: float = 1.0  # 训练阶段 RNN Teacher Forcing 比例

    # Transformer 专属超参数
    d_model: int = 256
    n_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    d_ff: int = 512  # Modern Transformer SwiGLU 时从 336/344 起算使 FFN 等参
    norm_first: bool = False  # False: Post-LN (标准原版); True: Pre-LN

    # 正则化与训练超参数
    dropout: float = 0.2
    label_smoothing: float = 0.1  # 仅作用于训练优化目标；验证/过拟合对比统一用未平滑 NLL
    batch_size: int = 64
    max_epochs: int = 40
    lr: float = 5e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    scheduler: str = "warmup_cosine"  # "warmup_cosine" | "cosine" | "plateau"
    warmup_ratio: float = 0.08  # 线性 Warmup 占总步数比例

    # 验证与早停规则（严格按实际执行 Val BLEU-4 的次数计数！）
    eval_bleu_every: int = 1
    patience_evals: int = 7
    train_eval_subset_size: int = 1014  # 与验证集同规模的固定训练子集，用于同口径过拟合曲线
    max_decode_len: int = 64

    # 复现与路径
    seed: int = 42
    num_workers: int = 2
    output_dir: str = "results"
    checkpoint_dir: str = "checkpoints"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_experiment_presets() -> Dict[str, ExperimentConfig]:
    """返回所有预定义实验配置（P0 主对照 + P1 变体与消融）。"""
    return {
        # ================= P0 核心必达批次 =================
        "m1_lstm": ExperimentConfig(
            exp_name="m1_lstm",
            priority="P0",
            description="M1: Vanilla Bi-LSTM Encoder + LSTM Decoder (Baseline)",
            model_type="rnn_lstm",
            emb_dim=256,
            hid_dim=256,
            rnn_layers=2,
            dropout=0.3,
            lr=1e-3,
            weight_decay=1e-4,
            scheduler="cosine",
            warmup_ratio=0.0,
            max_epochs=35,
            patience_evals=7,
            teacher_forcing_ratio=0.5,
        ),
        "m3_lstm_attn": ExperimentConfig(
            exp_name="m3_lstm_attn",
            priority="P0",
            description="M3: Bi-LSTM + Bahdanau Attention + LSTM Decoder",
            model_type="rnn_lstm_attn",
            emb_dim=256,
            hid_dim=228,
            attn_dim=228,
            rnn_layers=2,
            dropout=0.3,
            lr=1e-3,
            weight_decay=1e-4,
            scheduler="cosine",
            warmup_ratio=0.0,
            max_epochs=35,
            patience_evals=7,
            teacher_forcing_ratio=0.5,
        ),
        "m4_transformer": ExperimentConfig(
            exp_name="m4_transformer",
            priority="P0",
            description="M4: Handcrafted Standard Transformer (Post-LN, Sinusoidal PE)",
            model_type="transformer",
            d_model=256,
            n_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=512,
            norm_first=False,
            dropout=0.2,
            lr=5e-4,
            weight_decay=1e-2,
            scheduler="warmup_cosine",
            warmup_ratio=0.08,
            max_epochs=45,
            patience_evals=8,
        ),
        # ================= P1 扩展变体与独立变量对照 =================
        "m2_gru": ExperimentConfig(
            exp_name="m2_gru",
            priority="P1",
            description="M2: Vanilla Bi-GRU Encoder + GRU Decoder (Iso-param vs M1)",
            model_type="rnn_gru",
            emb_dim=256,
            hid_dim=302,
            rnn_layers=2,
            dropout=0.3,
            lr=1e-3,
            weight_decay=1e-4,
            scheduler="cosine",
            warmup_ratio=0.0,
            max_epochs=35,
            patience_evals=7,
            teacher_forcing_ratio=0.5,
        ),
        "m4_transformer_preln": ExperimentConfig(
            exp_name="m4_transformer_preln",
            priority="P1",
            description="M4-PreLN: Single-variable Pre-LN Ablation of M4",
            model_type="transformer",
            d_model=256,
            n_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=512,
            norm_first=True,
            dropout=0.2,
            lr=5e-4,
            weight_decay=1e-2,
            scheduler="warmup_cosine",
            warmup_ratio=0.08,
            max_epochs=45,
            patience_evals=8,
        ),
        "m5_modern_transformer": ExperimentConfig(
            exp_name="m5_modern_transformer",
            priority="P1",
            description="M5: Modern Transformer (Pre-LN + RMSNorm + RoPE + SwiGLU)",
            model_type="modern_transformer",
            d_model=256,
            n_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=344,  # ~ (2/3) * 512 = 341.3，使 SwiGLU 三矩阵与 ReLU 两矩阵等参
            norm_first=True,
            dropout=0.2,
            lr=5e-4,
            weight_decay=1e-2,
            scheduler="warmup_cosine",
            warmup_ratio=0.08,
            max_epochs=45,
            patience_evals=8,
        ),
        # ================= P1 生成质量优化消融 =================
        "m4_transformer_ls0": ExperimentConfig(
            exp_name="m4_transformer_ls0",
            priority="P1",
            description="Ablation: M4 without Label Smoothing (eps=0.0)",
            model_type="transformer",
            d_model=256,
            n_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=512,
            norm_first=False,
            dropout=0.2,
            label_smoothing=0.0,
            lr=5e-4,
            weight_decay=1e-2,
            scheduler="warmup_cosine",
            warmup_ratio=0.08,
            max_epochs=45,
            patience_evals=8,
        ),
        "m4_transformer_word": ExperimentConfig(
            exp_name="m4_transformer_word",
            priority="P1",
            description="Ablation: End-to-End Word-level Preprocessing vs Shared BPE on M4",
            tokenizer_type="word",
            weight_tying=False,  # Word-level 德/英词表独立，无法源目共享同一张词表
            model_type="transformer",
            d_model=256,
            n_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=512,
            norm_first=False,
            dropout=0.2,
            lr=5e-4,
            weight_decay=1e-2,
            scheduler="warmup_cosine",
            warmup_ratio=0.08,
            max_epochs=45,
            patience_evals=8,
        ),
    }


def get_config(exp_name: str) -> ExperimentConfig:
    presets = get_experiment_presets()
    if exp_name not in presets:
        raise ValueError(f"Unknown experiment '{exp_name}'. Available: {list(presets.keys())}")
    return presets[exp_name]
