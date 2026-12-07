"""
data.py — Multi30k 数据加载、防泄露分词器（Shared BPE / Word-level）、动态 Padding 与 Mask 构造

严格防泄露协议：
1. 直接加载 bentrevett/multi30k 官方 train / validation / test 划分，绝不修改；
2. 分词器与词表仅在 train 集上拟合构建并即刻冻结（frozen=True）；
3. 冻结后可在 validation 集上只读统计 OOV 率与平均序列长度，绝不反向修改词表；
4. test 集仅在最终统一评估阶段读取。
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import torch
from torch.utils.data import Dataset, DataLoader

from config import (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    PAD_ID,
    BOS_ID,
    EOS_ID,
    UNK_ID,
    SPECIAL_TOKENS,
)


# ==============================================================================
# 1. 数据集加载（严格保持官方划分）
# ==============================================================================

def load_multi30k_splits(
    dataset_name: str = "bentrevett/multi30k",
    src_lang: str = "de",
    tgt_lang: str = "en",
) -> Dict[str, List[Tuple[str, str]]]:
    """
    加载 Hugging Face 上的 Multi30k 官方数据集。
    返回 {"train": [(de, en), ...], "validation": [...], "test": [...]}。
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_name)
    splits: Dict[str, List[Tuple[str, str]]] = {}
    for split_name in ("train", "validation", "test"):
        if split_name not in ds:
            raise KeyError(f"Split '{split_name}' not found in dataset '{dataset_name}'.")
        pairs = [
            (item[src_lang].strip(), item[tgt_lang].strip())
            for item in ds[split_name]
        ]
        splits[split_name] = pairs
    return splits


def make_synthetic_splits(
    n_train: int = 240,
    n_val: int = 40,
    n_test: int = 40,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, str]]]:
    """
    仅用于本地无网络环境下的单元测试/冒烟测试（smoke_test.py），
    绝不用于正式实验。
    """
    rng = random.Random(seed)
    templates = [
        ("Ein junger Mann spielt Gitarre im Park.", "A young man is playing guitar in the park."),
        ("Zwei Hunde rennen über das grüne Gras.", "Two dogs are running across the green grass."),
        ("Ein kleines Mädchen klettert auf ein Holzhaus.", "A little girl is climbing a wooden playhouse."),
        ("Ein Mann in einem blauen Hemd steht auf einer Leiter.", "A man in a blue shirt is standing on a ladder."),
        ("Mehrere Männer arbeiten auf einer Baustelle.", "Several men are working at a construction site."),
        ("Eine Frau mit Sonnenbrille liest ein Buch am Strand.", "A woman with sunglasses is reading a book on the beach."),
        ("Ein Fußballspieler schießt den Ball ins Tor.", "A soccer player kicks the ball into the goal."),
        ("Kinder sitzen an einem Tisch und essen Pizza.", "Children are sitting at a table eating pizza."),
    ]

    def sample_pairs(n: int) -> List[Tuple[str, str]]:
        return [rng.choice(templates) for _ in range(n)]

    return {
        "train": sample_pairs(n_train),
        "validation": sample_pairs(n_val),
        "test": sample_pairs(n_test),
    }


def get_fixed_train_eval_subset(
    train_pairs: List[Tuple[str, str]],
    size: int = 1014,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """
    从 train 集确定性抽取固定子集（与 validation 同规模），
    用于每轮在 eval 模式下计算与 val_nll_loss 完全同口径的 train_eval_nll_loss。
    """
    n = min(size, len(train_pairs))
    rng = random.Random(seed)
    indices = rng.sample(range(len(train_pairs)), n)
    return [train_pairs[i] for i in indices]


# ==============================================================================
# 2. 分词器基类与两套实现：Shared BPE (8k) & Word-level
# ==============================================================================

class BaseSeq2SeqTokenizer:
    """统一分词器接口，屏蔽 BPE 与 Word-level 在下游模型/解码器中的差异。"""

    def __init__(self, tokenizer_type: str):
        self.tokenizer_type = tokenizer_type
        self.frozen = False

    @property
    def src_vocab_size(self) -> int:
        raise NotImplementedError

    @property
    def tgt_vocab_size(self) -> int:
        raise NotImplementedError

    @property
    def is_shared_vocab(self) -> bool:
        return False

    def encode_src(self, text: str, add_special: bool = True) -> List[int]:
        raise NotImplementedError

    def encode_tgt(self, text: str, add_special: bool = True) -> List[int]:
        raise NotImplementedError

    def decode_tgt(self, ids: List[int], skip_special: bool = True) -> str:
        raise NotImplementedError

    def ids_to_tokens_src(self, ids: List[int]) -> List[str]:
        raise NotImplementedError

    def ids_to_tokens_tgt(self, ids: List[int]) -> List[str]:
        raise NotImplementedError

    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: str | Path) -> "BaseSeq2SeqTokenizer":
        raise NotImplementedError

    def compute_split_stats(
        self,
        pairs: List[Tuple[str, str]],
    ) -> Dict[str, Any]:
        """
        在分词器冻结后，只读统计某个划分上的 OOV (<unk>) 率与平均序列长度。
        （仅对 train / validation 调用做预处理诊断，绝不用于反向修改词表）
        """
        assert self.frozen, "Tokenizer must be fitted and frozen before computing stats."
        src_total_toks, src_unk_toks = 0, 0
        tgt_total_toks, tgt_unk_toks = 0, 0
        src_lens, tgt_lens = [], []

        for src_text, tgt_text in pairs:
            s_ids = self.encode_src(src_text, add_special=False)
            t_ids = self.encode_tgt(tgt_text, add_special=False)
            src_lens.append(len(s_ids))
            tgt_lens.append(len(t_ids))
            src_total_toks += len(s_ids)
            tgt_total_toks += len(t_ids)
            src_unk_toks += sum(1 for i in s_ids if i == UNK_ID)
            tgt_unk_toks += sum(1 for i in t_ids if i == UNK_ID)

        return {
            "num_samples": len(pairs),
            "src_vocab_size": self.src_vocab_size,
            "tgt_vocab_size": self.tgt_vocab_size,
            "src_avg_len": round(sum(src_lens) / max(1, len(src_lens)), 2),
            "tgt_avg_len": round(sum(tgt_lens) / max(1, len(tgt_lens)), 2),
            "src_oov_rate_pct": round(100.0 * src_unk_toks / max(1, src_total_toks), 4),
            "tgt_oov_rate_pct": round(100.0 * tgt_unk_toks / max(1, tgt_total_toks), 4),
        }


class SharedBPETokenizer(BaseSeq2SeqTokenizer):
    """
    德英共享 BPE 子词分词器（基于 Hugging Face `tokenizers` + Metaspace 预分词）：
    - Metaspace 用可读符号 '▁' 标记词首空格，既能精确无损还原自然英文，
      又非常适合在注意力热力图中清晰展示子词对齐关系；
    - 严格只在 train 集语料上训练，训练完立即冻结。
    """

    def __init__(self, vocab_size: int = 8000):
        super().__init__(tokenizer_type="bpe")
        self._target_vocab_size = vocab_size
        self._tokenizer = None

    @property
    def is_shared_vocab(self) -> bool:
        return True

    @property
    def src_vocab_size(self) -> int:
        assert self._tokenizer is not None
        return self._tokenizer.get_vocab_size()

    @property
    def tgt_vocab_size(self) -> int:
        return self.src_vocab_size

    def fit(self, train_pairs: List[Tuple[str, str]]) -> "SharedBPETokenizer":
        """仅在 train 集德英双语句对上训练共享 BPE 词表并冻结。"""
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        # Metaspace 用 '▁' 标出词首空格，Punctuation 独立切分标点，避免 "man" 与 "man." 占用两个词表项
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Metaspace(replacement="▁"),
            pre_tokenizers.Punctuation(behavior="isolated"),
        ])
        tok.decoder = decoders.Metaspace(replacement="▁")

        trainer = trainers.BpeTrainer(
            vocab_size=self._target_vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,  # 保证 PAD=0, BOS=1, EOS=2, UNK=3
        )

        def corpus_iterator():
            for src, tgt in train_pairs:
                yield src
                yield tgt

        tok.train_from_iterator(corpus_iterator(), trainer=trainer)

        # 双重断言特殊 Token ID 与 config.py 严格一致
        assert tok.token_to_id(PAD_TOKEN) == PAD_ID
        assert tok.token_to_id(BOS_TOKEN) == BOS_ID
        assert tok.token_to_id(EOS_TOKEN) == EOS_ID
        assert tok.token_to_id(UNK_TOKEN) == UNK_ID

        self._tokenizer = tok
        self.frozen = True
        return self

    def _encode(self, text: str, add_special: bool = True) -> List[int]:
        assert self.frozen and self._tokenizer is not None
        ids = self._tokenizer.encode(text).ids
        if add_special:
            return [BOS_ID] + ids + [EOS_ID]
        return ids

    def encode_src(self, text: str, add_special: bool = True) -> List[int]:
        return self._encode(text, add_special=add_special)

    def encode_tgt(self, text: str, add_special: bool = True) -> List[int]:
        return self._encode(text, add_special=add_special)

    def decode_tgt(self, ids: List[int], skip_special: bool = True) -> str:
        assert self.frozen and self._tokenizer is not None
        clean_ids = []
        for idx in ids:
            if idx == EOS_ID:
                break
            if skip_special and idx in (PAD_ID, BOS_ID, EOS_ID):
                continue
            clean_ids.append(int(idx))
        return self._tokenizer.decode(clean_ids, skip_special_tokens=skip_special).strip()

    def ids_to_tokens_src(self, ids: List[int]) -> List[str]:
        assert self._tokenizer is not None
        return [self._tokenizer.id_to_token(int(i)) or UNK_TOKEN for i in ids]

    def ids_to_tokens_tgt(self, ids: List[int]) -> List[str]:
        return self.ids_to_tokens_src(ids)

    def save(self, path: str | Path) -> None:
        assert self.frozen and self._tokenizer is not None
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(p))

    @classmethod
    def load(cls, path: str | Path) -> "SharedBPETokenizer":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        obj = cls(vocab_size=tok.get_vocab_size())
        obj._tokenizer = tok
        obj.frozen = True
        return obj


class WordLevelTokenizer(BaseSeq2SeqTokenizer):
    """
    词级分词器（端到端预处理消融对照）：
    - 保留大小写（德语名词首字母大写蕴含词性线索，且英文参考译文区分大小写）；
    - 使用正则按单词与标点切分，源/目标各自在 train 集上统计词频并按 min_freq 过滤。
    """

    _TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def __init__(self, min_freq: int = 2):
        super().__init__(tokenizer_type="word")
        self.min_freq = min_freq
        self.src_stoi: Dict[str, int] = {}
        self.src_itos: List[str] = []
        self.tgt_stoi: Dict[str, int] = {}
        self.tgt_itos: List[str] = []

    @property
    def is_shared_vocab(self) -> bool:
        return False

    @property
    def src_vocab_size(self) -> int:
        return len(self.src_itos)

    @property
    def tgt_vocab_size(self) -> int:
        return len(self.tgt_itos)

    @classmethod
    def tokenize_text(cls, text: str) -> List[str]:
        return cls._TOKEN_PATTERN.findall(text.strip())

    @staticmethod
    def detokenize_tokens(tokens: List[str]) -> str:
        """将词级 token 列表自然拼接为英文字符串，合理处理标点前空格。"""
        text = " ".join(tokens)
        # 去除句号、逗号、感叹号、问号、分号、冒号、右括号前的多余空格
        text = re.sub(r"\s+([.,!?;:\)\]\}])", r"\1", text)
        text = re.sub(r"([\(\[\{])\s+", r"\1", text)
        # 处理常见英语缩写如 "it ' s" -> "it's", "don ' t" -> "don't"
        text = re.sub(r"\s+'\s*", "'", text)
        return text.strip()

    def fit(self, train_pairs: List[Tuple[str, str]]) -> "WordLevelTokenizer":
        src_counter: Counter = Counter()
        tgt_counter: Counter = Counter()
        for src, tgt in train_pairs:
            src_counter.update(self.tokenize_text(src))
            tgt_counter.update(self.tokenize_text(tgt))

        self.src_itos = list(SPECIAL_TOKENS) + [
            tok for tok, cnt in sorted(src_counter.items(), key=lambda x: (-x[1], x[0]))
            if cnt >= self.min_freq
        ]
        self.tgt_itos = list(SPECIAL_TOKENS) + [
            tok for tok, cnt in sorted(tgt_counter.items(), key=lambda x: (-x[1], x[0]))
            if cnt >= self.min_freq
        ]
        self.src_stoi = {tok: idx for idx, tok in enumerate(self.src_itos)}
        self.tgt_stoi = {tok: idx for idx, tok in enumerate(self.tgt_itos)}
        self.frozen = True
        return self

    def encode_src(self, text: str, add_special: bool = True) -> List[int]:
        assert self.frozen
        ids = [self.src_stoi.get(tok, UNK_ID) for tok in self.tokenize_text(text)]
        return ([BOS_ID] + ids + [EOS_ID]) if add_special else ids

    def encode_tgt(self, text: str, add_special: bool = True) -> List[int]:
        assert self.frozen
        ids = [self.tgt_stoi.get(tok, UNK_ID) for tok in self.tokenize_text(text)]
        return ([BOS_ID] + ids + [EOS_ID]) if add_special else ids

    def decode_tgt(self, ids: List[int], skip_special: bool = True) -> str:
        assert self.frozen
        tokens = []
        for idx in ids:
            idx = int(idx)
            if idx == EOS_ID:
                break
            if skip_special and idx in (PAD_ID, BOS_ID, EOS_ID):
                continue
            tokens.append(self.tgt_itos[idx] if 0 <= idx < len(self.tgt_itos) else UNK_TOKEN)
        return self.detokenize_tokens(tokens)

    def ids_to_tokens_src(self, ids: List[int]) -> List[str]:
        return [self.src_itos[int(i)] if 0 <= int(i) < len(self.src_itos) else UNK_TOKEN for i in ids]

    def ids_to_tokens_tgt(self, ids: List[int]) -> List[str]:
        return [self.tgt_itos[int(i)] if 0 <= int(i) < len(self.tgt_itos) else UNK_TOKEN for i in ids]

    def save(self, path: str | Path) -> None:
        assert self.frozen
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": "word",
            "min_freq": self.min_freq,
            "src_itos": self.src_itos,
            "tgt_itos": self.tgt_itos,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "WordLevelTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls(min_freq=payload["min_freq"])
        obj.src_itos = payload["src_itos"]
        obj.tgt_itos = payload["tgt_itos"]
        obj.src_stoi = {tok: idx for idx, tok in enumerate(obj.src_itos)}
        obj.tgt_stoi = {tok: idx for idx, tok in enumerate(obj.tgt_itos)}
        obj.frozen = True
        return obj


def build_tokenizer(
    tokenizer_type: str,
    train_pairs: List[Tuple[str, str]],
    bpe_vocab_size: int = 8000,
    word_min_freq: int = 2,
) -> BaseSeq2SeqTokenizer:
    """工厂函数：严格仅在 train_pairs 上拟合分词器。"""
    if tokenizer_type == "bpe":
        return SharedBPETokenizer(vocab_size=bpe_vocab_size).fit(train_pairs)
    elif tokenizer_type == "word":
        return WordLevelTokenizer(min_freq=word_min_freq).fit(train_pairs)
    else:
        raise ValueError(f"Unsupported tokenizer_type: {tokenizer_type}")


def load_tokenizer(tokenizer_type: str, path: str | Path) -> BaseSeq2SeqTokenizer:
    if tokenizer_type == "bpe":
        return SharedBPETokenizer.load(path)
    elif tokenizer_type == "word":
        return WordLevelTokenizer.load(path)
    else:
        raise ValueError(f"Unsupported tokenizer_type: {tokenizer_type}")


# ==============================================================================
# 3. PyTorch Dataset、动态 Padding Collate 与 Mask 构造
# ==============================================================================

class TranslationDataset(Dataset):
    """将双语句对预先编码为索引序列，加速训练期 DataLoader 迭代。"""

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        tokenizer: BaseSeq2SeqTokenizer,
        max_seq_len: int = 128,
    ):
        self.raw_pairs = pairs
        self.encoded: List[Tuple[List[int], List[int]]] = []
        for src_text, tgt_text in pairs:
            src_ids = tokenizer.encode_src(src_text, add_special=True)[:max_seq_len]
            tgt_ids = tokenizer.encode_tgt(tgt_text, add_special=True)[:max_seq_len]
            # 若被截断，确保末尾仍以 EOS 结束
            if src_ids[-1] != EOS_ID:
                src_ids[-1] = EOS_ID
            if tgt_ids[-1] != EOS_ID:
                tgt_ids[-1] = EOS_ID
            self.encoded.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.encoded[idx]


def collate_fn(batch: List[Tuple[List[int], List[int]]]) -> Dict[str, torch.Tensor]:
    """
    Batch 内动态 Padding：
    - src: [B, S_max]
    - tgt: [B, T_max]  (包含 <bos> 与 <eos>)
    - src_lengths: [B] (供 RNN pack_padded_sequence 使用)
    - tgt_lengths: [B]
    """
    src_seqs, tgt_seqs = zip(*batch)
    batch_size = len(batch)
    src_lens = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for t in tgt_seqs], dtype=torch.long)

    max_src = int(src_lens.max().item())
    max_tgt = int(tgt_lens.max().item())

    src_padded = torch.full((batch_size, max_src), PAD_ID, dtype=torch.long)
    tgt_padded = torch.full((batch_size, max_tgt), PAD_ID, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
        src_padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_padded[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    return {
        "src": src_padded,
        "tgt": tgt_padded,
        "src_lengths": src_lens,
        "tgt_lengths": tgt_lens,
    }


def create_dataloader(
    pairs: List[Tuple[str, str]],
    tokenizer: BaseSeq2SeqTokenizer,
    batch_size: int = 64,
    shuffle: bool = False,
    max_seq_len: int = 128,
    num_workers: int = 0,
    seed: int = 42,
) -> DataLoader:
    dataset = TranslationDataset(pairs, tokenizer, max_seq_len=max_seq_len)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
    )


# ==============================================================================
# 4. 统一 Attention Mask 构造（约定：True = 允许关注，False = 屏蔽）
# ==============================================================================

def make_src_pad_mask(src: torch.Tensor, pad_id: int = PAD_ID) -> torch.Tensor:
    """
    源序列填充掩码：
    输入 src: [B, S]
    返回 mask: [B, 1, 1, S] (bool)，可广播到多头注意力分数 [B, n_heads, L_q, S]
    """
    return (src != pad_id).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt_in: torch.Tensor, pad_id: int = PAD_ID) -> torch.Tensor:
    """
    目标序列组合掩码（填充掩码 AND 下三角因果掩码）：
    输入 tgt_in: [B, T] (已右移去掉末尾 token 的解码器输入)
    返回 mask: [B, 1, T, T] (bool)
    - 第 t 行只允许关注 <= t 且非 PAD 的位置，彻底杜绝未来词信息泄露。
    """
    B, T = tgt_in.shape
    pad_mask = (tgt_in != pad_id).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
    causal_mask = torch.tril(
        torch.ones((T, T), dtype=torch.bool, device=tgt_in.device)
    ).unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
    return pad_mask & causal_mask
