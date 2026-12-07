# 当代人工智能 Lab 4 —— Seq2Seq 模型设计与实现：实验规划与技术方案（修订终稿）

> **适用文档依据**：`当代人工智能作业四.pdf`、`实验报告模板.docx / .pdf`  
> **目标仓库分支**：`https://github.com/belovetlh/Labs-of-Contemporary-Artificial-Intelligence/tree/lab4`  
> **提交截止时间**：`2026年12月31日 23:59`  
> **核心目标**：严格遵守机器学习学术规范（零数据泄露、零调参作弊、结论由实证驱动），在合理且口径统一的参数规模下，完成高质量的 RNN 与 Transformer Seq2Seq 对比研究与深度分析，力争满分。

---

## 一、作业硬性要求与评分标准核对表

| 评分模块 | 权重 | 指导文件核心要求 | 本方案落地保障 |
| :--- | :---: | :--- | :--- |
| **1. 代码实现** | **15 分** | 模型结构合理完整（5）、训练过程规范（5）、代码规范无冗余且附可复现 `README.md`（5） | 模块化 `code/` 架构、清晰注释、固定随机种子；**`README.md` 命令仅凭提交包内 `code/` 即可独立复现** |
| **2. 模型性能** | **10 分** | 综合考虑参数量与性能，**不得盲目卷参数量**，报告中清晰标明参数量 | 先实例化代码按唯一可训练参数实测对齐，控制在 **~6.0M 合理量级**，报告同列总参数、非嵌入参数与相对差异 |
| **3. 实验报告** | **50 分** | 结构完整条理清晰（10）、原理与设置说明充分（10）、结果与可视化分析（15）、**结合实验现象独立思考，严禁只做概念性描述**（15）；**≤ 8 页，不得修改报告模板** | 严格沿用 `实验报告模板.docx` 格式，优先保住主结果表、收敛曲线、句长分桶、真实译例+热力图及失败案例剖析 |
| **4. 创新加分** | **25 分** | ① RNN + Attention 对比；② 手写 Transformer；③ 优化生成质量；④ 实现并对比 RNN/Transformer 更多变体（**需附参考文献**）；⑤ 更好的可视化（注意力热力图、RNN 梯度范数、生成过程可视化等） | **全部 5 项加分点分优先级系统化覆盖**，并在实验报告中对应章节以实证方式呈现 |
| **提交规范** | 红线 | 打包为 `学号_姓名_Seq2Seq.zip`，包含 `code/`、`report.pdf`、`README.md`、`requirements.txt`；**严禁上传数据集和模型权重文件** | `.gitignore` 自动忽略大文件，并在提交前做**干净解压目录全项自检** |

---

## 二、学术诚信与防泄露铁律（Anti-Leakage Protocol）

本实验将以下规则写入代码与实验流程，作为不可逾越的硬性约束：

1. **数据集划分绝对不可修改**：直接加载 Hugging Face `bentrevett/multi30k` 官方划分（`train`: 29,000 / `validation`: 1,014 / `test`: 1,000），严禁合并重切、重采样或过滤测试集样本。
2. **预处理、词表拟合与 OOV 统计边界**：
   - 分词器与词表（无论是 BPE 模型还是 Word-level 词表）**仅允许在 `train` 集文本上拟合构建，完成后即刻冻结**；
   - 冻结后，允许在 `validation` 集上**只读统计 OOV (`<unk>`) 率与平均序列长度**，用于诊断和比较不同预处理方案，但**严禁依据验证集或测试集反向修改词表或做任何数据增强**；
   - `test` 集在整个预处理与研发阶段完全不触碰，留待最终一次性评估。
3. **验证集调参、测试集封存（Strict Held-Out Test）**：
   - 所有超参数调优（学习率、Dropout、Label Smoothing、Teacher Forcing 策略、Warmup 步数）、Early Stopping、最优 Checkpoint 保存，以及解码超参（Beam Size、长度惩罚系数 $\alpha$）的筛选，**100% 仅依据 `validation` 集性能**；
   - **`test` 集全程锁定**，只在全部模型定型并选定各自验证集最优权重后，执行**一次性统一评估**；绝不根据测试集分数回头调参或重新挑选模型。
4. **前向计算零信息泄露**：
   - Transformer Decoder 严格构造下三角因果掩码（Causal Mask）+ 填充掩码（Padding Mask），并通过本地单元测试验证：**扰动第 $t+1$ 步及之后的输入 token 时，第 $t$ 步输出 logits 的变化严格为 `0`**；
   - RNN Decoder 严格单向自回归，绝不使用双向解码器；
   - 损失函数忽略 `<pad>` 位（`ignore_index=PAD_ID`），且目标标签严格右移错位（预测 `tgt[:, 1:]`）。
5. **公平对照与评估口径一致**：
   - 所有模型共享相同随机种子（`seed=42`）、相同评测脚本与相同自然文本还原逻辑；
   - 无论训练时是否启用 Label Smoothing，**用于比较泛化与过拟合差距的 `train_eval_nll_loss`（固定训练子集，eval 模式、真实目标前缀）与 `val_nll_loss` / `val_ppl` 均统一使用未平滑标准交叉熵（`label_smoothing=0.0`，按非 PAD token 平均）计算**；且 **PPL 仅在同一分词器内部对比**（Word 与 BPE 的 token 单位不同，跨分词对比统一使用自然文本 BLEU、ROUGE-L 与 BERTScore）；
   - 不刻意压低 Baseline 调参质量，每个模型均在验证集上调至其合理最优状态。

---

## 三、任务定义与数据预处理设计

### 3.1 翻译方向确认：德译英（De → En）
- **依据**：指导文件第 3 页指出“约 29,000 个英文描述作为训练集”，第 6 页给出的官方 BERTScore 计算脚本明确指定：
  ```python
  P, R, F1 = score(
      cands,
      refs,
      model_type="microsoft/deberta-large-mnli",
      lang="en",
      verbose=True,
  )
  ```
- **结论**：源语言设为德语（`de`）、目标语言设为英语（`en`），保证模型生成的英文译文与 `microsoft/deberta-large-mnli` (`lang="en"`) 完全匹配。

### 3.2 分词与词表策略（附端到端预处理对照）
德语存在大量长复合词（如 `Fußballspieler`、`Sonnenbrille`）与复杂变格，传统 Word-level 词级分词在 2.9 万句规模下容易产生高比例 `<unk>`。相比仅在输入端用字符 n-gram 求和构造词向量的 **fastText**（难以支持 Decoder 的开放词表生成），**BPE（Byte Pair Encoding）** 通过统计频率将生僻词切分为不重叠的常见子词序列，**同时解决了编码端的语义泛化与解码端的新词拼装生成问题**。

- **主实验统一方案（方案 A）：Shared BPE Subword（`vocab_size = 8,000`）**
  - 使用 `tokenizers` 库，**仅在 `train` 集的德语 + 英语语料上训练并冻结**共享 BPE 模型；
  - 特殊 Token：`[PAD]=0`, `[BOS]=1`, `[EOS]=2`, `[UNK]=3`；
  - 选型动机：德英共享拉丁字母、数字及大量同源词/专有名词，共享词表既能显著减少 Embedding 参数占比，又能促进跨语言表示对齐；`8,000` 在 2.9 万句语料上兼顾切分粒度与子词训练充分度。
- **对比方案（方案 B，P1 消融）：Word-level 词级分词**
  - 基于基础正则/标点切分，**仅在 `train` 集上分别构建并冻结**德语、英语独立词表（`min_freq = 2`）；
  - **严谨对照声明**：由于方案 A 与方案 B 同时改变了**切分粒度、词表是否共享、Embedding 参数分配以及平均序列长度**，报告中将其明确定位为**“两套预处理方案的端到端对比”**，并同步完整列出两套方案的**词表大小、唯一总参数量、非嵌入参数量、验证集 OOV 率与平均序列长度**，不做过度单一归因。

### 3.3 批处理与长度处理
- 使用 PyTorch `DataLoader` + 自定义 `collate_fn` 实现 **Batch 内动态 Padding**；
- 训练集按 epoch 随机打乱（`shuffle=True`），验证集与测试集保持原始固定顺序（`shuffle=False`），便于不同模型逐句对齐做 Case Study。

---

## 四、模型架构矩阵、参数口径统一与实验优先级

### 4.1 统一参数量计数口径与合理规模定位
- **为什么选择 ~6.0M 合理量级**：Multi30k 训练集仅 29,000 条短句（总词数不足 40 万），盲目套用原版 Transformer-Base（~65M）既违背“不卷参数量”要求又极易过拟合；压至 1M 以下则 RNN 隐藏状态容量不足。**~6.0M 量级**（配合 **Weight Tying** 源/目标 Embedding 与输出头三方权重共享）是 Multi30k 经典复现中兼顾泛化与参数效率的合理区间。
- **统一计数口径（杜绝数字打架）**：
  1. **不以文档草算拍板，而以代码实例化实测为准**：所有模型实现后，运行统一校验脚本，按**唯一可训练参数去重计数**（按张量 `data_ptr()` / 对象 ID 去重，确保 Weight Tying 共享权重只计一次）；
  2. 以 **M4（手写 Standard Transformer）** 为参考基准（约 `6.0M` 唯一总参数，其中共享 Embedding 占 `8000 × 256 ≈ 2.05M`，非嵌入主干约 `3.95M`），微调其余模型的隐藏维度 / FFN 宽度使其唯一总参数量尽量贴近主基线；
  3. 报告主表中透明披露每个模型的**唯一总参数量、非嵌入（主干）参数量、以及相对 M4 主基线的百分比差异**。

### 4.2 分批优先级模型矩阵（P0 核心必达 + P1 变体与独立变量对照）

| 批次 | 编号 | 模型名称 | 架构细节与对照定位 | 初始维度草案（待实例化后微调对齐） |
| :---: | :---: | :--- | :--- | :--- |
| **P0** | **M1** | **Vanilla RNN (LSTM)** | 双向 2 层 LSTM Encoder + 状态投影桥接 + 单向 2 层 LSTM Decoder（仅用首尾终态传递语义）。**基础必做 Baseline** | `vocab=8000 (shared)`, `emb=256`, `hid=256`, `layers=2`, Weight Tying |
| **P0** | **M3** | **RNN (LSTM) + Attention** | 双向 2 层 LSTM Encoder + **Bahdanau (Additive) Attention** + 单向 2 层 LSTM Decoder（每步检索全序列隐状态）。**加分项 ① + ⑤** | `vocab=8000`, `emb=256`, `hid≈248`, `layers=2`, `attn_dim≈248`, Weight Tying |
| **P0** | **M4** | **Handcrafted Transformer (Post-LN)** | **完全手写实现**：Sinusoidal PE + MHA + ReLU FFN + Residual + Post-LN；支持导出每层 Cross-Attention 权重。**基础必做 + 加分项 ② + ⑤** | `vocab=8000`, `d_model=256`, `n_heads=4`, `enc=3`, `dec=3`, `d_ff=512`, Weight Tying（主基准 ~6.0M） |
| **P1** | **M2** | **Vanilla RNN (GRU)** | 双向 2 层 GRU Encoder + 单向 2 层 GRU Decoder（无 Attention）。**相近参数预算下的 RNN 门控架构对照（LSTM vs GRU，加分项 ④）** | `vocab=8000`, `emb=256`, `hid≈296`, `layers=2`, Weight Tying |
| **P1** | **M4-PreLN** | **Handcrafted Transformer (Pre-LN)** | 相对 M4 **仅修改 LayerNorm 位置（Post-LN → Pre-LN + Final LN）**，其余结构与超参完全一致。**单变量归因 Pre-LN 稳定性的干净对照** | 与 M4 完全相同维度（参数量几乎完全一致） |
| **P1** | **M5** | **Modern Transformer（组合变体）** | 相对 M4 升级现代架构组合：**Pre-LN + RMSNorm + RoPE + SwiGLU**。定位为**现代架构组合变体整体评估（加分项 ④）** | `d_model=256`, `n_heads=4`, `enc=3`, `dec=3`, **SwiGLU `d_ff` 从 `336/344`（≈ $\frac{2}{3}\times 512 \approx 341$）起算使 FFN 等参**，实测微调 |

> **每组对照能回答什么（严格避免过度归因）**：
> - `M1 vs M4`：相近参数预算下，经典 Vanilla RNN 与手写标准 Transformer 的架构综合对比；
> - `M1 vs M3`：**相近参数预算下的架构对照**——检验在总参数规模相近时（隐藏维度微调以维持等预算），引入 Attention 的 LSTM 在整体质量、长句表现与梯度传递上相比 Vanilla LSTM 的表现差异；
> - `M1 vs M2`：**相近参数预算下的架构对照**——比较在总参数规模相近时，LSTM 与 GRU 两种循环门控单元的性能与效率；
> - `M4 vs M4-PreLN`：**严格单变量对照**——维度与参数几乎一致，仅改变 LN 位置，检验 Pre-LN 对 Transformer 训练稳定性与收敛速度的独立影响；
> - `M4 / M4-PreLN vs M5`：评估现代大模型组件组合（RMSNorm + RoPE + SwiGLU）在中小规模翻译任务上的整体收益（明确说明 M5 为组合变体，不强行将收益归因于其中某单个模块）。

### 4.3 参考文献储备（支撑原理章节与加分项 ④）
1. Sutskever I., Vinyals O., Le Q. V. *Sequence to Sequence Learning with Neural Networks*. NeurIPS, 2014. (Vanilla LSTM Seq2Seq)
2. Cho K., et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP, 2014. (GRU)
3. Bahdanau D., Cho K., Bengio Y. *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR, 2015. (Additive Attention)
4. Luong M.-T., Pham H., Manning C. D. *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP, 2015. (Multiplicative Attention)
5. Sennrich R., Haddow B., Birch A. *Neural Machine Translation of Rare Words with Subword Units*. ACL, 2016. (BPE)
6. Vaswani A., et al. *Attention Is All You Need*. NeurIPS, 2017. (Standard Transformer)
7. Xiong R., et al. *On Layer Normalization in the Transformer Architecture*. ICML, 2020. (Pre-LN vs Post-LN)
8. Zhang B., Sennrich R. *Root Mean Square Layer Normalization*. NeurIPS, 2019. (RMSNorm)
9. Shazeer N. *GLU Variants Improve Transformer*. arXiv:2002.05202, 2020. (SwiGLU)
10. Su J., et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing, 2024. (RoPE)

---

## 五、训练策略、算力实测预算与消融设计

### 5.1 实测先行与分批调度策略（拒绝拍脑袋估时）
在 Kaggle 目标 GPU（T4 / P100）上正式开跑全量实验前，**先执行一次快速计时基准（`--benchmark`）**：
1. 实测 **M1（Vanilla LSTM）** 和 **M4（Handcrafted Transformer）** 各跑 **1 个完整 epoch** 的训练耗时；
2. 实测 **1 次完整验证集（1,014 句）批量自回归解码（Batched Greedy Decoding）** 的耗时；
3. 根据实测单轮耗时决定 `eval_bleu_every`（验证集 Batched Greedy BLEU-4 的评估间隔，例如每 1 轮或每 2 轮评估一次），并按 **P0 → 同权重 Beam 对比 → P1** 顺序推进，确保核心实验稳妥交付、算力可控。

### 5.2 统一训练引擎、早停计数规则与日志规范
所有模型共享同一套 `Trainer`，每个 epoch 严格记录并持久化到 `results/<exp_name>/history.json`：
- `epoch_time_sec`（单轮纯训练时间）与 `total_train_time_sec`
- `train_opt_loss`（实际训练优化目标损失，受 Dropout、Label Smoothing 及 Teacher Forcing 策略影响，按非 PAD token 平均）
- **`train_eval_nll_loss`（同口径训练评估损失）**：在 `eval()` 模式下、使用真实目标前缀（100% Teacher Forcing）与**未平滑标准 NLL（`label_smoothing=0.0`）**，在一个**固定抽样的训练子集**（如 `N=1,014` 句，与验证集规模相同）上按非 PAD token 平均计算；与 `val_nll_loss` 处于完全一致的数学口径，专门用于严格衡量过拟合差距
- `val_nll_loss` 与 `val_ppl`（`eval()` 模式、真实目标前缀、未平滑标准 NLL，按非 PAD token 平均；**PPL 仅在同一分词器内部对比**）
- `val_bleu4`（每 `eval_bleu_every` 轮执行一次验证集 Batched Greedy 解码计算 BLEU-4，非评估轮次记为 `null`）
- **早停（Early Stopping）与最佳 Checkpoint 规则**：
  - `patience` 严格按**连续未刷新最佳 `val_bleu4` 的实际评估次数**计数（而非按总 epoch 数计数）；
  - 未执行 BLEU 评估的轮次**跳过早停计数且不更新最佳 Checkpoint**；仅在实际执行 BLEU 评估后才判断是否刷新最佳权重或累加 `no_improve_evals`（例如当 `eval_bleu_every=1` 时 `patience_evals=7` 对应 7 轮；当 `eval_bleu_every=2` 时可根据预算设为 `patience_evals=5` 对应 10 轮，所有配置均在日志中显式记录）。
- `grad_norm_mean` / `grad_norm_max`（梯度裁剪前的全局 L2 梯度范数）

### 5.3 差异化超参起点与验证集调优范围

| 超参数 | RNN 系列（M1 / M2 / M3） | Transformer 系列（M4 / M4-PreLN / M5） |
| :--- | :--- | :--- |
| **优化器** | `AdamW (betas=(0.9, 0.999), weight_decay=1e-4)` | `AdamW (betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-2)` |
| **学习率 & 调度** | `lr ∈ {1e-3, 5e-4}` + `ReduceLROnPlateau` 或 Cosine | `lr ∈ {5e-4, 3e-4}` + **Linear Warmup (2~3 epoch) + Cosine Decay** |
| **Dropout** | `{0.2, 0.3}` | `{0.1, 0.2, 0.3}` |
| **Label Smoothing** | 主实验默认先定统一基准，另做 `0.0 vs 0.1` 单变量消融 | 同左（过拟合对比与 PPL 统一按同口径未平滑 NLL 计算） |
| **梯度裁剪** | `max_norm = 1.0` | `max_norm = 1.0` |
| **Teacher Forcing** | 固定策略（如 `1.0` 或 `0.5`，可在验证集对比 `1.0 vs 0.5`） | `1.0`（因果掩码并行训练） |
| **Batch Size / Epochs / 早停** | `batch_size = 64`（或 128），`max_epochs = 35~40`，早停按实际 BLEU 评估次数计数（如 `patience_evals = 7` @ every=1 或 `5` @ every=2） | `batch_size = 64`（或 128），`max_epochs = 45~50`，早停按实际 BLEU 评估次数计数（如 `patience_evals = 8` @ every=1 或 `5` @ every=2） |

### 5.4 生成质量优化消融清单（加分项 ③，按性价比排序）
1. **【P0 零重训成本・最干净单变量】Greedy Search vs Beam Search（带长度惩罚）**：
   - 直接复用已训练好的同一份最优 Checkpoint（M3、M4 等），在**验证集**上搜索 `beam_size ∈ {1, 3, 5}` 与长度惩罚 $\alpha \in \{0.6, 0.8, 1.0\}$：
     $$\text{score}(Y) = \frac{\log P(Y)}{((5 + |Y|) / 6)^\alpha}$$
   - 同步记录解码耗时权衡，定型后在测试集单次评估。
2. **【P1 单变量正则化消融】Standard Cross-Entropy ($\varepsilon=0.0$) vs Label Smoothing ($\varepsilon=0.1$)**：
   - 保持其余结构与超参完全不变，使用同口径未平滑 NLL 观察 `train_eval_nll_loss` / `val_nll_loss` / `val_ppl`、BLEU-4 及最终测试集指标的影响。
3. **【P1 端到端预处理对照】Word-level vs Shared BPE (8k)**：
   - 在同一模型家族（如 M4 或 M3）上对比两套完整预处理流水线，透明披露词表大小、参数量、验证集 OOV 率与平均序列长度；**因 Word 与 BPE 的 token 单位不同，两者的 PPL 各自独立解读、不直接跨分词比较，最终翻译质量统一通过自然英文上的 BLEU-1/2/4、ROUGE-L 与 BERTScore 对比**。

---

## 六、测试集统一评估协议与主结果表设计

全部模型训练与验证集选优定型后，**一次性**在 1,000 条 `test` 集样本上运行 `evaluate.py`：

### 6.1 统一指标口径（严格对齐指导文件）
- **文本规范化**：所有模型预测统一还原为自然英文字符串（去除 `<bos>/<eos>/<pad>`，BPE 正确还原词边界），确保不同分词方案在完全一致的自然英文层面比较。
- **BLEU-1、BLEU-2、BLEU-4**：统一采用 `nltk.translate.bleu_score.corpus_bleu`（权重分别为 `(1,0,0,0)`、`(0.5,0.5,0,0)`、`(0.25,0.25,0.25,0.25)`，并在代码中固定分词口径，同时辅以 `sacrebleu` 复核 BLEU-4，报告中透明说明）。
- **ROUGE-L**：`rouge_score.rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)` 平均 F1。
- **BERTScore（Average F1）**：严格执行指导文件第 6 页指定代码与默认参数：
  ```python
  P, R, F1 = score(
      cands, refs,
      model_type="microsoft/deberta-large-mnli",
      lang="en",
      verbose=True,
  )
  avg_f1 = F1.mean().item()
  ```

### 6.2 预先设计的主结果表格式（报告核心定量表）
> **口径约定**：主表统一采用 **Greedy 解码**以纯净反映模型架构本身差异；**Beam Search 收益**使用同一份 Checkpoint 单独成表列出。

| 模型 | 唯一总参数 (M) | 非嵌入参数 (M) | 相对 M4 差异 | 单轮耗时 (s) | 最佳轮次 | Val BLEU-4 | Test BLEU-1 | Test BLEU-2 | Test BLEU-4 | Test ROUGE-L | Test BERTScore (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M1: Vanilla LSTM | — | — | — | — | — | — | — | — | — | — | — |
| M2: Vanilla GRU | — | — | — | — | — | — | — | — | — | — | — |
| M3: LSTM + Attention | — | — | — | — | — | — | — | — | — | — | — |
| M4: Transformer (Post-LN) | — | — | 0.0% | — | — | — | — | — | — | — | — |
| M4-PreLN: Transformer (Pre-LN) | — | — | — | — | — | — | — | — | — | — | — |
| M5: Modern Transformer | — | — | — | — | — | — | — | — | — | — | — |

---

## 七、可视化与实证分析规划（以“待检验问题”驱动，拒绝结论先行）

针对指导文件**“不得只做概念性描述，必须结合实验现象进行论证”**的要求，所有图表均围绕明确的**可检验研究问题**设计，如实呈现并解释实测现象（包括持平或反常结果）：

1. **图 1：训练与验证收敛动态及计算效率对比**
   - **待检验问题**：在相近参数预算下，RNN 系列与 Transformer 系列的训练速度、同口径过拟合程度（`train_eval_nll_loss` vs `val_nll_loss` 差距）以及 `Val BLEU-4` 收敛轨迹存在哪些实测差异？Pre-LN 相比 Post-LN 是否体现出更稳定的早期收敛？
   - **图表内容**：左/中图同绘**同口径未平滑 NLL（`eval()` 模式固定训练子集 `train_eval_nll_loss` vs 验证集 `val_nll_loss`，均按非 PAD token 平均）**与 `Val BLEU-4` 曲线；右图对比单 epoch 训练耗时与测试集批量解码吞吐量（sentences/s）。
2. **图 2：不同架构在各源句长度区间下的性能变化**
   - **待检验问题**：引入 Attention 或改用 Transformer 后的 BLEU 收益，是否随源句长度增加而扩大？
   - **图表内容**：将 1,000 条测试句按德语词数分桶（如 `≤8`, `9–12`, `13–16`, `≥17`），**在横轴或图例明确标注每个桶的样本数 $N$**，绘制各模型的分桶 BLEU-4 曲线；无论曲线呈现扩大、持平还是极长桶波动，均结合样本量与架构机制如实解释。
3. **图 3：注意力对齐热力图（M3 vs M4/M5）**
   - **待检验问题**：RNN+Attention 与手写 Transformer 的 Cross-Attention 在处理德英词序重排（如动词后置）时，学到的软对齐模式有何异同？
   - **图表内容**：针对 Case Study 中的同一代表性例句，并排绘制 M3 的 Bahdanau Attention 权重矩阵与 M4（及 M5）Decoder 最后一层平均 Cross-Attention 矩阵，与译文输出逐词对照分析。
4. **图 4：RNN 梯度范数诊断（统一严格测量口径）**
   - **待检验问题**：在相同输入句与相同损失下，Vanilla 双向 LSTM 与 LSTM+Attention 将损失梯度回传至源句不同位置输入时的敏感度分布有何差异？训练期梯度范数波动表现如何？
   - **严格测量口径（避免测错对象）**：
     - **空间位置梯度图**：取同一批非短测试/验证句，使用**完全相同的未平滑 NLL 损失**，统一计算损失对**每个源位置输入 Embedding 向量 $e_i$ 的梯度 L2 范数 $\|\nabla_{e_i} \mathcal{L}\|_2$**（严格排除 `<pad>` 位置，按相对位置或绝对位置聚合统计，并在图注写明精确测量对象）。该口径对 Vanilla 双向 LSTM（经首尾终态回传）与 LSTM+Attention（经终态 + 注意力路径回传）均有效且物理含义完全一致；
     - **训练过程梯度图**：绘制各模型训练期裁剪前全局梯度 L2 范数随 epoch 变化曲线。
5. **图 5：生成优化消融对比 & Beam Search 候选路径可视化**
   - **待检验问题**：Beam Search（同 Checkpoint）、Label Smoothing 与 Word/BPE 预处理分别带来多大的质量变化与延迟开销？Beam Search 在具体句子上是如何改变选词路径的？
   - **图表内容**：消融收益对比图 + 1 条具体样本在 Greedy vs Beam Search（`k=3`）下的候选对数概率演进示意。
6. **Case Study 表：代表性成功例句 + 失败案例（Failure Case）**
   - 精选 **2~3 条典型例句**并排展示 Source / Reference / M1 / M3 / M4（及 M5）输出，明确标注具体漏译、重复或错译片段（其中 1 条与图 3 热力图直接联动）；
   - 专门保留 **1 条“改进后依然译错”的短例（Failure Case）**（例如少见专有名词、细粒度动作歧义或复合场景），用于第 6 章讨论当前模型与数据规模的真实局限性。

---

## 八、工程目录结构、分支管理、复现与报告篇幅规划

### 8.1 代码仓库结构

```text
lab4/
├── code/                        # 课程提交核心源代码目录（可完全独立运行）
│   ├── config.py                # 统一超参配置与实验预设（M1~M5、M4-PreLN 与消融）
│   ├── utils.py                 # 随机种子、唯一参数量去重统计、日志与计时工具
│   ├── data.py                  # 数据加载、Word/BPE 分词器（仅 train 拟合冻结）、DataLoader & Mask
│   ├── models/
│   │   ├── __init__.py          # 模型工厂函数与参数量自动校验报告
│   │   ├── rnn_seq2seq.py       # M1 (LSTM) & M2 (GRU)
│   │   ├── rnn_attention.py     # M3 (LSTM + Bahdanau Attention)
│   │   ├── transformer.py       # M4 (手写 Post-LN) & M4-PreLN (单变量 Pre-LN 切换)
│   │   └── modern_transformer.py# M5 (手写 Pre-LN + RMSNorm + RoPE + SwiGLU)
│   ├── decoding.py              # Batched Greedy Search & Beam Search（支持导出轨迹与注意力）
│   ├── trainer.py               # 统一训练循环、未平滑 Val NLL/PPL、Early Stopping、梯度统计
│   ├── evaluate.py              # 测试集统一评估（BLEU-1/2/4, ROUGE-L, BERTScore）与长度分桶
│   ├── visualize.py             # 自动生成全部高清图表与 Case Study 汇总表
│   ├── train.py                 # 单模型/批量实验 & --benchmark 实测计时 CLI 入口
│   └── smoke_test.py            # 本地 CPU 冒烟测试（维度校验、因果掩码零泄露单测、参数量核对）
├── notebooks/
│   └── kaggle_run_all.ipynb     # 个人 Kaggle GPU 辅助运行脚本（方便云端训练，非提交包必需依赖）
├── EXPERIMENT_PLAN.md           # 本实验规划文档（留存 GitHub）
├── README.md                    # 完整运行说明：全部复现命令仅凭提交包内 code/ 即可独立执行
├── requirements.txt             # 依赖清单
├── .gitignore                   # 严格忽略 data/、checkpoints/、*.pt、*.pth、*.bin 等
└── report/                      # 报告撰写工作区（最终导出 report.pdf 至提交包根目录）
```

### 8.2 GitHub `lab4` 独立分支管理规范
- 仓库 `https://github.com/belovetlh/Labs-of-Contemporary-Artificial-Intelligence` 采用**各实验平级独立分支**结构（`main` 仅含说明文档，`lab1` / `lab2` / `lab3` 各自独立保存当次实验文件）；
- 本地直接初始化独立 `lab4` 分支并关联 `origin`，只存放本次 Lab 4 文件，通过 `.gitignore` 严防数据集、缓存和模型权重进入版本库。

### 8.3 课程提交包自包含复现与提交前自检清单
- 最终提交压缩包 `学号_姓名_Seq2Seq.zip` **仅包含**：`code/`、`report.pdf`、`README.md`、`requirements.txt`；
- **`README.md` 必须做到自包含**：提供的全部 CLI 命令（安装依赖、运行 `smoke_test.py`、通过 `python code/train.py ...` 训练模型、通过 `python code/evaluate.py ...` 统一评估、通过 `python code/visualize.py ...` 出图）**仅依赖压缩包内文件即可端到端跑通**，不依赖包外的 Kaggle Notebook；
- **提交前必须执行的干净解压自检**：
  1. 将生成的 `学号_姓名_Seq2Seq.zip` 解压到一个全新空目录；
  2. 核对目录中**零数据集缓存、零模型权重（`.pt/.pth/.bin`）、零冗余临时文件**；
  3. 在解压目录按 `README.md` 命令走一遍冒烟测试与评估脚本入口校验；
  4. 核对 `report.pdf` 页数 **≤ 8 页** 且完全未修改 [实验报告模板.docx](file:///E:/当代人工智能/lab4/实验报告模板.docx) 的既有排版格式。

### 8.4 分阶段协作执行路线
- **Phase 1（当前）**：终审本修订版规划文档并确认定稿。
- **Phase 2（仓库初始化 + 本地边写边讲 + 单元测试）**：
  - 初始化本地 `lab4` 分支、`.gitignore`、`requirements.txt`；
  - 逐模块编写 `code/`，**每完成一个核心模块先讲解代码实现与张量流转**，再推进下一个；
  - 运行 `smoke_test.py` 验证：① 所有模型维度与前向/反向无误；② 因果掩码零泄露单元测试通过；③ 打印 M1–M5 & M4-PreLN 的**精确唯一总参数量与非嵌入参数量**并最终定稿各模型维度。
- **Phase 3（Kaggle GPU 计时校准 + 分批实验）**：
  - 先跑 `--benchmark` 实测 M1/M4 单轮训练与验证集批量解码耗时；
  - 执行 **P0 批次**（M1、M3、M4 + 同权重 Greedy/Beam 对比）；
  - 按实测预算执行 **P1 批次**（M2、M4-PreLN、M5 + Label Smoothing 与 Word/BPE 消融）；
  - 全部定型后一次性运行 `evaluate.py` 完成测试集统一评估（含 DeBERTa-large BERTScore）与 `visualize.py` 出图，拉回轻量 `results/`（JSON/CSV/PNG）。
- **Phase 4（结果复盘、报告撰写与提交）**：结合实测数据与失败案例撰写 ≤8 页 `report.pdf`，推送 `lab4` 分支至 GitHub，完成解压目录自检并提交坚果云。

### 8.5 报告 8 页篇幅预算与优先级（不贪多，保高信息密度）
- **核心必保内容（优先级最高）**：主结果定量表（含参数量与效率）、Train/Val 收敛曲线、按句长分桶分析（标明样本数 $N$）、1–2 条代表性例句 + 联动注意力热力图、梯度范数统一口径分析、1 条改进后仍译错的 Failure Case 与局限性讨论；次要扩展消融以精炼小表呈现，绝不挤破 8 页红线。
- **章节分配**：
  - **第 1–2 页**：标题信息 + 1 实验目的 + 2 实验环境 + 3 实验原理（问题定义、RNN/Attention、手写 Transformer、Modern 变体、解码原理）
  - **第 3 页**：4 实验方法（防泄露协议、预处理、唯一参数量对齐表、核心实现摘要与超参表）
  - **第 4–5 页**：5.1 定量结果（主结果表 + Beam Search 表 + 消融表）+ 5.2 图 1 收敛与效率曲线 + 图 2 句长分桶分析
  - **第 6–7 页**：5.2 图 3 注意力热力图（联动 Case Study 例句）+ 图 4 源位置输入 Embedding 梯度范数图 + 典型译例与 Failure Case 剖析
  - **第 8 页**：6 讨论（实证总结两类模型优劣与失败案例揭示的局限性）+ 7 实验总结 + 参考文献

---

## 九、最终拍板核对汇总

| 决策项 | 修订后定稿方案 | 状态 |
| :--- | :--- | :---: |
| **1. 模型矩阵与分批策略** | **P0**：M1 (LSTM)、M3 (LSTM+Attn)、M4 (手写 Post-LN Transformer) + 同权重 Greedy/Beam；**P1**：M2 (GRU)、M4-PreLN (单变量对照)、M5 (Modern 组合变体) + 消融；Kaggle 先计时实测再排满预算 | ✅ 已修订 |
| **2. 参数量统一口径** | 取消草算拍板，以代码实例化后**唯一可训练参数去重计数**为准（参考基准 M4 ~6.0M；M5 SwiGLU `d_ff` 从 `336/344` 起算）；报告同列总参数、非嵌入参数与相对差异 | ✅ 已修订 |
| **3. 预处理与 OOV 边界** | 分词器与词表仅在 `train` 拟合后冻结；冻结后在 `valid` 统计 OOV 率与平均句长；Word vs BPE 明确作端到端预处理对照并补报全套元信息 | ✅ 已修订 |
| **4. 评估与可视化严谨性** | 主表统一 Greedy，Beam 另列；验证 Loss/PPL 统一未平滑 NLL；图题全改为待检验问题，分桶标 $N$，梯度图统一测输入 Embedding 梯度范数；Case Study 含 Failure Case | ✅ 已修订 |
| **5. GitHub 与自包含提交** | 独立 `lab4` 分支 + 严格 `.gitignore`；`README.md` 命令仅凭提交包 `code/` 即可完整复现，提交前做干净解压目录自检 | ✅ 已修订 |
