# 当代人工智能 Lab 4：Seq2Seq 序列生成模型设计与实现

本项目基于官方 **Multi30k（De → En）** 平行语料，从零实现并公平对比了 **RNN 系列（LSTM、GRU、LSTM + Bahdanau Attention）** 与 **完全手写 Transformer 系列（Post-LN、单变量 Pre-LN 消融、Modern Transformer：Pre-LN + RMSNorm + RoPE + SwiGLU）**，并在严格防泄露协议下完成了统一指标评估（BLEU-1/2/4、ROUGE-L、DeBERTa-large BERTScore）与深度可视化分析。

---

## 一、目录结构

```text
.
├── code/
│   ├── config.py                    # 统一实验配置与 P0/P1 超参预设
│   ├── utils.py                     # 随机种子、去重唯一参数统计、计时与 JSON 工具
│   ├── data.py                      # Multi30k 加载、Shared BPE / Word 分词器（仅 train 拟合）、Mask
│   ├── models/
│   │   ├── __init__.py              # 模型工厂函数
│   │   ├── rnn_seq2seq.py           # M1 (Vanilla Bi-LSTM) & M2 (Vanilla Bi-GRU)
│   │   ├── rnn_attention.py         # M3 (Bi-LSTM + Bahdanau Attention)
│   │   ├── transformer.py           # M4 (手写 Post-LN) & M4-PreLN (单变量 Pre-LN 消融)
│   │   └── modern_transformer.py    # M5 (手写 Pre-LN + RMSNorm + RoPE + SwiGLU)
│   ├── decoding.py                  # Batched Greedy Search & Beam Search（含轨迹与注意力导出）
│   ├── trainer.py                   # 统一训练循环、同口径未平滑 NLL、按次早停、Embedding 梯度诊断
│   ├── evaluate.py                  # 统一验证/测试评估（BLEU-1/2/4, SacreBLEU, ROUGE-L, BERTScore）
│   ├── visualize.py                 # 自动生成 5 组论文级高清图表与 Markdown 实证表格
│   ├── train.py                     # 训练、GPU 计时基准 (--benchmark) 与验证集 Beam 调优入口
│   └── smoke_test.py                # 离线 CPU 单元测试（参数对齐、因果零泄露单测、端到端冒烟）
├── requirements.txt                 # Python 依赖清单
├── README.md                        # 本运行说明（仅凭提交包内文件即可完整复现）
└── report.pdf                       # 实验报告（≤8 页，严格沿用官方模板）
```

---

## 二、核心模型矩阵与唯一参数量对齐（Shared BPE 词表 = 8,000）

所有主对照模型开启三方 Weight Tying（源/目 Embedding 与输出头共享权重），按底层张量 `data_ptr()` 去重计数，总参数量精准对齐在 **~6.0M（相对 M4 差异 ≤ ±0.38%）**：

| 编号 | 预设名 (`--exp`) | 架构要点 | 唯一总参数 | 共享 Embedding | 非嵌入主干 | 相对 M4 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **M1** | `m1_lstm` | 2 层 Bi-LSTM + 2 层 LSTM（无 Attention） | 6,000,960 | 2.0480M | 3.9530M | -0.14% |
| **M2** | `m2_gru` | 2 层 Bi-GRU + 2 层 GRU（无 Attention） | 6,032,690 | 2.0480M | 3.9847M | +0.38% |
| **M3** | `m3_lstm_attn` | 2 层 Bi-LSTM + Bahdanau Attention + 2 层 LSTM | 6,010,460 | 2.0480M | 3.9625M | +0.01% |
| **M4** | `m4_transformer` | 完全手写 Standard Transformer（Post-LN, Sinusoidal PE） | 6,009,664 | 2.0480M | 3.9617M | 0.00% |
| **M4-PreLN** | `m4_transformer_preln` | 相对 M4 仅改 Pre-LN（严格单变量对照） | 6,010,688 | 2.0480M | 3.9627M | +0.02% |
| **M5** | `m5_modern_transformer` | 手写 Modern Transformer（Pre-LN + RMSNorm + RoPE + SwiGLU） | 5,996,800 | 2.0480M | 3.9488M | -0.21% |

另附两项生成优化消融预设：
- `m4_transformer_ls0`：关闭 Label Smoothing（$\varepsilon=0.0$ vs $0.1$ 单变量对照）
- `m4_transformer_word`：Word-level 独立词表预处理流水线（与 Shared BPE 的端到端预处理对照）

---

## 三、环境安装与防泄露复现流程

> 以下所有命令**仅依赖提交包内的 `code/` 与 `requirements.txt`**，在项目根目录执行即可完整复现（数据集 `bentrevett/multi30k` 与 BERTScore backbone `microsoft/deberta-large-mnli` 将由 Hugging Face 自动下载缓存，不随代码提交）。

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 运行离线单元测试与冒烟验证（CPU 可在 1 分钟内完成）
验证参数量对齐、Transformer 因果掩码零泄露（`diff == 0.0`）、PAD 零注意力以及端到端训练/解码/绘图闭环：
```bash
python code/smoke_test.py
```

### 3. （可选）实测当前设备单轮与解码耗时基准
```bash
python code/train.py --benchmark
```

### 4. 模型训练（仅使用 `train` 拟合分词器，仅依据 `validation` 早停选优）
```bash
# 方式 A：按批次运行
python code/train.py --batch p0   # 训练 M1 (LSTM), M3 (LSTM+Attn), M4 (Transformer)
python code/train.py --batch p1   # 训练 M2 (GRU), M4-PreLN, M5 (Modern), LS=0 与 Word-level 消融

# 方式 B：训练单个模型（支持 --lr / --dropout / --max-epochs / --eval-bleu-every 等覆写）
python code/train.py --exp m4_transformer
```

### 5. 验证集 Beam Search 超参调优（零重训、不触碰测试集）
```bash
python code/train.py --tune-beam --exp m3_lstm_attn
python code/train.py --tune-beam --exp m4_transformer
python code/train.py --tune-beam --exp m5_modern_transformer
```

### 6. 封存测试集统一评估（BLEU-1/2/4、ROUGE-L、DeBERTa-large BERTScore）
所有模型与超参定型后，在官方 1,000 条 `test` 集上执行一次性统一评估：
```bash
# 主对照表（统一 Greedy 解码 + 导出注意力热力图例句）
for exp in m1_lstm m2_gru m3_lstm_attn m4_transformer m4_transformer_preln m5_modern_transformer m4_transformer_ls0 m4_transformer_word; do
    python code/evaluate.py --exp $exp --split test --beam-size 1
done

# 同权重 Beam Search 测试集对照（替换为第 5 步在验证集选出的最优 k 与 alpha）
python code/evaluate.py --exp m4_transformer --split test --beam-size 3 --length-penalty 0.6 --beam-trace-idx 0
```

> Windows PowerShell 批量评估写法：
> ```powershell
> foreach ($exp in @("m1_lstm","m2_gru","m3_lstm_attn","m4_transformer","m4_transformer_preln","m5_modern_transformer","m4_transformer_ls0","m4_transformer_word")) {
>     python code/evaluate.py --exp $exp --split test --beam-size 1
> }
> ```

### 7. 生成全部论文级图表与 Markdown 实证表格
```bash
python code/visualize.py --results-dir results --fig-dir results/figures
```
输出位于 `results/figures/`：
- `fig1_convergence_efficiency.png`：同口径未平滑 NLL 曲线 + 验证集 BLEU-4 + 训练/解码效率
- `fig2_length_buckets.png`：源句长度分桶 BLEU-4（标注各桶样本数 $N$）
- `fig3_attention_heatmaps.png`：同一测试例句的 RNN+Attention vs Transformer Cross-Attention 热力图
- `fig4_gradient_diagnostics.png`：裁剪前全局梯度范数 + 源位置输入 Embedding 梯度范数 $\|\nabla_{e_i}\mathcal{L}\|_2$
- `fig5_ablations_beam.png`：生成优化消融对比 + Beam Search 候选得分轨迹
- `main_results_table.md` 与 `case_study_table.md`（含自动筛选的 Failure Case）

---

## 四、学术规范声明
1. 严格使用 `bentrevett/multi30k` 官方划分（29,000 / 1,014 / 1,000），未做任何重切或过滤；
2. BPE 与 Word 分词器仅在 `train` 集拟合后冻结；冻结后仅在 `validation` 集统计 OOV 率与平均序列长度；
3. 早停严格按实际执行 `Val BLEU-4` 评估的连续未改善次数计数；
4. 无论训练是否启用 Label Smoothing，用于分析过拟合差距的 `train_eval_nll_loss` 与 `val_nll_loss` / `val_ppl` 统一按未平滑标准交叉熵计算；
5. BERTScore 严格采用 `microsoft/deberta-large-mnli` (`lang="en"`) 默认参数并汇报 Average F1。
