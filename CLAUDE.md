# 项目：细胞类型特异性预测中的收缩偏差

硕士论文项目（FU Berlin，生物信息学方向，**无湿实验**）。研究的是调控序列设计领域一个被忽略的测量问题。

## 研究问题

这个领域的所有方法都优化 **MinGap**（目标细胞活性 − 非目标细胞活性最大值），但报告的精度是**逐细胞分量**的精度。这两个数不一样，差距很大。

## 已确立的结果（可信，已验证）

### 第一章：组合损失约 21%

Malinois 在 Gosai 留出集（chr 7/13）上。两组参考数字：

**preds.tsv 子样本（n = 10,000，第一/二章统计的基础，含 bootstrap CI）：**

| 量 | Pearson r | 95% CI |
|---|---|---|
| K562 活性 | 0.884 | [0.876, 0.893] |
| HepG2 活性 | 0.891 | [0.883, 0.897] |
| SKNSH 活性 | 0.880 | [0.871, 0.889] |
| K562 MinGap | 0.701 | [0.685, 0.718] |
| HepG2 MinGap | 0.693 | [0.676, 0.709] |
| SKNSH MinGap | 0.701 | [0.685, 0.717] |

**全测试集（n = 60,055，第三章消融的参照 C）：**

| 量 | Pearson r |
|---|---|
| K562 活性 | 0.884 |
| HepG2 活性 | 0.888 |
| SKNSH 活性 | 0.879 |
| K562 MinGap | 0.710 |
| HepG2 MinGap | 0.690 |
| SKNSH MinGap | 0.705 |

两组均含 test-time RC 平均（proto-tools 内部默认行为，见 `inference.py:264`）。HepG2 活性差异最大（0.891 vs 0.888），因子样本偏差。第三章消融在全集上评估，以全集数字为准。

相对下降 −20.7% / −21.7% / −20.7%（10K 子样本）。置信区间不重叠。

**管线已验证**：单细胞 r 复现了 Gosai 原文报告的 ≈0.88。这是所有后续结论的前提，任何改动后都要重新确认这个数。proto-tools 的 RC 平均是默认行为，第三章训练脚本的最终测试评估同样使用 TTA 以保持一致。

### 机制：特异性被系统性压缩

- 误差与信号相关：组合量 −0.70 到 −0.73，单细胞量 −0.57 到 −0.59
- 预测 MinGap 的 SD = 0.474，实测 = 0.679（只有真实跳动的 70%）
- MinGap 信号 SD 是单细胞活性的 62%（0.679 对 1.095）
- 信号加独立噪声模型预测 r ≈ 0.81，实测 0.69–0.70，**残差 −0.11 三个细胞一致**

### 已排除的三个替代解释

1. **不是误差累积**：三细胞预测误差正相关（+0.51 到 +0.62），做差时误差部分抵消；组合量误差 SD（0.456–0.508）比单细胞的（0.468–0.541）还小
2. **不完全是算术**：见上面的 −0.11 残差
3. **不是赢者诅咒**：非目标最大值的预测比实测**偏低** 0.071–0.097（单细胞偏差近零）。因为预测欠分散，两个收缩估值取最大仍低于两个真值取最大。max 是收缩的放大器，不是额外误差源

### 第二章：事后重组无法恢复（阴性，干净）

5 折交叉拟合，n = 10,000。**前提**：相关系数对最终分数的单调线性变换不变，所以"把预测 SD 放大回去"收益恒为零；只有改变分量如何组合才可能有用。

| 方法 | Spearman | 对 raw 的增益 95% CI |
|---|---|---|
| raw（当前做法） | 0.649 | — |
| 逐细胞线性校准 | 0.648 | [−0.001, +0.001] |
| 平滑最大值 | 0.650 | [−0.001, +0.004] |
| 线性重组合 | 0.626 | [−0.030, −0.016] |
| 加非线性特征 | 0.651 | [+0.001, +0.005] |

逐细胞校准无效可预判：三细胞回归斜率几乎相同（1.087 / 1.081 / 1.061），斜率相同时在 MinGap 上退化成纯缩放。线性重组合**显著更差**说明 max 非线性是有用信息。最后一行 CI 不跳零但增益 +0.002，**没有实际意义**。

## 第三章：有方向，结论还不成立

双臂消融，除训练目标外完全一致（同骨干、同参数量、同优化器、同批次、同种子、同数据、同损失，目标都 z-score）：

- `compose`：3 输出 = 逐细胞 log2FC，事后做差
- `direct`：3 输出 = 三个 MinGap 本身

v2（反向互补增强 + LR 衰减 + 耐心 6 + 上限 40 epoch + 3 种子）：

| | 均值 Pearson | 均值 Spearman |
|---|---|---|
| compose | 0.323 | 0.314 |
| direct | **0.430** | **0.416** |

直接训练胜出 +0.107 / +0.102，三细胞方向一致，种子 SD ±0.002–0.015。

### 为什么不能下结论

**compose 臂单细胞活性只到 r = 0.662 / 0.686 / 0.701，Malinois 是 0.88。** 对比坐在错的精度区间上。参系：Malinois 组合后 MinGap = 0.699，本项目最好的 direct 臂只有 0.430。

关键证据：增强和调度把 direct 臂从 0.402 提到 0.430，却**完全没改善** compose 臂的单细胞精度（v1 的 0.661/0.689/0.701 对 v2 的 0.662/0.686/0.701）。这指向容量/架构天花板，不是训练程序问题。

**所以：不要继续调 `train_arms_v2.py` 里那个 CNN。** 那等于重做 Gosai 的超参搜索。

### 第三章公平消融（Malinois 架构，进行中）

用 **Malinois 自己的架构（BassetBranched, 4.1M 参数）**做双臂对比，从 Gosai 预训练 checkpoint 微调：

- **Arm A (compose)**：微调于逐细胞 log2FC 目标，事后做差得 MinGap
- **Arm B (direct)**：微调于 MinGap 目标
- **C (reference)**：预训练 Malinois 原样，已测，不重跑

boda2 是 MIT 许可、代码公开：https://github.com/sjgosai/boda2。checkpoint 镜像：https://github.com/harrisonliba/Malinois

#### 损失函数：L1KLmixed → plain L1

Gosai checkpoint 使用 `L1KLmixed(alpha=1, beta=5)`。KL 项对 3 个输出做 `log_softmax` 后计算 KL 散度，把输出当作细胞类型上的分布。**对 MinGap 目标无效：**

- beta=5 意味着 KL 项占总损失权重的 83%（5/6）
- KL 通过 softmax 把 3 个值视为分布，对逐细胞活性（全正，均值 ~0.5）语义成立
- MinGap 是差值，可为负（训练集 67% 为负），不构成分布
- |MinGap| < 0.3 的样本占 45.8%，此时 softmax → 近均匀分布，KL → ~0，主导损失项对预测精度无感知
- 若使用 L1KLmixed，Arm B 会因损失函数不匹配而表现更差，与假设无关

**决定：** 两臂均改用 `nn.L1Loss()`。选 L1 而非 MSE 因为 Gosai 原配置的主项就是 L1（alpha=1），且 log2FC 有极端值（MinGap 范围 −9.2 到 +7.2），MSE 会让离群点主导梯度。

**验证：** L1 pilot（compose seed=42）测试集 per-cell r = 0.884/0.888/0.878，MinGap r = 0.709/0.689/0.703，与 reference C（0.884/0.888/0.879）的差距在 0.002 以内。损失替换不移动精度地板，消融有效。

注意：不要将此解读为"KL 项对 Arm A 无用"。这是微调场景（从已收敛模型出发），一个种子，delta ~0.003。KL 项在 Gosai 从头训练时是否有用是另一个问题，超出本项目范围。

旧 L1KLmixed 结果存档在 `malinois_ft_results/l1klmixed_archive/`。

## 数据与文件位置

全部在 `~/proto-test/`。

### 训练数组（已预处理，直接可用）

| 文件 | 内容 |
|---|---|
| `X_train.npy` / `Y_train.npy` | 601,346 条，uint8 编码（A=0,C=1,G=2,T=3）+ (n,3) log2FC |
| `X_validation.npy` / `Y_validation.npy` | 56,340 条 |
| `X_test.npy` / `Y_test.npy` | 60,055 条（**chr 7/13 留出集**） |

Y 的列顺序固定为 `[K562, HepG2, SKNSH]`。序列全部恰好 200 bp，已过质量过滤（三个标准误均 ≤ 1），无非 ACGT 字符。one-hot 在训练时按批做，不要存成 one-hot（会从 134 MB 膨胀到 2.1 GB）。

### 其他数据

| 文件 | 内容 |
|---|---|
| `mpra_holdout_full.tsv` | 62,582 条留出集，带 id / chromosome / sequence / 三个 log2FC |
| `mpra_holdout.tsv` | 上面的 1000 条子样本 |
| `preds.tsv` | 10,000 条的 Malinois 预测 + 实测值缓存（`m_*` 实测，`p_*` 预测）——**重算要 215 秒，优先复用** |

### 脚本

| 文件 | 作用 |
|---|---|
| `prep_arrays.py` | 从 HuggingFace 下载并生成上面的 .npy |
| `make_holdout.py` / `make_holdout_full.py` | 生成留出集 TSV |
| `score_holdout.py` | 第一章：管线验证 + 单约束 vs 组合 |
| `error_compounding.py` | 第一章：带 bootstrap CI 的分量 vs 组合 |
| `diagnose.py` | 第一章：三个替代解释的诊断 |
| `calibrate.py` | 第二章：四种重组方式，5 折交叉拟合 |
| `train_arms.py` / `train_arms_v2.py` | 第三章双臂训练（v2 带增强） |
| `arms_results.json` / `arms_results_v2.json` | 第三章结果 |
| `intron_design_splicing.py` | 早期练手：Proto 的内含子剪接设计样例（与主线无关） |

数据源：`HuggingFaceBio/malinois-mpra-regression`（HF datasets，含 Gosai 原始划分）。原始出处是 Gosai et al. Nature 2024 的 Supplementary Table 2，Zenodo 记录 10698014。

## 环境

```bash
cd ~/proto-test
export PROTO_HOME=$HOME/proto-test/proto_home   # Proto 的隔离环境和模型权重，3.5 GB，已缓存
./venv312/bin/python <script>
```

- Python 3.12.13（uv 建的 venv，**不要用系统的 python3，那是 3.9.6，装不上 proto-language**）
- torch 2.15.0，MPS 可用
- 已装：proto-language、proto-tools、datasets、torch、scipy、numpy
- 装新包：`uv pip install --python ./venv312/bin/python <pkg>`

## 硬件约束

- **Mac M4 / 16 GB RAM / 10 核，MPS 可用**。训练约 41 秒/epoch（601k 条，batch 256，紧凑 CNN）
- **没有 GPU 可用。** Colab 算力余额 0.00 compute units，加速器按订阅层级门控；`ssh colab` 能连但只给 CPU 运行时（2 vCPU，比这台 Mac 慢），而且 SSH 断开即销毁会话
- 所以：重训练就在本机 MPS 上跑，用 `nohup` 后台跑并轮询日志

## Proto 框架的坑（踩过的）

1. **约束的 `score` 是代价，越低越好。** `direction="max"` 靠返回 `1.0 - raw_score` 实现，boundary 约束也是 `1.0 - combined_prob`。看日志时要先换算
2. **同函数的多个约束必须显式给 `label`**，否则默认取 `function.__name__`，会在 `_constraints_metadata` 里互相覆盖
3. **片段可变性靠"是否分配生成器"**，不是 `Segment(sequence=...)` 和 `Segment(length=...)` 的区别。关系存在 generator 上（`generator.segment`），不是 segment 上
4. **`optimization.csv` 的 per-step 约束明细列是空的**，只有 energy / 温度 / 序列。逐步分项曲线要从 stdout 日志 parse
5. `malinois-activity` 等约束默认 `device="cuda"`，要显式传 `"cpu"`。`seq_length` 必须恰好匹配，否则报错

## 引用规则

- **No citation goes into any document unless its author list, year, and venue were read from the primary source (arXiv abstract page, DOI landing page, PubMed, or Crossref API) that turn.** Never cite from memory. If the source cannot be fetched, state "citation unverified" inline.
- For arXiv papers: read the abstract page; the comments field shows workshop/conference acceptance when present. If no venue is listed, cite as "arXiv XXXX.XXXXX" only.
- For journals: use Crossref API (`curl https://api.crossref.org/works/<DOI>`) when the publisher blocks automated fetches.

## 写作与判断上的要求

- **不要外推第三章。** 现在只能说"在这个模型类、这个精度水平上，直接训练组合目标更好"
- 任何改动后都要重新确认管线验证那个 0.88，它是地基
- 置信区间不跳零 ≠ 有意义的发现（见第二章最后一行）
- 这个项目的三个机制假设（误差累积、赢者诅咒、调训练程序能拉到 0.88）**全部被数据否掉了**。对机制的直觉在这里不可靠，每一步都要实测
- 领域现状：DNA-CRAFT（Awasthi et al. 2026, arXiv 2604.20488，无湿实验，H100）、GO-CRE（Ma et al., bioRxiv 2026-07）、SafeEdit-CRE（Xia et al., Genes 17(9):1062, 纯计算，RTX 3060 笔记本级，是本项目的规模对标）、Gosai et al. 2024（Nature 634:1211–1220，地基，建立了 MinGap 和数据）。DNA-CRAFT 和 SafeEdit-CRE 均无湿实验，所以无湿实验不是硬伤

## 项目外部状态

- 还没有导师，还没定题。这份工作的首要用途是去找柏林的组（MDC、BIH、马普分子遗传学所）
- 完整的竞争格局分析和缺口论证在一份单独的 Claude Doc 里：https://claude.ai/artifact/PfhdpNTw69LsJXkFu6u1wp
