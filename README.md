# GAS-Adam 与动态 Copula 的金融风险预测

本分支整理硕士论文的研究代码。第四章给出状态更新与条件似然估计，第五章用模拟数据考察估计和预测表现，第六章在 12 个股指上比较条件方差、跨市场相依结构和尾部风险预测。

**没有行情数据时**，可以直接运行第五章模拟、核对表 6-20、绘制 CoVaR 差值图。**有行情数据时**，可以用保存的年度参数重放逐日预测，也可以单独重新估计模型。

## 快速开始

建议使用 Python 3.12 和独立的虚拟环境。在仓库根目录执行以下命令。

```bash
git clone --branch thesis --single-branch https://github.com/xuehao680-jpg/Adam-GAS-Copula.git
cd Adam-GAS-Copula
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux 请改用 source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python -m pytest -q
python -m simulation.thesis_sim2 --workers 2 --reps 1
python -m simulation.summarize
python -m empirical.figures
```

首次调用数值内核时，Numba 会编译代码。快速示例只跑一次重复，输出用于检查流程。绘制中文图建议安装宋体、微软雅黑、黑体或 Noto Sans CJK SC。

## 代码与论文的对应关系

| 研究内容 | 主要入口或源码 | 核对内容 |
| --- | --- | --- |
| 条件方差的更新与估计 | [状态递推](simulation/core.py) · [条件似然估计](simulation/estimation.py) | 得分、历史矩、偏差修正、负残差项 |
| 动态 Copula | [递推](empirical/copula_extension.py) · [估计](empirical/fit.py) · [交叉核验](empirical/validation.py) | 预测时点、冲击截断、共同下跌项、梯度 |
| 第五章模拟 | [模拟汇总](simulation/summarize.py) · [图形](simulation/figures.py) | 基准、样本量、跳跃及替代数据生成过程 |
| 第六章单市场 | [年度预测](empirical/annual.py) · [检验](empirical/inference.py) · [诊断](empirical/diagnostics.py) | 表 6-2 至 6-9 相关统计量、方差预测和 VaR、ES |
| 边际选择与相依预测 | [边际估计](empirical/margins/) · [配对](empirical/pairs.py) · [条件分位数](empirical/covar.py) | 边际诊断、密度损失、分组与逐项剔除、CoVaR |
| 美元组合 | [持仓](empirical/historical_portfolio.py) · [模拟](empirical/portfolio_core.py) · [风险评分](empirical/portfolio_daily.py) | 共同持有区间、等权再平衡、组合 FZ0 |

## 第五章 · 蒙特卡洛模拟

| 模块 | 论文设定 | 样本与指标 |
| --- | --- | --- |
| `thesis_sim2` | 三种误差分布，每种 300 次，每次 1,500 期 | 全样本估计并另取前 1,050 期估计、后 450 期评价 |
| `longT_sim` | 每种分布、每个样本量各 300 次 | 6,000 和 12,000 期，与基准样本比较 |
| `extreme_sim` | 稀疏跳跃进入标准化扰动，300 次 | 跳跃后第 1 至 5 个观测日与其余日期比较 |
| `beta_grid` | 时变 Student-t 自由度、随机尺度两种过程，各 150 次 | 900 期训练、300 期验证、300 期评价 |
| `jump_persist` | 跳跃进入杠杆方差递推，300 次 | 跳跃当日及随后 4 日，全样本拟合 |

```bash
python -m simulation.thesis_sim2 --workers 2
python -m simulation.longT_sim --workers 2
python -m simulation.extreme_sim --workers 2
python -m simulation.beta_grid --workers 2
python -m simulation.jump_persist --workers 2
python -m simulation.summarize
python -m simulation.figures
```

- 上述五个实验均可加 `--reps 1` 试跑。结果默认写入 `outputs/simulation/`。程序会跳过已记录的重复。改变算法或试验设置后，请将环境变量 `GAS_SIM_OUTPUT` 指向新的空目录，避免混用结果。
- 基准模拟采用标准正态、单位方差 Student-t(8) 和 GED(1.5)。预热 500 期后保留状态并重置历史矩。真值按 ω、β、γ、δ 排列为 −0.06、0.97、0.12、0.08。
- `tables/` 下的 `_sd` 是有效重复间的标准差，分母取有效次数。模型没有该参数时单元格留空。不同指标的有效次数可能不同，`rel_post` 和 `rel_other` 以小数表示。
- 表 5-5 中每行按各模型的有效样本汇总。正文的两项降幅按四模型共同有效的 291 次重复计算，为 **7.4223、2.3339 个百分点**。末列样本外 QLIKE 使用收益平方。QLIKE 为 log(ĥ) + x/ĥ 的均值，其中 x 由评价目标决定，数值可为负。
- `beta_grid` 在每次重复内按验证期 QLIKE 选择超参数。后缀 `oracle` 使用真实方差，`test_qlike` 使用收益平方。区间半宽为 1.96 乘配对差均值的标准误。归一化和归一化加下行分别对应对称与非对称 GAS-Adam。

已有实验的汇总见 [benchmarks/simulation](benchmarks/simulation/)。相同随机种子下，优化器版本和浮点运算仍可能影响边界附近个别估计的有效性。

## 第六章 · 数据准备

股指和外汇的原始数据未随仓库发布。请使用有权使用的数据。配置文件中的市场标识与输入文件名严格对应。

- 将每个股指存为 `data/indices/<标识>.csv`，首行为 `date,returns`。日期采用 YYYY-MM-DD，严格递增、无重复。收益率按本地相邻交易日收盘价计算，取 100 × ln(Pₜ/Pₜ₋₁)，单位为百分数。不要补齐休市日。仅有价格时需要前一交易日收盘价。
- 论文使用 2002-03-04 至 2025-04-30 的收益序列。美元共同区间还以 2002-03-01 为初始价格日。`DJIA` 排除 2024-12-25 的休市记录。单市场样本外预测起始日为 2018-05-17，跨市场按 2018 至 2025 年的年度测试组评价。
- 美元组合另需 `data/fx/` 下四个汇率 CSV。文件名为序列代码加 `.csv`，第一列为报价日，第二列名为代码。DEXUSEU、DEXUSUK 分别为美元兑每欧元、每英镑的报价。DEXHKUS、DEXBZUS 分别为每美元对应的港元、巴西雷亚尔，折算时取倒数。仅采用两市场及所需汇率均有报价的日期。

| 文件标识 | 股指 | 文件标识 | 股指 |
| --- | --- | --- | --- |
| CAC_40 | CAC 40 | DAX_30 | DAX |
| DJIA | 道琼斯 | FTSE_100 | 富时 100 |
| Hang_Seng | 恒生指数 | IBOVESPA | IBOVESPA |
| NASDAQ_Composite | 纳斯达克 | Nikkei_225 | 日经 225 |
| S&P_500 | 标普 500 | S&P_TSX_Composite | S&P/TSX |
| SSE_Composite | 上证综指 | South_Africa_Top_40 | 南非 Top 40 |

### 单市场年度预测

```bash
python -m empirical.annual --data data/indices --out outputs/annual --bootstrap
python -m empirical.diagnostics --data data/indices --annual outputs/annual --out outputs/diagnostics
python -m empirical.annual --data data/indices --out outputs/refit --markets CAC_40 --years 2018 --refit --select-kappa
```

默认沿用 [annual.csv](config/annual.csv) 中 12 个市场、8 个年度组、6 种模型的 576 组记录。每个市场先对有效日期取平均，再对 12 个市场等权平均。逐日结果包含实现收益、预测方差、QLIKE、VaR、ES 和 FZ0。`--bootstrap` 执行 5,000 次循环分块自助抽样并进行 Holm 校正。回测检验另列 BH 校正结果。

`--refit` 保留所选分布、超参数和估计窗口，利用当年预测起点之前的观测重新估计动态参数。`--select-kappa` 对对称模型进一步使用四段各 252 个观测的验证样本选择 κ。窗口为 0 表示利用全部可用历史。候选生成方法见 [selection.py](empirical/selection.py)。

### 跨市场密度预测与条件风险

```bash
python -m empirical.pairs local --data data/indices --out outputs/local
python -m empirical.pairs local --data data/indices --partner CAC_40 --year 2018 --family student_t_df_12 --refit --out outputs/refit_pair
python verify.py --annual outputs/annual --local outputs/local
python -m empirical.figures --data data/indices --annual outputs/annual --local outputs/local
```

本币分析先按本地日历形成边际预测，再按共同目标日期对齐。测试年之前的三个年度作为验证期，更早的观测用于校准。以标普 500 为参照，10 个配对 × 8 个年度组 × 8 种分布形成 640 个配置。标准、对称、非对称模型分别有 517、639、637 个有效估计，三者共有 515 个配置。失败记录保留在 [local_copulas.csv](config/local_copulas.csv)。

`cells.csv` 保存逐配置平均负对数密度损失和标准化 CoVaR 差值。压力情景与中位情景的配对市场下尾概率相同，只改变标普 500 的条件分位位置。差值按配对市场条件标准差标准化。分组结果包括地区、配对、分布配置与分布族，`leave_one_*` 表示每次剔除一组后的结果。

`--refit` 适用于指定的单个共同有效配置。它固定边际输入，用校准样本和预设起点重新估计三种 Copula，保存数值检查结果。历史任务中部分估计使用了先前的有效解作为起点，重新拟合可能得到不同局部极值。

### 美元组合与表 6-20

```bash
python -m empirical.pairs usd --data data/indices --fx data/fx --partner CAC_40 --year 2018 --family student_t_df_12 --draws 4096 --out outputs/usd_demo
python -m empirical.pairs usd --data data/indices --fx data/fx --out outputs/usd
python verify.py --usd outputs/usd
```

第一条命令是缩小规模的示例。第二条计算量较大，每期用三个独立随机种子各生成 65,536 个随机化 Halton 样本。组合按月再平衡至等权，期间允许权重随收益漂移，交易成本设为 0。先在配置内对种子取均值，再对 337 个共同有效配置等权平均。

| 下尾概率 | 标准 GAS | GAS-Adam | 非对称 GAS-Adam |
| --- | ---: | ---: | ---: |
| 5% | 0.9158 | 0.9154 | 0.9153 |
| 1% | 1.3971 | 1.3958 | 1.3942 |

这些是平均 FZ0 的描述性比较。直接运行 `python verify.py` 将从 [6,066 条配置、模型、种子和尾部概率组合的汇总记录](benchmarks/usd.csv) 复核本表。此操作不生成新的模拟路径。

## 复现范围与已知差异

- [config](config/) 保存选定规格和已估参数。[benchmarks](benchmarks/) 保存汇总统计量。单市场和跨市场预测默认逐期重算。历次候选搜索、旧任务的调度及文稿排版脚本未纳入。实证命令的输出目录需要使用新路径。根目录存在 `STOP` 文件时，带停止检查的实证计算将中止。
- Copula 的两类 Adam 更新在任一标准化残差绝对值超过 4 时，将当期得分上限从 10 放宽到 50。共同下跌响应单独计算。单市场年度非对称模型的存档也启用了冲击放宽规则，使用各自的 `clip_grad` 与 5 倍上限。代码按实验记录分别保留这两项设置。
- 单市场非对称模型重放得到 QLIKE 1.1311、5% FZ0 0.9515。GARCH 的 1% FZ0 为 1.5221847673，四位小数为 **1.5222**，与论文表 6-9 所列 **1.5223** 相差 0.0001。仓库保留计算结果。
- 第六章绘图脚本按数值输出重绘主要图形。训练期示例使用存档中的 2018 年估计参数，须配合同一组参数的预测输出。图形版式可能与论文排版有差异。

代码沿用本仓库的 [MIT 许可证](LICENSE)。
