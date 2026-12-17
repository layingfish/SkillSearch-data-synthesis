# SkillSearch 实验数据

[原图与论文表格](../2026-12-17-rq2-rq4/README.md) · [消融数据](ablation/) · [Efficiency 数据](efficiency/) · [Multi 数据](multi/) · [文件校验值](SHA256SUMS)

## 直接取画图数据

| 图或表 | 横轴与纵轴 | 逐条记录 |
|---|---|---|
| 正文消融 | [四种设置 × 四个基准](ablation/rq3_factorial.csv) | [各检查点的金标排名](ablation/positions/) · [Top 50 编号与得分](ablation/top50/) |
| 索引与推理的交互 | [推理增益、交互项和 95% 区间](ablation/rq3_interactions.csv) | [全部配对结果](ablation/rq3_paired.csv) |
| Efficiency 单条延迟与批量吞吐 | [主图 30 个点](efficiency/rq2.csv) 的 `p50_ms` 或 `qps8` 与 `ndcg_rq` | [12,816 条逐批计时，含实现和步数对照](efficiency/rq2_raw.csv) |
| Efficiency 统一 BF16 | [16 个点](efficiency/rq2_bf16.csv) 的 `p50_ms` 或 `qps8` 与 `ndcg_full_replay` | [3,840 条逐批计时](efficiency/rq2_bf16_raw.csv) |
| 提前读出 | [同一模型三个状态](efficiency/rq2_exits.csv) · [独立训练的 K=0](efficiency/rq2_retrained.csv) | [原始计时](efficiency/rq2_raw.csv) 的 `exit_0`、`exit_1`、`exit_2` 和 `rq3_k0` |
| Multi 技能 | [覆盖曲线](multi/skill/curve.csv) · [案例金标排名](multi/skill/case_gold.csv) | [1,300 道多正例题的逐方法金标排名](multi/skill/gold_ranks.csv.gz) |
| Multi 工具 | [覆盖曲线](multi/tool/curve.csv) · [案例金标排名](multi/tool/case_gold.csv) | [16,010 道题的逐方法金标排名](multi/tool/gold_ranks_top20.csv.gz) |

## 消融

正文四种组合的 16 组实验已全部核验。本次快照包含 24 组已核验设置、72 个评测点、339,414 条逐题评测记录。末步监督和固定温度属于补充实验。[24 项清单](ablation/status.csv)中所有实验均已完成检查点重载与排名核验。

| 基准 | 测试题 | 每种设置的评测点 | 正式读出 | 逐题评测记录 |
|---|---:|---:|---|---:|
| Core75 | 75 | 4 | 第 10 轮 | 1,800 |
| SRA-Bench | 5,400 | 3 | 第 1、3 轮参数平均 | 97,200 |
| ToolRet | 7,961 | 2 | 第 3 轮 | 95,532 |
| SynthTools | 8,049 | 3 | 第 6 轮 | 144,882 |

每个基准有六种设置，正式读出合计 128,910 条逐题记录。按 `run` 和 `label` 可以从检查点表定位对应的 Top 50 编号与得分。每组只使用一个训练种子。

| 文件 | 内容 |
|---|---|
| [rq3.csv](ablation/rq3.csv) · [rq3_groups.csv](ablation/rq3_groups.csv) | 固定读出下的全量、单正例、多正例、训练可见性和正例数分组指标 |
| [runs.csv](ablation/runs.csv) · [rq3_checkpoints.csv](ablation/rq3_checkpoints.csv) | 配置、训练预算、检查点和预测摘要、各观测点指标。`primary=True` 表示正式读出 |
| [training_config.csv](ablation/training_config.csv) | 各组实际训练轮数、批量、码本、各状态温度和损失权重、学习率和优化器设置 |
| [training_steps.csv.gz](ablation/training_steps.csv.gz) | 训练程序实际记录的步数、损失、各监督状态损失、梯度范数、学习率、速度与显存。未记录的步数未做插值 |
| [rq1_rq3.csv](ablation/rq1_rq3.csv) · [ToolRet 核验](ablation/toolret_audit.csv) | 原主表和受控实验的权重及指标差异，ToolRet 已见和未见候选的排名统计 |
| [索引核对](ablation/address_audit.csv) · [共现统计](ablation/pair_geometry.csv) · [损失复核](ablation/ce_verification.json) | 协同信号、语义 ID 和各步监督的核验数据 |
| [同首项对照](ablation/rq4_same_first.csv) · [固定案例](ablation/rq4_fixed_cases.csv) | 对照模型在 Multi 的分组结果和案例名次 |

每个基准的训练种子为 20260626。完整模型采用有边候选的协同权重 0.2、零度候选的协同权重 0、两次状态反馈、三步等权监督和温度 0.0675、0.045、0.03。`semantic` 将所有候选的协同权重设为 0。`k0` 只计算初始状态。`last` 保留两次反馈并只监督最终状态。`flat` 保留等权监督并将温度固定为 0.03。配对区间按完整金标集合聚类重采样 10,000 次，反映测试题抽样变化。

Core75 复用原主表的第 49,255 步。SRA-Bench 对未见候选清零并重新拟合 OPQ，读出第 1、3 轮参数的均值。两个工具基准分别使用第 3、6 轮，受控消融仅以正例训练。Efficiency 主图与 Multi 使用原主表的检索设置，沿用原来的测试选点。提前读出使用受控模型。跨表比较请参照 [RQ1 与 RQ3 的对应表](ablation/rq1_rq3.csv)。

## Efficiency

同一基准的各方法共用 [64 个按查询字符长度分层抽取的样本](efficiency/samples.csv)，每个设置重复三轮。每次测量从在线文本处理到 Top 10 返回主机，包含方法所需的扩展或重排。BM25 用单线程 CPU，神经方法每条请求流使用一张 A800 80GB。SkillRepFull 的生成和检索分阶段实测，再按批次相加。

- `indices` 是当前批次在完整测试集中的零起始行号，`trial` 为 1 至 3。采样表的 `trial1` 至 `trial3` 为各轮顺序中的零起始位置。每行 `ms = generation_ms + rank_ms`。
- 主图按数据集、方法分别取 `mode=1` 的 192 次延迟中位数，`mode=8` 的吞吐为 192,000 除以 24 批的毫秒数之和。`native` 为原生逐头实现，`8_length_grouped` 为按输入长度分批的额外对照。
- 主图纵轴使用完整测试集的原主表 nDCG@10，统一精度图使用 BF16 全量复评值。另附 [长度与填充](efficiency/rq2_lengths.csv)、[时延比值区间](efficiency/rq2_ratios.csv)、[扩展耗时](efficiency/expansion.csv) 和 [全量排名复算](efficiency/top10_metrics.csv)。
- `efficiency/*_top10.npz` 的数组均为测试题数 × 10。`reference__`、`runs__`、`bf16__`、`exit__` 分别表示原主表、实测实现复评、统一精度复评和各状态提前读出。

## Multi

多正例题含至少两个不同金标。FC@k 是前 k 个结果找齐全部金标的题目占比。对一题的金标排名向量，所有元素都在 1 至 k 内时记为找全。金标数大于 k 的题仍计入分母。技能取 `covered/n`，工具取 `full/queries`。

- 技能曲线展示 Ours、SkillRouter、SkillRepFull 和 Core75 的 SkillRouter 第一阶段。原始表还保留其他方法。每个方法的 `depth` 是该方法可见的最大排名。
- 工具曲线的三栏依次取 ToolRet 的 `multi`、ToolRet 的 `multi_dedup_exact` 和 SynthTools 的 `multi`。去重条件为 `exact=0`。实线取 `selected`，虚线在每个 k 对 `bm25, qwen, nci, genret, toolgen, weaver` 的 FC 取最大值。`old` 和 `fixed` 仅作历史对照。
- [覆盖计数表](multi/coverage.csv)按全量 nDCG@10 固定每个基准的外部对照。`same_correct_first` 指双方首位命中完全相同的金标。工具案例中的 `>20` 表示未进入前二十。

## 读原始排名

[查询和候选对照表](ids/)使用 `core`、`sra`、`tool`、`synth` 对应 Core75、SRA-Bench、ToolRet、SynthTools。查询与候选的 `row` 分别从 0 开始。`gold_rows` 是空格分隔的金标候选行号。Multi 的工具数据可按 `query_hash` 关联。名次从 1 开始，0 表示在相应保存深度内未检索到。消融和技能逐题表中的 `gold_ranks` 用空格分隔。

`ablation/top50/<run>/<label>.npz` 每行对应一道题，`top50` 为按名次排列的候选行号，`scores` 为对应的原始得分。使用以下代码可以读取一条记录。

```python
import numpy as np
import pandas as pd

queries = pd.read_csv("ids/core_queries.csv.gz")
catalog = pd.read_csv("ids/core_catalog.csv.gz")
with np.load("ablation/top50/core_method_full/step049255.npz", allow_pickle=False) as data:
    print(queries.iloc[0].gold_rows)
    print(catalog.iloc[data["top50"][0]].assign(score=data["scores"][0]))
```

所有 CSV 都使用 UTF-8，压缩表可直接由 pandas 读取。表格与排名保留基准标识符，省略查询正文、运行环境路径和服务配置。下载后在此目录运行 `sha256sum -c SHA256SUMS` 可核验全部数据文件。
