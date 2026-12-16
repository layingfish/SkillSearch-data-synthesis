# RQ2 效率与 RQ4 多正例检索

[两张表的 PDF 预览](tables.pdf) · [RQ2 LaTeX](rq2/table.tex) · [RQ4 LaTeX](rq4/table.tex)

## RQ2 · 检索效率与性能

[30 组测量数据](rq2/efficiency.csv)

纵轴是主表检查点在完整测试集上的 nDCG@10，沿用原测试选点。横轴分别是单条请求中位延迟和批量 8 的吞吐量。每个基准按查询字符长度分成 64 个等频区间，每区随机抽 1 题，所有方法用相同的题和顺序重复 3 轮。计时从查询文本处理到主机拿到前 10 个候选，包括分词、扩展、检索和所用的重排。候选索引和模型已预热。神经方法每个请求流使用一张 A800 80GB，BM25 使用单线程 CPU。SkillRepFull 的查询扩展和检索分阶段实测，再逐请求求和。

| 基准 | Ours nDCG@10 | 中位延迟（ms） | p95（ms） | 批量 8（条/秒） |
|---|---:|---:|---:|---:|
| Core75 | 83.22 | 62.04 | 83.14 | 18.12 |
| SRA-Bench | 87.96 | 58.40 | 109.09 | 15.97 |
| ToolRet | 45.87 | 61.71 | 66.83 | 74.98 |
| SynthTools | 89.06 | 71.63 | 76.79 | 50.52 |

### 单条请求延迟与 nDCG@10

[PDF](rq2/latency.pdf) · [PNG](rq2/latency.png)

![单条请求延迟与 nDCG@10](rq2/latency.png)

### 批量吞吐与 nDCG@10

[PDF](rq2/throughput.pdf) · [PNG](rq2/throughput.png)

![批量吞吐与 nDCG@10](rq2/throughput.png)

[统一 BF16 数值](rq2/bf16.csv)

下列补充图使用 BF16 编码器和解码器，FP32 排名计算，性能坐标为该精度下重新测得的全测试集 nDCG@10。吞吐图仍用随机顺序，CSV 另列按字符长度分批的实测结果。Qwen3 指 Qwen3-Embedding-0.6B。

### 统一 BF16 的单条延迟

[PDF](rq2/latency_bf16.pdf) · [PNG](rq2/latency_bf16.png)

![统一 BF16 的单条延迟](rq2/latency_bf16.png)

### 统一 BF16 的批量吞吐

[PDF](rq2/throughput_bf16.pdf) · [PNG](rq2/throughput_bf16.png)

![统一 BF16 的批量吞吐](rq2/throughput_bf16.png)

[提前读出数值](rq2/exit_depth.csv)

提前读出使用同一基准的受控正例训练模型，在第 0、1、2 个状态计算得分。菱形表示单独训练的 K=0 模型。该组使用统一训练对照，权重可能与主表不同。

把读出位置从状态 2 提前到状态 1，Core75、SRA-Bench、ToolRet、SynthTools 的单条中位延迟分别降低 16.24%、19.96%、18.81%、12.65%，对应 nDCG@10 变化为 −0.08、+0.03、−0.03、−0.40 个百分点。

### 反馈步数与性能

[PDF](rq2/exit_depth.pdf) · [PNG](rq2/exit_depth.png)

![反馈步数与性能](rq2/exit_depth.png)

## RQ4 · 检索到首个正例后能否找齐整组

[完整覆盖率计数](rq4/coverage.csv) · [Skill 曲线](rq4/skill_curves.csv) · [Tool 曲线](rq4/tool_curves.csv) · [Skill 案例名次](rq4/skill_ranks.csv) · [Tool 案例名次](rq4/tool_ranks.csv)

多正例题含至少两个不同的金标。FC@k 表示检索前 k 项包含全部金标的题目比例。下表用全量 nDCG@10 最高的外部方法作为固定对照。“同首项”限定双方首位命中相同金标 ID 的题目。

| 基准 | 固定对照 | 多正例题 | Ours 找全 | 对照找全 | 同首项题 | 其中 Ours 找全 | 其中对照找全 |
|---|---|---:|---:|---:|---:|---:|---:|
| Core75 | SkillRouter | 51 | 41 | 30 | 24 | 23 | 18 |
| SRA-Bench | SkillRepFull | 1249 | 892 | 797 | 605 | 439 | 399 |
| ToolRet | Qwen3-Embedding-0.6B | 3559 | 1206 | 696 | 558 | 272 | 214 |
| SynthTools | ToolWeaver | 7984 | 3231 | 3678 | 1482 | 750 | 828 |

### 技能完整覆盖率

[PDF](rq4/skill_coverage.pdf) · [PNG](rq4/skill_coverage.png)

![技能完整覆盖率](rq4/skill_coverage.png)

### 技能案例的金标排名

[PDF](rq4/skill_examples.pdf) · [PNG](rq4/skill_examples.png)

![技能案例的金标排名](rq4/skill_examples.png)

工具曲线的蓝色虚线在每个 k 分别取外部方法中最高的 FC@k。以 ToolRet 为例，表中按整体 nDCG@10 选择的对照是 Qwen3，找全 696 题。图中 k=10 时覆盖最多的外部方法为 ToolGen，找全 1,096 题。Ours 在这 3,559 道多正例题中找全 1,206 题。中间一栏排除了 744 道与训练查询逐字重复的多正例题。

### 工具完整覆盖率

[PDF](rq4/tool_coverage.pdf) · [PNG](rq4/tool_coverage.png)

![工具完整覆盖率](rq4/tool_coverage.png)

### 工具检索成功与失败案例

[PDF](rq4/tool_examples.pdf) · [PNG](rq4/tool_examples.png)

![工具检索成功与失败案例](rq4/tool_examples.png)

