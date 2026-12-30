# 实验设计与复现指南

[返回项目首页](../README.md) · [数据说明](../data/README.md) · [运行入口](../run.py) · [依赖版本](../requirements.txt) · [单元测试](../tests/test_project.py)

## 运行顺序

从仓库根目录执行。环境安装见[快速复现](../README.md#快速复现)。表中命令假定已激活虚拟环境。Windows PowerShell 也可将 `python` 换成 `.\.venv\Scripts\python.exe`。各阶段使用前序输出，只有 `verify` 可以直接在新克隆上独立运行。

| 阶段 | 命令 | 输入与输出 |
|:--|:--|:--|
| 核验归档 | `python run.py verify` | 对照数据校验值、结果表与 12 幅图，无需模型缓存 |
| 样本构建 | `python run.py prepare` | 从八站时间网格生成七站特征、标签与时间分区 |
| 训练期分析 | `python run.py eda` | 计算功率分布、气象偏相关和分组骤降率 |
| 模型拟合 | `python run.py fit` | 训练回归和分类模型，并完成特征消融与随机种子复核 |
| 回测 | `python run.py score` | 计算分时距误差、分组误差、配对区间和预警结果 |
| 数据审计 | `python run.py audit` | 重算缺失、越界、离群值和样本数量，需要先运行 prepare |
| 图件 | `python run.py figures` | 输出报告图 1 至 12 的 PNG 和 PDF |
| 单元测试 | `python run.py test` | 用完整缓存执行 [7 项测试](../tests/test_project.py) |

运行 `python run.py` 会依次执行从样本构建到单元测试的七个阶段。首页流程图单独运行 `python docs/workflow.py` 生成，依赖 Pillow 和微软雅黑字体。

## 样本与时间划分

[时间网格](../data/grid.csv.gz) 包含原始字段、清洗后的数值和核查标记。模型只读取 [prepare.py](../prepare.py) 中指定的列，事件标签由未来实测功率重新计算。文本和图表中的各类样本量分别对应观测时点、预测路径、报警窗口及去重事件。

| 时段 | 完整路径数 | 主要用途 |
|:--|--:|:--|
| 2019 年 | 243,169 | 学习模型参数和填补统计量 |
| 2020 年 1 至 2 月 | 40,208 | 选择超参数与训练轮次 |
| 2020 年 3 月 | 20,720 | 分策略校准报警阈值 |
| 2020 年 4 至 12 月 | 183,440 | 计算预测误差和预警指标 |

一次起报要求连续 96 个历史功率观测与 16 个未来功率观测均完整。起报和最后一个目标在同一时期。活跃时段按 2019 年各站同月、同一刻钟的功率中位数确定，样本不足 10 个时改用该站全年同一刻钟的中位数。

- 图 1 采用全天观测。图 2 和图 3 的滞后相关、同期相关和偏相关使用各自所需的有效观测。
- 图 4(a) 要求未来 16 步均活跃，共 73,549 次起报。图 4(b)(c) 要求相邻两个时刻活跃。
- 图 5 要求起报和五个目标时刻均活跃，共 96,349 个窗口。实际预警仅要求目标时刻活跃，并检查跨轮对齐条件。

## 模型选择与评价

每种神经网络有三组基础配置和 21 组随机配置。以种子 2026 抽取公共子样本，随机配置先训练两轮，选出一组与三组基础配置一起进行全量训练。全量训练使用种子 42，最多 10 轮，验证误差连续三轮未改善即停止。日志中 trial 0 至 3 对应图 7 的 I 至 IV。超参数范围见 [train.py](../train.py)。

功率误差先在站内计算，再对七站等权平均。[power.csv](../results/power.csv) 中 `h=0` 汇总全部活跃目标，`h=1` 至 `16` 分别对应提前 15 至 240 分钟。七日块配对抽样保留同一日期的各站、模型和完整预测路径。区间不覆盖重新训练或新电站的变动。

回归与分类共用 102 列特征和相同树参数。回归器输出 16 步功率，分类器估计第 2 至 6 步之间至少一次骤降的概率。[choose](../metrics.py) 从 3 月各方法分数的整数百分位数中选择站均 CSI 最大的阈值。[alarm.csv](../results/alarm.csv) 和 [events.csv](../results/events.csv) 中的 `tuned` 为主分析，`fixed` 为固定降幅阈值，`budget` 为误报约束方案。

## 报告结果索引

| 报告位置 | 主要程序 | 可查阅的结果 |
|:--|:--|:--|
| 表 1 至 3 | [时间网格重建](../daylight.py) · [清洗核查](../cleaning_audit.py) | [覆盖率](../results/audit.csv) · [负功率](../results/negative_audit.csv) · [筛查范围](../results/range_check.csv) |
| 表 4 至 7 | [气象核查](../audit_extra.py) · [探索分析](../eda.py) | [离群值](../results/iqr_check.csv) · [填补](../results/field_audit.csv) · [分区](../results/window_counts.csv) · [描述统计](../results/describe.csv) |
| 表 8 至 10 | [特征](../prepare.py) · [树模型](../trees.py) · [神经网络](../train.py) | [树模型](../results/trees.csv) · [GRU](../results/GRU.csv) · [LSTM](../results/LSTM.csv) · [Transformer](../results/Transformer.csv) |
| 表 11 至 12 | [功率回测](../analysis.py) | [综合](../results/overview.csv) · [分时距](../results/power.csv) · [分站](../results/power_site.csv) |
| 表 13 至 14 | [预警评价](../alerts.py) · [指标](../metrics.py) | [窗口](../results/alarm.csv) · [事件](../results/events.csv) · [配对区间](../results/alarm_ci.csv) |
| 图 1 至 12 | [绘图](../paper_plots.py) | [全部 PDF 与 PNG](../figures/) |
