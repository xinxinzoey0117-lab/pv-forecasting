# 结果索引

| 研究内容 | 结果表 |
|---|---|
| 数据质量 | [观测覆盖](audit.csv) · [异常筛查](range_check.csv) · [缺失处理](field_audit.csv) |
| 探索性分析 | [活跃时段](daylight.csv) · [描述统计](describe.csv) · [波动分组](deciles.csv) |
| 功率预测 | [综合误差](overview.csv) · [各提前量](power.csv) · [各电站](power_site.csv) |
| 骤降预警 | [按窗口评价](alarm.csv) · [按事件评价](events.csv) · [配对区间](alarm_ci.csv) |

在 power.csv 中，h=0 表示综合误差，h=1 至 16 表示提前 15 至 240 分钟。预警表中的主分析使用 rule=tuned。详见[复现指南](../docs/reproduction.md)。
