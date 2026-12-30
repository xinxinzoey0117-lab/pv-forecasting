# 光伏电站超短期功率滚动预测与骤降预警研究

对七座既有电站每15分钟预测未来4小时的16步功率。主任务比较持续性、岭回归、极端随机树、GRU、LSTM和Transformer。预警任务对齐同一时段的三轮预报，比较极端随机树回归曲线与同一模型家族的直接分类。

![预警结果](figures/12.png)

## 复现

Windows、Python 3.12、CPU 版 PyTorch 2.6。包版本见 requirements.txt。绘图使用 Times New Roman、宋体和微软雅黑。运行目录为仓库根目录。训练需要本机可用内存及磁盘空间，生成的缓存放入 out/。数据来源、清洗范围及校验值见 [数据说明](data/README.md)。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py
~~~

verify 使用归档 CSV、图件和网格，无需模型缓存。无参数命令串行执行以下所有阶段，重新训练会覆盖归档结果。也可按下列顺序分段运行。

|阶段|命令|主要证据|
|---|---|---|
|样本和特征|python run.py prepare|prepare.py，表8，out/sample.npz|
|数据核查与探索|python run.py eda|audit、describe、daily、partial、risk、deciles|
|六种功率方法与极端随机树分类|python run.py fit|trees、GRU、LSTM、Transformer、各模型的_screen.csv|
|回测、分组、敏感性和预警|python run.py score|overview、power、power_site、groups、intervals、group_intervals、robust、seed_results、alarm、events、alarm_ci、sensitivity|
|缺失及零值统计|python run.py audit|range_check、iqr_check、zero_audit、field_audit、cleaning_audit、negative_audit、daylight、hourly_zero、window_counts|
|用 Matplotlib 重绘图1至12|python run.py figures|figures/01 至 12，PNG 和 PDF|
|基于完整缓存的七项测试|python run.py test|tests/test_project.py|

运行 python run.py audit 复核清洗和时段统计。daylight.py 从网格原始字段重建七项变量，逐行核对数值及缺失位置，并输出 daylight.csv 与 hourly_zero.csv。核验包中3号站自2019年8月起的总太阳辐照度另置空，该站不参与建模。cleaning_audit.py 核验表2、表3和3号站跨年比例，输出 results/cleaning_audit.csv。2019年分站、月、小时计算相邻变化的四分位距，排除零四分位距组后统计外侧1.5倍和3倍四分位距的变化，仅作描述，不改变训练输入或回测样本。

## 估计和选择

2019年训练，2020年1至2月选择配置，3月确定预警阈值，4至12月回测。历史数据开发期间看过回测结果。h=0表示合并16步的活跃目标后计算误差，h=1至16为具体提前量。站内先评分，再七站等权。区间按连续七日块跨站配对重采样，不覆盖重新训练或新站点。

每种网络有三组全量基础配置和21组随机配置。随机种子2026抽取公共训练和验证子样本，固定训练两轮，按站均验证nRMSE选出一组重新全量训练。每种网络共比较4组全量配置，trial=0至3分别对应图7的I至IV。全量训练用种子42、最多10轮、早停耐心3轮。筛选分数只用于同阶段比较。GRU与LSTM取一到两层，Transformer另选注意力头数。候选取值和编码结构见 train.py。三个网络均选中II。seed_results的网络复核固定配置II和相应的训练预算。robust改变GRU序列分支长度，保留表格历史。特征消融使用48棵树。

极端随机树回归和分类使用同一102维输入、同一2019年样本及相同结构参数。回归拟合未来16步功率，分类拟合第2到6步的四段变化中是否有降幅达到容量的10%。回归路线提取单轮最大降幅、三轮均值、近期加权及平均曲线降幅。分类路线使用 ExtraTreesClassifier 的阳性概率。metrics.choose分别从3月各方法的101个整数百分位数选择站均CSI最高的阈值。alarm的tuned为主分析，fixed仅用于回归降幅对照，budget为3月误报约束。events按真实事件去重。直接分类在4,044次事件中命中3,146次，每有效站日误报2.68次。alarm中的窗口召回率与events中的事件命中率分母不同。

图1使用全天记录，表7使用历史活跃时段。图2至3的同期、滞后与偏相关分别按可用观测筛选。图4(a)要求16个目标全部活跃，图4(b)(c)要求相邻两点活跃。图5(a)(b)要求起报及五个目标活跃。第6章不要求起报时活跃。表1至7对应数据、清洗与探索，表8至10对应特征、模型和指标，表11至12对应功率回测，表13至14对应窗口及事件评价。表3和表4由 range_check.csv 与 iqr_check.csv 复核，表5由 field_audit.csv 核对，表6由 sample.npz 中的分区和完整标签统计。报告使用 figures 下的同名PDF图件。代码不会自动对外发送数据。
