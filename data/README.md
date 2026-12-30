# 数据与许可

[时间网格](grid.csv.gz) · [清洗核查](../cleaning_audit.py) · [字段统计](../results/field_audit.csv)

- Chen 等，[Scientific Data 数据论文](https://doi.org/10.1038/s41597-022-01696-6)。
- [Figshare 第4版，CC0](https://doi.org/10.6084/m9.figshare.17304221.v4)。
- [作者原始场站表](https://github.com/Bob05757/Renewable-energy-generation-input-feature-variables-analysis/tree/efe508dfe76b33fe437e2e6d3274534b50cc2f37/data_original/solar_stations)。

复现从随附的 grid.csv.gz 开始。该文件是研究核验包整理的衍生时间网格，非原始Excel。SHA256 为 5af91ff7d6c304247f829f4c1d66790ace550c018abaa70d681496858b73afad，prepare.py 自动比对。缺文件时从仓库 data 目录恢复同名压缩文件，不要将原始Excel改名代替。

八站各70,176个时刻，2019至2020年共561,408行。site为站号，ts为原表时钟，capacity为装机容量MW，gap记录缺时刻，p_raw为原功率MW，p为已标准化功率。g、dni、ghi为三项辐照度（W/m²），temp为摄氏温度，rh为百分比湿度，pressure为hPa气压。站内重复键与非整刻由上游检查。容量比范围[-0.02,1.05]，三项辐照度[-10,1500]，前两类负值在范围内截零。温度[-55,60]、湿度[0,100]、气压[500,1100]。越界置空。3号站2019年8月起g被上游屏蔽，跨年曲线审计后整站不参与建模。网格还保留旧标签、事后标记及原值备查，训练按列白名单读取，禁用旧标签列。表2及跨年匹配数由 eda.py 重算。
