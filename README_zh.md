# 实验多模态软故障数据与基准

[图表与代码索引](#图表与代码索引) · [English](README.md)

主入口为 data/structured_features_3355.csv：3355条、五类、32个明确输入特征。2224条低BER子集独立提供。[Normal](data_dictionary/normal_references.md) 包含 WSS 全开的 682 条记录和居中 75 GHz 通带下的 120 条参考记录；70/65/60/55 GHz 为带宽收窄，中心偏移单独分类。低BER按有效记录的双偏振平均BER<0.024筛选，不等于真实FEC译码结果。

[二分类连续分数](predictions/binary_fault_scores.csv)包含两个数据集、五项任务的 12,587 条折外预测，详见[复现说明](docs/REFERENCE_CHECKS.md)。若无法预览 PDF，可[直接下载附加材料](https://raw.githubusercontent.com/cobalt133/experimental-multimodal-soft-fault-dataset-benchmark/main/docs/Additional_Material.pdf)。

data_dictionary定义标签、配置、特征、数组和QoT；data提供派生数据；splits保存每个实验的训练/测试成员；predictions和metrics保存结果；src包含模型、核验和绘图；scripts提供入口；figures保存PDF；reproduction保存复现输出。包内不含原始示波器文件或私有DSP代码。

`data_dictionary/feature_dictionary.csv`逐列给出输入、公式、单位及是否入模；`feature_definitions.md`说明共享归一化、数值保护与退化输入处理；`spectral_definitions.json`提供机器可读谱计算定义。32个模型输入及其发布数值保持不变。

figures/main保存正文实际使用的图，figures/supplementary保存单独的附加图。[附加材料](docs/Additional_Material.pdf) 汇集分类与迁移结果、逐工况BER，以及按全部299个基准配置索引的代表星座图；目录和配置索引可跳转至相应页面。对应数值结果及绘图代码位于上述各目录。

## 标签与参考设置

重训时从[采集索引](data_dictionary/capture_index.csv)读取 `diagnosis_label`，不读取已发布的预测。二分类按各任务的固定成员取样，将其中的非 Normal 标签合并为 `fault`。仅 `full/sensitivity_70_normal` 对照实验将 120 条 70 GHz 记录改作 Normal，合并了 12 对配置组（299 组变为 287 组）。该实验使用独立的组号和划分，主基准仍将 70 GHz 视为带宽收窄。

[按配置汇总的 QoT 表](metrics/qot_configuration_summary.csv)以 `g_config` 为单位，其中 12 个 Normal 组合并了两种参考。汇总表中的空白带宽不代表该组全部为 WSS 全开。需区分两种参考时，请回到采集索引，先筛选 Normal，再按带宽字段区分全开（空白）和居中 75 GHz。入纤功率与采集日期的分组关系见[复现说明](docs/REFERENCE_CHECKS.md#launch-power-and-acquisition-date)。

## 复算与新模型比较

1. 仓库根目录运行 `python scripts/check_benchmark.py`，只需 Python 3。核查两个队列各五折内训练和测试配置无交集，按记录合并折外预测。结构化 LightGBM 与融合 LR 的宏平均 F1 分别为主集 0.8419、0.8494，低 BER 子集 0.8172、0.8341。
2. 用 sample_id 关联 data_dictionary/capture_index.csv 与特征表。按 feature_columns.json 选取 32 列。重建张量后用 tensor_index 取对应行，不要用 CSV 行号。数组形状和质量定义见 data_dictionary。
3. 新模型使用 splits/full/baseline_lightgbm/members.csv 或 low_ber 下的相应文件。所有预处理只在训练折拟合。分组单位为 g_config，同一工况两种 Normal 共用标识。完整工况留出则将该工况下所有设置同时留出。不同评价及子集各自有固定划分。
4. 二分类按队列和任务分别读取故障分数。报告工作点为 0.5；实际阈值应在训练或验证数据上选择。sample_000004 未记录入纤功率，保留在分组评价中，不参加功率留出；运行 `python scripts/check_missing_power.py` 可比较仅排除计分和移除后重训的结果。
5. 随机化 PCA 在不同数值环境中重训可能有少量预测差异，精确复算以公开折外预测为准。

完整复现建议使用 Python 3.12，在独立环境中运行 `python -m pip install -r requirements.txt`。指定的 NumPy 和 SciPy 版本要求 Python 3.12 或更高。macOS 下 LightGBM 还需要 OpenMP 运行库（如 libomp）。

在仓库根目录运行 `python scripts/quick_start.py`，按任务核对标签、测试成员、折号、配置组和合并指标。重训及重建张量的命令见[英文说明](README.md#quick-start)。`python scripts/plot_results.py` 将图保存到 `reproduction/reruns/figures/`，两种 Normal 分列的频谱图见[专用绘图命令](data_dictionary/normal_references.md)。

主集完整工况留出使用具备五类支持的 1,867 条记录。数组中的 2,048 个位置是同次采集内的均匀选点，并非连续恢复的符号。

## 图表与代码索引

点击图号可打开论文采用的 PDF。数值见[指标汇总](metrics/summary.csv)，实验名以 `full/`（主集）或 `low_ber/`（低 BER 子集）开头。整体结果取 `fold = pooled`，逐工况结果取相应的单独行。按相同实验名可查找[固定划分](splits)和[预测文件](predictions)。

按[快速入门](README.md#quick-start)中的绘图命令生成基准图，另运行 `python src/figures/plot_signal_portraits.py` 生成图 2、3、5。输出位于 `reproduction/reruns/figures/`。图 4、6、7、9、11 的函数可重画对应结果，文件名和排版可能与论文不同。

| PDF | 内容 | 数据或实验 | 代码 |
|---|---|---|---|
| [图 1](figures/main/platform_updated.pdf) | 实验平台与采集流程 | [标签](data_dictionary/labels.csv) · [数组](data_dictionary/array_schema.json) | 示意图，直接查看 PDF。 |
| [图 2](figures/main/representative_modalities.pdf) | I/Q、强度与频谱 | [张量](data/tensors) · 16QAM、640 km、1 dBm | [plot_signal_portraits.py](src/figures/plot_signal_portraits.py) |
| [图 3](figures/main/09_feature_distributions.pdf) | 特征分布 | [主集特征表](data/structured_features_3355.csv) | [plot_signal_portraits.py](src/figures/plot_signal_portraits.py) |
| [图 4](figures/main/feature_label_correlations.pdf) | 特征与标签的相关性 | [32 个输入](data_dictionary/feature_columns.json) · `diagnosis_label` | [`coverage_features()`](src/figures/plot_results.py) |
| [图 5](figures/main/psd_class_curves.pdf) | 两种正常参考及各故障的频谱 | [10 个工况](data_dictionary/normal_references.md) · [GHz 频率轴](data_dictionary/psd_frequency_axis.csv) | [plot_reference_spectra.py](src/figures/plot_reference_spectra.py) |
| [图 6](figures/main/qot_ber_overview.pdf) | 各档位 BER | [QoT](data/qot_annotations_3355.csv) · `dsp_valid` · `ber_mean` | [`ber()`](src/figures/plot_results.py) |
| [图 7](figures/main/constellation_all_17_compact.pdf) | 17 个星座图 | [面板信息](data/representative_constellations.json) · [星座坐标](data/representative_constellations.npz) | [`constellations()`](src/figures/plot_results.py) |
| [图 8](figures/main/01_baselines.pdf) | 四种分类器 | `baseline_*` · `pooled` | [plot_single_column.py](src/figures/plot_single_column.py) |
| [图 9](figures/main/02_confusions.pdf) | 混淆矩阵 | LightGBM：[主集](predictions/full/baseline_lightgbm/predictions.csv) · [低 BER](predictions/low_ber/baseline_lightgbm/predictions.csv) | [`confusion()`](src/figures/plot_results.py) |
| [图 10](figures/main/representation_comparison.pdf) | 信号表示与融合 | `modality_*` · `baseline_logistic_regression` | [plot_single_column.py](src/figures/plot_single_column.py) |
| [图 11](figures/main/magnitude_comparison.pdf) | 五分类召回率 | [召回率](metrics/fiveclass_magnitude_recall.csv) · `mode = common_all_settings` | [`magnitudes()`](src/figures/plot_results.py) |
| [图 12](figures/main/binary_magnitude_comparison.pdf) | 分档二分类检测 | [共同工况结果](metrics/magnitude_matched.csv) | [plot_core_analysis.py](src/figures/plot_core_analysis.py) |
| [图 13](figures/main/exact_cell_holdout.pdf) | 完整工况留出 | `holdout_exact_cell` · `fold != pooled` | [plot_single_column.py](src/figures/plot_single_column.py) |
| [图 14](figures/main/03_condition_transfer.pdf) | 逐个取值的迁移结果 | [14 行结果](metrics/summary.csv) · `fold != pooled` | 见下方筛选代码。 |
| [图 15](figures/main/signal_ablation_summary.pdf) | 信号对照与频谱消融 | [绘图数据](metrics/core_control_figure_inputs.csv) · `pairwise_distance_*` | [plot_core_analysis.py](src/figures/plot_core_analysis.py) |

| 表格 | 数据与筛选 | 取值 |
|---|---|---|
| 表 1 类别计数 | 将[采集索引](data_dictionary/capture_index.csv)按 `diagnosis_label` 分组。 | 分别统计总记录数、`dsp_valid` 为真和为假的记录数、`low_ber` 为真的记录数。 |
| 表 2 五分类误报与漏报 | [指标汇总](metrics/summary.csv)中的 `baseline_*` | `normal_false_alarm`、`fault_missed_detection` |
| 表 3 二分类检测 | [指标汇总](metrics/summary.csv)中的 `binary_*` 及[连续分数](predictions/binary_fault_scores.csv) | `fault_f1` 及表 2 的两项错误率 |
| 表 4 评价协议 | [指标汇总](metrics/summary.csv)中仅取 `full/` 下的 `baseline_lightgbm`、`common_support`、`holdout_exact_cell`、`holdout_lp_id`、`holdout_modulation`、`holdout_distance_km` | `n`、`groups`、`macro_f1` 及两项错误率 |

**图 14。** [通用迁移绘图函数](src/figures/plot_results.py)显示各协议的合并结果。在仓库根目录运行以下代码，即可提取论文中每个留出值的估计及区间上下限，共 14 行：

```python
import pandas as pd

m = pd.read_csv("metrics/summary.csv")
tasks = ["holdout_lp_id", "holdout_modulation", "holdout_distance_km"]
take = m.experiment.str.split("/").str[-1].isin(tasks) & m.fold.ne("pooled")
print(m.loc[take, ["experiment", "fold", "macro_f1", "macro_f1_low", "macro_f1_high"]])
```

图 11–12 的共同工况可用[幅度核验脚本](src/evaluation/verify_severity_support.py)复核。同日跨功率对照见[训练代码](src/evaluation/reference_audit.py#L84-L94)、[合并结果](metrics/reference/summary.json#L760-L775)（`same_day0all`）和[两个方向的得分](metrics/reference/summary.json#L897-L901)（`directionsall`）。

## 许可

[数据集许可](LICENSE)为 CC BY 4.0。`src/` 和 `scripts/` 尚未单独指定软件许可，软件复用授权请联系维护者。
