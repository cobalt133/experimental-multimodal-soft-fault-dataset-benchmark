# 实验多模态软故障数据与基准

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

## 许可

[数据集许可](LICENSE)为 CC BY 4.0。`src/` 和 `scripts/` 尚未单独指定软件许可，软件复用授权请联系维护者。
