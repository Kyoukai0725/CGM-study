# CGM-study

餐后血糖弛豫的临界慢化（critical slowing down, CSD）分析代码。本仓库只包含可运行脚本与依赖说明，**不含原始 CGM / 临床数据，也不含处理后的表格和图**。

## 数据

代码默认读取本地已下载的公开数据，需自行放到仓库根目录对应位置：

1. **发现队列**：Hall et al., *Glucotypes reveal new patterns of glucose dysregulation*, PLoS Biology 2018  
   - `pbio.2005143.s010.gz`（CGM）  
   - `pbio.2005143.s014.db`（临床表）  
   - `pbio.2005143.s015.tsv`（标准化餐）  
   - 也可放在 `Glucotypes reveal new patterns of glucose dysregulation/` 下
2. **外部验证**：CGMacros 日期平移脱敏版  
   - `CGMacros/CGMacros_dateshifted365/CGMacros`

路径约定见 `cgm_pipeline/config.py`。

## 环境

```bash
pip install -r cgm_pipeline/requirements.txt
```

依赖：pandas、numpy、scipy、matplotlib、statsmodels、pysindy。

## 运行

在仓库根目录执行：

```bash
# Glucotypes 主流程 Phase 1–4
python -m cgm_pipeline.run_all

# CSD 三联征
python -m cgm_pipeline.csd_triad

# MBAM 临床对照
python -m cgm_pipeline.phase5_mbam

# Duffing 仿真裁决
python -m cgm_pipeline.sim_duffing_sindy_mbam

# CGMacros 外部验证（CSD → OGTT → 三代指标对照）
python -m cgm_pipeline.run_external

# 相位随机化 null
python -m cgm_pipeline.phase_random_null
```

分项入口还包括 `cgmacros_csd`、`cgmacros_ogtt`、`cgmacros_benchmark`、`glucotypes_benchmark`。

运行后，处理结果和图会写到本地 `cgm_pipeline/data_processed/`、`cgm_pipeline/figures/` 以及根目录 `data_processed/`、`figures/`。这些输出已被 `.gitignore` 排除。

## 代码结构

| 文件 | 作用 |
|---|---|
| `config.py` | 路径、时间窗、QC 与拟合参数 |
| `io_load.py` / `cgmacros_io.py` | 读取 Glucotypes / CGMacros |
| `phase1_slice.py` | 玉米片餐脉冲切片与 QC |
| `phase2_csd.py` / `csd_core.py` / `csd_triad.py` | 弛豫拟合与 CSD 三联征 |
| `phase3_potential.py` | 动态势阱 |
| `phase4_sindy.py` | SINDy 降阶方程 |
| `phase5_mbam.py` | MBAM 约化与临床对照 |
| `sim_duffing_sindy_mbam.py` | Duffing 仿真 |
| `metrics_traditional.py` / `benchmark_traditional.py` | 传统指标与对照 |
| `run_all.py` / `run_external.py` | 主流程与外部验证入口 |

## 许可

MIT，见 [LICENSE](LICENSE)。
