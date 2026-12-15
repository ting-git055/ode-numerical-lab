# 可复现实验结果

本目录由 [`scripts/run_experiments.py`](../scripts/run_experiments.py) 生成，**不要手工修改 CSV/JSON**。
重新计算并覆盖：

```bash
python scripts/run_experiments.py
```

只重新计算并校验现有文件（CI 使用的模式）：

```bash
python scripts/run_experiments.py --check
```

实验依赖的版本记录在 [`benchmark_metadata.json`](benchmark_metadata.json) 中：
NumPy 2.4.6、pandas 2.3.3；实验在 Python 3.11 下运行。所有计算使用 `float64`。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| [`benchmark_summary.csv`](benchmark_summary.csv) | 基准方程在目标步长 `h = 0.1`、`N = 30` 下，三种方法的终点绝对误差与最大绝对误差 |
| [`benchmark_error_curves.csv`](benchmark_error_curves.csv) | 同一组网格上的逐步数值解、精确解与绝对误差 |
| [`benchmark_convergence.csv`](benchmark_convergence.csv) | `N = 20, 40, 80, 160, 320, 640` 的收敛阶实验（长表） |
| [`validation_exponential_convergence.csv`](validation_exponential_convergence.csv) | 第二算例 `y' = y, y(0)=1, x∈[0,1]` 的收敛阶复核 |
| [`benchmark_metadata.json`](benchmark_metadata.json) | 方程、精确解、误差定义、步长规则、依赖版本等元数据 |

## 基准算例的末级结果

`p` 由相邻两级步长的最大绝对误差之比估计：
`p = log(E_prev / E) / log(h_prev / h)`。

| 方法 | 理论阶 | E(N=320) | E(N=640) | 末级观测阶 p |
| --- | ---: | ---: | ---: | ---: |
| 欧拉法 | 1 | 4.345e-03 | 2.164e-03 | 1.006 |
| 改进欧拉法 | 2 | 2.733e-05 | 6.784e-06 | 2.010 |
| RK4 | 4 | 4.811e-10 | 2.983e-11 | 4.011 |

`N = 640` 对应的实际步长为 `h = 0.0046875`。完整的六行实验数据见
[`benchmark_convergence.csv`](benchmark_convergence.csv)；文字分析见
[`docs/experiment_report.md`](../docs/experiment_report.md)。

## 复现性校验做了什么

`--check` 会重新计算全部实验，并与本目录中已提交的结果按以下容差比较：
数值列相对误差 `1e-7`、绝对误差 `1e-12`（允许 NaN 对齐），文本列要求完全一致；
同时校验元数据中的基准方程与实验设置。它不依赖网络，也不重绘图片。
