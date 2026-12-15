# 常微分方程数值解法实验台

> 同一个初值问题，分别用欧拉法、改进欧拉法和 RK4 求解：调步长、看误差、验证收敛阶。

[GitHub 仓库](https://github.com/ting-git055/ode-numerical-lab) ·
[![CI](https://github.com/ting-git055/ode-numerical-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ting-git055/ode-numerical-lab/actions/workflows/ci.yml)

`Python 3.11` · `NumPy 2.4.6` · `Streamlit 1.68.0` · `Plotly 7.1.0` · `88 项测试通过`

![ODE 数值解法实验台界面](docs/images/app-overview.png)

这是一个面向数值分析学习的交互式实验项目。它从零实现三种经典单步法，支持自定义一阶常微分方程，
并把数值解、精确解、误差曲线、误差表和收敛阶实验放在同一个 Streamlit 页面里。
项目重点关注一件事：**步长减半时，误差到底以什么速度下降，以及这个现象如何与理论阶对应。**

## 项目做了什么

- **从零实现三种求解器**：显式欧拉法、改进欧拉法（Heun / 显式梯形法）、经典四阶龙格–库塔法（RK4），
  只使用 NumPy 数组和 Python 循环，不依赖 SciPy 的 ODE 求解器。
- **支持自定义一阶 ODE 初值问题**：输入 `y' = f(x, y)`、初始条件、区间与目标步长；
  另含三个带解析解的内置算例。
- **像同一道题一样比较**：三种方法在完全相同的网格上推进。若目标步长不能整除区间长度，
  会自动取 `N = ceil((x_end - x0) / h_target)`，令实际步长 `(x_end - x0) / N ≤ h_target`，并保证终点落在网格上。
- **误差与收敛阶实验**：输出终点绝对误差、全局最大绝对误差、逐步误差表、双对数误差曲线，
  并自动执行 `N = 20 → 640` 的步长减半实验，估计每种方法的观测收敛阶。
- **交互式可视化**：用 Streamlit 搭建实验台界面，用 Plotly 绘制可缩放、可悬停的图形；
  提供误差表与结果 CSV 下载。
- **可复现的工程配套**：固定依赖版本、命令行实验脚本、88 项 pytest / Streamlit AppTest 测试、
  GitHub Actions 工作流、真实运行截图和 10 秒演示 GIF。

## 演示

![调整步长与收敛阶验证演示](docs/demo.gif)

> GIF 演示了把目标步长 `h` 从 `0.25` 调到 `0.00625` 的过程：左侧参数变化后，
> 误差指标、误差曲线和误差表同步更新；随后页面滚动到收敛阶验证区域。
> 动图为 10.0 秒、9 帧。

更多界面截图：

| 误差表与误差指标 | 收敛阶验证 |
| --- | --- |
| [![误差表界面](docs/images/app-error-table.png)](docs/images/app-error-table.png) | [![收敛阶界面](docs/images/app-convergence.png)](docs/images/app-convergence.png) |

## 数学原理

对一阶初值问题

$$
y' = f(x,y), \qquad y(x_0)=y_0,
$$

记网格点上的数值解为 $y_n$、局部步长为 $h$。三种方法的递推格式为：

**欧拉法（显式）**

$$
y_{n+1}=y_n+h f(x_n,y_n).
$$

**改进欧拉法（Heun / 显式梯形法）**

$$
\tilde y_{n+1}=y_n+h f(x_n,y_n),\qquad
y_{n+1}=y_n+\frac{h}{2}\left[f(x_n,y_n)+f(x_{n+1},\tilde y_{n+1})\right].
$$

**经典四阶龙格–库塔法（RK4）**

$$
\begin{aligned}
k_1&=f(x_n,y_n),\\
k_2&=f\!\left(x_n+\frac{h}{2},\,y_n+\frac{h}{2}k_1\right),\\
k_3&=f\!\left(x_n+\frac{h}{2},\,y_n+\frac{h}{2}k_2\right),\\
k_4&=f\!\left(x_n+h,\,y_n+h k_3\right),\\
y_{n+1}&=y_n+\frac{h}{6}(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

**局部截断误差与全局误差**：先假设前一步精确，比较数值方法走一步的结果与精确解在这一步上的差，
得到单步局部截断误差；再考虑约 $L/h$ 步的误差累积，得到全局误差。在右端函数足够光滑、方法稳定的前提下：

| 方法 | 单步局部截断误差 | 全局误差 | 理论阶 $p$ |
| --- | --- | --- | ---: |
| 欧拉法 | $O(h^2)$ | $O(h)$ | 1 |
| 改进欧拉法 | $O(h^3)$ | $O(h^2)$ | 2 |
| RK4 | $O(h^5)$ | $O(h^4)$ | 4 |

**实验中的误差与观测阶定义**。本项目使用整条网格上的最大绝对误差

$$
E(h)=\max_{0\le n\le N}\left|y_n-y^*(x_n)\right|,
$$

并用相邻两级步长估计观测阶：

$$
p=\frac{\ln(E_{\text{prev}}/E_{\text{curr}})}{\ln(h_{\text{prev}}/h_{\text{curr}})}.
$$

当步长逐次减半时，这个式子就是常见的 $p\approx\log_2(E(2h)/E(h))$。
需要特别区分：`h` 减半后，欧拉法误差约变为原来的 $1/2$，改进欧拉法约 $1/4$，RK4 约 $1/16$。
这也是实验中三条双对数直线斜率分别接近 1、2、4 的原因。

## 基准实验与结果

### 基准问题

$$
y'=-2y+x,\qquad y(0)=1,\qquad x\in[0,3],
$$

精确解为

$$
y^*(x)=\frac{5}{4}e^{-2x}+\frac{x}{2}-\frac{1}{4}.
$$

它由积分因子 $e^{2x}$ 求得，并满足 $y^*(0)=1$。选择这个算例是因为解先经历衰减暂态、随后跟随线性强迫项，
误差会在区间内部出现峰值；它比“误差只在终点最大”的简单问题更能体现全局误差指标的意义。

### 当前步长下的误差

目标步长 `h = 0.1`、`N = 30`，所有数据由当前代码实时计算，对应
[`results/benchmark_summary.csv`](results/benchmark_summary.csv)：

| 方法 | 理论阶 | 终点绝对误差 | 最大绝对误差 | 最大误差位置 |
| --- | ---: | ---: | ---: | ---: |
| 欧拉法 | 1 | 1.551e-03 | 5.025e-02 | x = 0.5 |
| 改进欧拉法 | 2 | 1.474e-04 | 3.576e-03 | x = 0.5 |
| RK4 | 4 | 2.930e-07 | 7.246e-06 | x = 0.5 |

在相同网格上，RK4 的**全局最大误差**约为欧拉法的 $1/6934.6$。
同时可以看到，欧拉法在终点处的误差（约 $1.55\times10^{-3}$）明显小于区间中的最大误差（约 $5.02\times10^{-2}$）。
因此本项目的收敛阶实验统一使用最大绝对误差 $E(h)$，避免只看终点而低估误差。

### 步长减半与观测收敛阶

固定区间，让步数 `N` 逐次加倍：
`N = 20, 40, 80, 160, 320, 640`，对应 `h = 0.15, 0.075, 0.0375, 0.01875, 0.009375, 0.0046875`。
最后两级的计算结果如下（完整六行见 [`results/benchmark_convergence.csv`](results/benchmark_convergence.csv)）：

| 方法 | 理论阶 | E(N=320) | E(N=640) | 末级观测阶 p |
| --- | ---: | ---: | ---: | ---: |
| 欧拉法 | 1 | 4.345e-03 | 2.164e-03 | **1.006** |
| 改进欧拉法 | 2 | 2.733e-05 | 6.784e-06 | **2.010** |
| RK4 | 4 | 4.811e-10 | 2.983e-11 | **4.011** |

![收敛阶验证界面](docs/images/app-convergence.png)

这组实验说明：

1. 末级观测阶分别落在理论值 1、2、4 附近，且与误差随步长减半的下降比例一致。
2. 中间步长上的观测阶会偏离理论值。例如 RK4 在 `N=20 → 40` 时的观测阶为 4.175，
   随步长减小才降到 4.011。这是预渐近区（pre-asymptotic）高阶误差项仍显着时的正常现象，
   所以判断“阶”要看随 `h → 0` 的趋势，而不是某一个固定步长上的单个比值。
3. 作为第二算例，`y' = y, y(0)=1, x∈[0,1], y*=e^x` 的末级观测阶为
   **0.998 / 1.998 / 3.987**（[`results/validation_exponential_convergence.csv`](results/validation_exponential_convergence.csv)）。
   其中 RK4 在最后一级的误差约为 $1.36\times10^{-13}$，已接近 `float64` 的舍入误差影响；
   这是双精度实验的精度边界，而不是理论阶失效。

完整的实验设计、逐级数据、解释、运行环境和复现步骤见
[`docs/experiment_report.md`](docs/experiment_report.md)。

## 快速开始

要求 Python 3.11（本项目在 Python 3.11.8、Windows 下开发和验证）。

```bash
git clone https://github.com/ting-git055/ode-numerical-lab.git
cd ode-numerical-lab

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

浏览器打开 <http://localhost:8501>。

### 运行测试

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

当前测试结果：**88 passed**。

### 复现实验数据

```bash
# 重新计算并覆盖 results/ 中的 CSV / JSON
python scripts/run_experiments.py

# 只重新计算并与已提交结果比较（CI 使用这一条）
python scripts/run_experiments.py --check
```

实验脚本的数学口径与界面一致：`N = ceil((x_end - x0) / h_target)`、误差取全网格最大值、
观测阶由相邻两级步长计算。元数据中记录了 NumPy、pandas 版本和基准设置。

### 可选：重新生成截图与 GIF

先在一个终端保持 `streamlit run app.py` 运行，再执行：

```bash
python scripts/capture_assets.py --url http://127.0.0.1:8501
```

脚本使用 Selenium 驱动本机 Edge（也支持 `--browser chrome`）截取真实页面并合成 10 秒 GIF；
首次使用由 Selenium Manager 解析浏览器驱动。没有浏览器环境时不影响应用运行与测试，仓库内已提交现成图片。

## 输入规则、表达式安全与界面说明

- 右端函数 `f(x, y)` 支持变量 `x`、`y`，常量 `pi`、`e`，运算符 `+ - * / **`（也可写 `^`），
  以及 `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`sinh`、`cosh`、`tanh`、`exp`、`log`/`ln`、`log10`、`sqrt`、`abs`、`sign`、`floor`、`ceil`。
- 精确解 `y*(x)` 只能使用变量 `x`。它是**由使用者提供、由使用者保证正确性**的解析表达式，
  本应用不调用符号求解器，也不会自动推导精确解。
- 若精确解在初始点处的值与 `y₀` 不一致，界面会给出警告，但仍允许继续，便于研究“提供错误参考解”时误差表的含义。
  更准确地说，应用只检查了 `x₀` 处的一致性，无法验证表达式是否在整个区间上满足原方程。
- 取消勾选“使用精确解计算误差”后，仅展示数值解，误差曲线、误差表和收敛阶实验会隐藏。
- 侧边栏的目标步长会按上述取整规则自动对齐到区间端点；主界面的“有效步长 h”与“步数 N”显示真正参与计算的网格。
- 若右端函数返回非有限值或显式迭代发散（例如步长对当前方程过大），应用会报错并提示缩小步长，而不会静默给出图线。

### 表达式解析与安全

`ode_lab/expressions.py` 不使用 `eval` / `exec`，而是先解析表达式语法树，再按白名单直接解释执行：

- **变量限制**：`f(x, y)` 只能使用变量 `x`、`y`；精确解只能使用 `x`；常量仅 `pi`、`e`。
- **函数白名单**：只允许 `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`sinh`、`cosh`、`tanh`、`exp`、`log`/`ln`、`log10`、`sqrt`、`abs`、`sign`、`floor`、`ceil`。
- **语法白名单**：只允许数字、变量、一元正负号、`+ - * / **`（`^` 会归一化为 `**`）和函数调用；属性访问、下标、字符串、lambda、列表/集合推导式、比较、布尔运算、关键字参数和任意导入都会被拒绝。
- **规模限制**：表达式最长 240 个字符，AST 节点数不超过 250 个，避免超长或过于复杂的输入。
- **错误处理**：语法错误、未知变量/函数、非法语法会被转换成中文的 `ExpressionError`；求解过程中的非有限值、溢出和发散由 `SolverError` 捕获，并在界面上显示为可读错误，而不是直接抛出 traceback。
- **输入归一化**：支持 Unicode 减号、全角括号、`×`、`÷`、`π` 等常见写法；乘法仍需显式写出（例如 `2*x` 而不是 `2x`）。

## 项目结构

```text
ode-numerical-lab/
├── app.py                            # Streamlit 主界面
├── assets/style.css                  # 页面样式
├── ode_lab/
│   ├── solvers.py                    # 欧拉法、改进欧拉法、RK4
│   ├── expressions.py                # AST 白名单表达式解析
│   ├── analysis.py                   # 误差、收敛阶实验
│   ├── plotting.py                   # Plotly 图形
│   └── benchmarks.py                 # 内置算例与收敛阶步数
├── scripts/
│   ├── run_experiments.py            # 生成 / 校验可复现实验数据
│   └── capture_assets.py             # 截屏与 10 秒 GIF
├── tests/                            # 88 项测试
├── results/                          # CSV / JSON 实验结果
├── docs/
│   ├── demo.gif                      # 10 秒演示动图
│   ├── experiment_report.md          # 实验报告
│   ├── resume_bullets.md             # 简历描述与面试要点
│   └── images/                       # 真实运行截图
├── requirements.txt                  # 运行时依赖（固定版本）
├── requirements-dev.txt              # 测试与截图工具
├── .streamlit/config.toml            # Streamlit 主题与本地配置
├── .github/workflows/ci.yml          # CI 工作流
└── README.md
```

## 工程与验证

- **分层结构**：纯数值计算在 `ode_lab/solvers.py`，误差与收敛阶在 `ode_lab/analysis.py`，表达式解析在 `ode_lab/expressions.py`，预设参数在 `ode_lab/benchmarks.py`，绘图在 `ode_lab/plotting.py`，Streamlit 页面逻辑只在 `app.py`。算法和分析可以脱离页面单独测试、导入和复用。
- **表达安全**：AST 白名单直接解释执行；变量、函数、语法、长度和节点数均有限制，解析与求值异常转为中文提示。实现细节和输入规则见上文“表达式解析与安全”。
- **复现校验**：`scripts/run_experiments.py --check` 已在本地通过；GitHub Actions 工作流每次 push / PR
  在 Ubuntu + Python 3.11 上执行同样的 `pytest` 与 `--check` 两条命令，当前 `main` 分支的 CI 已通过（见顶部 badge）。
- **依赖固定**：`requirements.txt` 固定 `numpy==2.4.6`、`pandas==2.3.3`、`plotly==7.1.0`、`streamlit==1.68.0`。

### 关键测试点

- 三种方法在已知解析解上的误差范围：`test_methods_have_expected_accuracy_on_exponential_problem`（`tests/test_solvers.py`）。
- 输出数组长度为 `N + 1`、初值被严格保留：`test_all_methods_preserve_initial_condition_and_grid_length` 与 `test_solution_grid_and_metadata`。
- 目标步长不能整除区间时的实际步长、步数和对齐：`test_grid_lands_on_endpoint_when_target_step_does_not_divide_interval`。
- 观测阶接近理论阶 1、2、4：`test_observed_orders_on_exponential_problem_match_theory`（`tests/test_solvers.py`），以及 `test_benchmark_convergence_orders_match_theory`、`test_second_validation_case_orders_match_theory`（`tests/test_analysis.py`）。
- 最大绝对误差、终点误差和观测阶公式：`test_error_metrics_are_consistent_with_arrays` 检查终点误差、最大值、最大值位置和二者不等价；`test_observed_order_matches_manual_error_ratio` 用误差比手动重算并核对 `observed_order`。
- 无精确解时的行为：`test_solver_contract_does_not_require_an_exact_solution` 验证求解器层不依赖精确解；`test_hiding_exact_solution_removes_error_views` 验证界面只展示数值解并隐藏误差/收敛阶视图。
- 非法表达式、`x_end <= x0`、步数超过上限、右端函数或精确解出现非有限值时的可读提示：`test_invalid_expression_is_reported_as_error_not_exception`、`test_invalid_interval_is_reported_as_error_not_exception`、`test_too_many_steps_is_reported_as_error_not_exception`、`test_nonfinite_rhs_is_reported_as_error_not_exception`、`test_nonfinite_exact_solution_is_reported_as_error_not_exception`（`tests/test_app.py`）。
- 算法边界情况：欧拉递推、改进欧拉预测–校正手算值、RK4 一步四阶 Taylor、非整除步长网格、目标步长大于区间、初始值不一致警告、未知方法、非有限 RHS、截断精度和零误差序列。
- 表达式安全：标量/向量求值、优先级、函数白名单、长度限制，以及拒绝属性访问、下标、lambda、列表推导、未知函数、导入和危险调用（`tests/test_expressions.py`）。
- 界面关键交互：默认渲染、切换步长、切换预设、自定义方程、隐藏精确解、非法输入错误提示、初始值不一致警告、恢复预设参数、三个 CSV 下载的列结构与文件名校验（`tests/test_app.py`，基于 Streamlit 官方 `AppTest`）。

本地实测结果（Windows、Python 3.11.8、上述依赖，88 项测试）：

```text
python -m pytest -q
88 passed

python scripts/run_experiments.py --check
OK：已有结果与重新计算结果一致
```

## 适用范围与局限性

- **只支持一阶标量常微分方程**：当前处理 `y' = f(x, y)` 的初值问题；不支持高阶方程、一阶方程组、边值问题或延迟微分方程。高阶标量方程可以通过引入新变量化为方程组，但这不在当前实现范围内。
- **只使用固定步长显式单步法**：欧拉法、改进欧拉法和 RK4 都是显式单步法；不含自适应步长、误差估计器、步长控制、稠密输出或事件检测。
- **误差分析需要精确解或可信参考解**：当前版本只接受用户手填的解析精确解；没有精确解时只能展示数值解，不能计算误差、误差表和收敛阶。真实问题若没有解析解，需要使用高精度参考解或步长加倍法等误差估计手段，后者尚未在本项目中实现。
- **不适用于刚性方程的一般性求解**：显式方法的稳定域有限，刚性方程会迫使步长取得非常小；本项目没有隐式方法或刚性方程专用求解器，不应把它当作刚性问题的通用求解工具。
- **浮点精度和步长过小时会出现舍入误差平台**：所有计算使用 `float64`。当截断误差降到与舍入误差相当（约 $10^{-15}$ 量级）后，继续减小步长不会再按理论斜率降低误差，观测阶会开始波动，甚至可能出现误差平台或轻微反弹。第二算例 `y' = y` 在 `N=640` 时 RK4 的观测阶降到约 3.987 就是这个现象；这不表示理论上 RK4 只有三阶。
- **精确解由使用者负责**：项目没有符号求解模块；自定义方程时，精确解需要手动填写。应用只检查精确解在 `x₀` 处是否与 `y₀` 一致，无法验证该表达式是否在整个区间上满足原方程。这样做是为了把范围保持在数值方法本身，并避免把符号求解的正确性混入误差对比。
- **误差指标**：收敛阶使用最大绝对误差；同时展示终点误差是为了说明二者不等价。
- **成本**：欧拉法、改进欧拉法、RK4 每步分别需要 1、2、4 次右端函数求值。本项目报告的是误差与收敛阶，没有把“相同精度下的实际耗时”当作已完成指标；运行时性能取决于实现语言、表达式和步数，如需性能结论应另做基准测试。
- **形态**：当前是一个可在本地运行的 Streamlit 应用，不是已经部署到公网的在线服务；README 中的截图和 GIF 都来自这台机器上的真实运行。项目不调用任何在线模型或外部 API。

## 简历与面试

可直接使用的简历描述和面试讲法放在 [`docs/resume_bullets.md`](docs/resume_bullets.md)。
其中的数字均来自本仓库已提交的实验结果、测试输出和截图，没有编造的部署地址、用户量或性能数据。

## 后续可扩展

- 加入自适应步长方法（如步长加倍法、Dormand–Prince / RK45）并与固定步长对比右端函数调用次数。
- 加入一阶方程组，观察向量形式下同样的阶数理论。
- 做稳定性区域可视化，讨论显式欧拉法在刚性方程上的失败。
- 部署为在线演示，并增加任意精度（`Decimal` / mpmath）模式研究舍入误差下限。
- 增加导出全部图表的静态图片功能。

## 参考

- R. L. Burden, J. D. Faires, A. M. Burden. *Numerical Analysis*, 10th ed. Cengage, 2016.
- E. Hairer, S. P. Nørsett, G. Wanner. *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed. Springer, 1993.
- Streamlit 官方文档：<https://docs.streamlit.io/>
- Plotly Python 官方文档：<https://plotly.com/python/>

## License

MIT License，见 [LICENSE](LICENSE)。
