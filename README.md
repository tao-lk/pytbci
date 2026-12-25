# pytbci

`pytbci` 是面向文本因果推断的主题测量包，发行名为 `pytbci`，导入名为 `tbci`，当前版本 `0.0.2`。核心数值计算由 `tbci-core` 提供，Python 绑定通过单个 `cp38-abi3` wheel 覆盖 CPython 3.8 至 3.12。

## 安装

```powershell
pip install pytbci
```

开发安装：

```powershell
maturin develop --release
```

可选依赖按需安装：

| extra | 用途 |
| --- | --- |
| `viz` | `matplotlib` 与 `plotly`，用于 `tbci.viz` 出图 |
| `formula` | `formulaic`，用于公式接口 |
| `data` | `pandas`，用于 DataFrame 输入输出 |
| `test` | `pytest` 与 `scipy`，用于测试与 Hungarian 对齐 |

```powershell
pip install "pytbci[viz]"
pip install "pytbci[formula,data]"
```

## 最小示例

```python
import tbci
m = tbci.LDA(num_topics=5, seed=13).fit(docs)
```

完整可运行示例：

```python
import tbci

docs = [
    ["cat", "dog", "pet"],
    ["cat", "kitten", "vet"],
    ["dog", "puppy", "pet"],
    ["star", "moon", "sky"],
    ["planet", "star", "orbit"],
    ["moon", "sun", "sky"],
    ["cat", "pet", "puppy"],
    ["planet", "orbit", "star"],
]
m = tbci.LDA(num_topics=5, seed=13).fit(docs)
print(m.topic_word.shape)
```

## 13个模型分档

| 档位 | 模型 | 定位 | `model_family` | 主题比例不确定性 |
| --- | --- | --- | --- | --- |
| core | `STM` | 结构与内容协变量主题模型 | `logistic_normal` | 后验抽样，`posterior_theta_samples` |
| core | `KeyATM` | 关键词锚定主题模型 | `dirichlet` | 后验抽样，优先 `theta_draws` |
| core | `STS` | 情感话语扩展主题模型 | `logistic_normal` | 后验抽样，含主题与情感维度校验 |
| design | `DMR` | 协变量驱动主题流行率模型 | `dirichlet` | 后验抽样，优先 `theta_draws` |
| design | `GDMR` | 连续元数据光滑主题密度模型 | `dirichlet` | 后验抽样，优先 `theta_draws` |
| design | `SAGE` | 内容调节与措辞差异模型 | `dirichlet` | 主题比例有后验，词分布为变分点估计 |
| design | `DTM` | 动态主题模型 | `none` | 无主题比例后验，需外部 bootstrap |
| design | `DETM` | 动态嵌入主题模型 | `none` | 无主题比例后验，需外部 bootstrap |
| design | `TopicsOverTime` | 时间连续主题流行率模型 | `none` | 无主题比例后验，需外部 bootstrap |
| measure | `LDA` | 无监督主题模型 | `dirichlet` | 后验抽样，优先 `theta_draws` |
| measure | `CTM` | 相关主题模型 | `logistic_normal` | 变分 logistic-normal 后验抽样 |
| measure | `Scholar` | 嵌入正则化主题模型 | `none` | 无主题比例后验，需外部 bootstrap |
| measure | `SupervisedLDA` | 监督主题模型 | `dirichlet` | 后验抽样，优先 `theta_draws` |

## 文本预处理与停用词

停用词资源由 `scripts/update_stopwords.py` 合并去重生成，来源包括 `stopwords-iso`、NLTK 可用语言停用词、项目根目录 `stopwords-master` 中文词库与 jieba 分析器已配置停用词。`tbci.shared.stopwords.stopwords("zh")` 和 `stopwords("en")` 默认读取合并后的词表，`merged=False` 可回到原始 ISO 词表。

`tbci.shared.stopwords.filter_stopwords`、`tbci.tokenize` 与 `tbci.from_dataframe` 接受 `keep_words`、`custom_stopwords` 与 `domain_dict`。保留词优先级高于内置停用词和自定义停用词。

```python
import tbci
from tbci.shared.tokenization import Tokenizer

tokens = tbci.tokenize(
    "国务院发布人工智能政策",
    stopwords="zh",
    custom_stopwords={"发布"},
    keep_words={"国务院"},
    domain_dict=["国务院", "人工智能", "政策"],
)

tok = Tokenizer(
    backend="auto",
    language="zh",
    stopwords="zh",
    keep_words={"基层治理"},
    custom_stopwords={"本文"},
    domain_dict={"基层治理": 50000, "人工智能": 50000},
)
docs = [tok("本文讨论基层治理与人工智能政策")]
```

`Tokenizer` 不绑定具体语言或分词实现。`backend` 支持 `regex`、`jieba`、`auto` 与自定义可调用对象；领域词典会作为保留词加入 jieba 私有分词器，避免领域词被切碎。未安装 jieba 时 `auto` 自动退回正则分词。

## 五角色因果适配层

`tbci.causal` 把13个模型的输出整理为结果、中介、暴露、混杂、机制五类测量与设计产物，只提供矩阵、抽样、设计表、折编号和分层结果，不拟合因果估计器，也不为无后验模型伪造区间。

```python
import tbci
from tbci import causal

docs = [["cat", "dog"], ["star", "moon"], ["cat", "pet"], ["planet", "star"]]
m = tbci.LDA(num_topics=2, seed=13).fit(docs)
measurement = causal.extract(m, corpus=docs, nsims=25, seed=0)
print(measurement.uncertainty, measurement.theta_draws.shape)
```

`causal.extract` 的 `uncertainty` 只取 `posterior`、`external_bootstrap`、`none` 三值。对 `DTM`、`DETM`、`TopicsOverTime`、`Scholar` 传入 `external_draws` 后标记为 `external_bootstrap`，形状必须为 `(S, D, K)`，每行非负且和为1。`causal.topic_exposure` 在无抽样模型上拒绝多重插补并提示外部 bootstrap；`causal.topic_outcome` 在无抽样模型上省略 `ci_low` 与 `ci_high` 列。

## 计量与因果识别子包

`tbci.empirical` 是原生计量与因果识别子包，运行期只依赖 Python 标准库与 NumPy，不调用 SciPy、statsmodels、linearmodels、pandas 或 scikit-learn。子包独立导入，不改变根 `tbci.__all__` 的 24 项契约，也不会让 `import tbci` 加载可选依赖。

```python
from tbci.empirical import OLS, WLS, IV2SLS, PanelOLS, twfe_did, rdrobust
```

### 已实现接口

| 模块 | 主要接口 | 用途 |
| --- | --- | --- |
| 线性模型 | `OLS`、`WLS`、`ols`、`wls` | 参数估计、经典标准误、HC0 至 HC3、单向与双向聚类标准误 |
| 工具变量 | `IV2SLS`、`IVResult`、`FirstStageResults` | 两阶段最小二乘、第一阶段诊断、弱工具检验、Anderson-Rubin 区间 |
| 面板数据 | `PanelOLS`、`PanelResult` | 单向与双向固定效应、within 变换、稳健与聚类协方差、within 与 inclusive R² |
| 双重差分 | `twfe_did`、`event_study`、`pretrend_test` | TWFE 平均处理效应、事件研究动态效应、预趋势联合 Wald 检验 |
| 断点回归 | `rdbwselect`、`rdrobust`、`BandwidthResult`、`RDResult` | CCT 带宽选择、偏差校正估计、最近邻与聚类方差、模糊断点 |
| 倾向得分 | `fit_logit`、`propensity_score`、`ps_weights` | 逻辑倾向得分、ATE/ATT/ATC/ATO/ATM 权重、重叠性截断 |
| 匹配与 IPW | `nearest_neighbor_match`、`ipw`、`aipw`、`standardized_mean_differences` | 最近邻与卡尺匹配、逆概率加权、增广逆概率加权、平衡性诊断 |
| 诊断 | `vif`、`condition_number`、`design_diagnostics`、`balance_table`、`overlap_diagnostics` | 共线性、条件数、组间平衡、共同支撑与极端得分 |
| 外部对接 | `as_arrays`、`to_dataframe`、`to_result_dict`、`from_statsmodels_result`、`from_linearmodels_result`、`from_statspai_result` | 显式输入输出转换；外部库只在接口内按需加载 |

### 线性模型与工具变量

```python
import numpy as np
from tbci.empirical import OLS, WLS, IV2SLS

rng = np.random.default_rng(42)
n = 200
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
x = np.column_stack([np.ones(n), x1, x2])
y = 0.5 + 1.2 * x1 - 0.4 * x2 + rng.normal(size=n)

fit = OLS(y, x, columns=["const", "x1", "x2"]).fit(cov_type="HC3")
print(fit.summary())

wfit = WLS(y, x, weights=rng.uniform(0.5, 2.0, n)).fit(cov_type="cluster", groups=rng.integers(0, 20, n))

instrument = 0.8 * x1 + rng.normal(size=n)
endog = 0.6 * instrument + rng.normal(size=n)
iv_y = 0.5 + 1.0 * endog - 0.3 * x2 + rng.normal(size=n)
iv_exog = np.column_stack([np.ones(n), x2])
iv = IV2SLS(iv_y, iv_exog, endog, instrument, columns=["const", "x2", "endog"]).fit(cov_type="robust")
print(iv.summary())
print(iv.first_stage_diagnostics())
```

`OLS` 与 `WLS` 支持 `cov_type` 取值 `nonrobust`、`HC0` 至 `HC3`、`cluster` 与 `clustered`；聚类协方差支持单向与双向聚类。`IV2SLS` 的 `cov_type` 支持 `unadjusted`、`robust`、`HC0` 至 `HC3` 与 `cluster`，诊断对象提供第一阶段 F、偏 R² 与 Shea 偏 R²。

### 面板固定效应与双重差分

```python
from tbci.empirical import PanelOLS, twfe_did

entity = np.repeat(np.arange(30), 8)
time = np.tile(np.arange(8), 30)
group = (entity < 15).astype(float)
post = (time >= 4).astype(float)
policy = group * post
y = 0.5 + 1.0 * policy + 0.2 * entity + 0.1 * time + rng.normal(size=entity.size)

panel = PanelOLS(y, np.column_stack([np.ones(entity.size), policy]), entity, time,
                 entity_effects=True, time_effects=True,
                 columns=["const", "policy"]).fit(cov_type="clustered", cluster_entity=True)
did = twfe_did(y, policy, entity, time, cluster_entity=True)
print(panel.params, panel.std_errors)
print(did.att, did.att_se, did.att_conf_int)
```

`PanelOLS` 支持平衡与非平衡面板、`entity_effects`、`time_effects`、`debiased`、`auto_df`、`count_effects`、`group_debias`、稳健方差、单向聚类、双向聚类与显式多列聚类。`twfe_did` 返回 `EmpiricalResult` 并附带 `att`、`att_se`、`att_conf_int`；`event_study` 支持相对时间窗口、端点分箱、基准期省略、预处理虚拟变量与 `pretrend_test` 联合检验。

### 断点回归

```python
from tbci.empirical import rdrobust, rdbwselect

x = rng.uniform(-2.0, 2.0, 500)
y = 2.0 * (x >= 0.0) + 0.6 * x + 0.2 * x ** 2 + rng.normal(scale=0.5, size=500)
res = rdrobust(y, x)
print(res.summary())
print(res.estimate, res.se, res.ci)
bw = rdbwselect(y, x, bwselect="msetwo")
print(bw.h_left, bw.h_right, bw.b_left, bw.b_right)
```

`rdrobust` 默认执行 StatsPAI 同源的 CCT 三步带宽级联、偏差校正与稳健方差，支持三角核、均匀核与 Epanechnikov 核，支持 `mserd`、`msetwo`、`msesum`、`msecomb1`、`msecomb2` 与对应 CER 选择器；支持手动 `h`、`b`、`rho`、协变量、聚类、观测权重、donut、fuzzy 与 `vce` 取值 `nn`、`hc0` 至 `hc3`、`cr1` 至 `cr3`。返回值同时包含 `conventional_estimate`、`conventional_se` 与稳健结果 `estimate`、`se`。

### 倾向得分、匹配与诊断

```python
from tbci.empirical import propensity_score, aipw, nearest_neighbor_match, overlap_diagnostics

treat = (rng.uniform(size=n) < 0.5).astype(float)
covariates = np.column_stack([rng.normal(size=n), rng.uniform(size=n)])
outcome = 1.0 + 2.0 * treat + covariates[:, 0] + rng.normal(size=n)
ps = propensity_score(covariates, treat)
print(ps.propensity[:5])
effect = aipw(outcome, treat, covariates, seed=7)
print(effect.estimand, effect.estimate, effect.se)
match = nearest_neighbor_match(outcome, treat, ps.propensity, k=1, caliper=0.1)
print(match.att, match.n_matched)
overlap = overlap_diagnostics(ps.propensity, treat)
print(overlap.summary())
```

`propensity_score` 返回 `PropensityScoreResult`，`ps_weights` 支持 `ATE`、`ATT`、`ATC`、`ATO`、`ATM` 与稳定化权重；`aipw` 默认执行交叉拟合与影响函数标准误，支持 `trim` 与 `seed`；`nearest_neighbor_match` 支持有放回与无放回、卡尺、精确匹配与多近邻；`standardized_mean_differences` 与 `balance_table` 报告逐协变量平衡性。`overlap_diagnostics` 报告共同支撑范围、越界比例、极端得分比例、直方图重叠系数与预警标记。

### 外部库对接

核心估计器不导入外部库。`tbci.empirical.interop` 提供显式转换：

```python
from tbci.empirical.interop import as_arrays, to_dataframe, to_result_dict, from_statsmodels_result

x_mat, names = as_arrays({"x1": [1.0, 2.0, 3.0], "x2": [4.0, 5.0, 6.0]})
df = to_dataframe(x_mat, names)
summary = to_result_dict(fit)
```

`as_arrays` 接受 NumPy 数组、映射或 DataFrame 形状对象并拒绝非有限值；`to_dataframe` 仅在调用时导入 pandas；`from_statsmodels_result`、`from_linearmodels_result` 与 `from_statspai_result` 使用鸭子类型读取外部拟合结果，不使外部库成为运行期依赖。

### 等价性验证与边界

- OLS、WLS、HC0 至 HC3、单向与双向聚类与 statsmodels、linearmodels 对照。
- IV2SLS、诊断、面板固定效应与 TWFE 双向去均值与 linearmodels 对照；DiD 与直接面板虚拟变量回归及手算 Wald 二次型对齐。
- 断点回归的数值核来自 StatsPAI 1.43.1 的 CCT 带宽、偏差校正与最近邻方差模块，只替换异常类与 SciPy 正态密度、三角求解调用；固定数据下默认带宽、偏差校正估计、稳健标准误与 StatsPAI 对照误差在 1e-10 以内。
- 倾向得分、IPW、AIPW、标准化差异与最近邻匹配与 StatsPAI 对照；默认路径不调用外部库，所有公开接口在 Python 3.8 至 3.12 使用同一算法分支。
- `tbci.empirical` 当前覆盖 P0 与 P1。P2 双重机器学习与元学习器、P3 交错 DiD、合成控制、因果发现与因果森林尚未实现，计划与来源记录见 `EMPIRICAL_PLAN.md`。
- 面板与 DiD 假设无时变混杂并按文档中的固定效应与聚类设定解释；匹配与 IPW 依赖条件可忽略性、重叠性与正确设定倾向得分模型；断点回归需要运行变量在阈值附近无操纵、局部多项式阶数与带宽内支撑点足够，离散运行变量与 mass point 场景仅提供诊断与常规方差，不提供离散运行变量专用诚实区间。

## 可视化

`tbci.viz` 不随 `import tbci` 自动加载，需显式导入：

```python
import tbci
import tbci.viz as viz

docs = [["cat", "dog"], ["star", "moon"], ["cat", "pet"], ["planet", "star"]]
m = tbci.LDA(num_topics=2, seed=13).fit(docs)
frame = viz.topic_health(m).to_frame()
print(frame[["topic", "flag"]])
```

可选依赖未安装时 `tbci.viz` 的数值表接口仍可用，渲染接口会给出安装 extra 的提示。删除的 `SearchK`、`plot_cv`、`CrossValidationPlot` 不属于公开接口。

## 保存格式与兼容

模型和 Corpus 的保存沿用源项目 `TOPICA` 六字节魔数与格式版本 1，兼容源项目的模型状态文件。读取旧文件时按魔数与版本校验，版本不匹配会明确报错，不静默降级。

## 不确定性边界

| 模型或接口 | 可以报告的不确定性 | 不应该声称的不确定性 |
| --- | --- | --- |
| `STM`、`STS`、`CTM` | logistic-normal 主题比例后验抽样与基于方法合成的区间 | 词分布的独立后验区间 |
| `LDA`、`DMR`、`GDMR`、`SAGE`、`KeyATM`、`SupervisedLDA` | Dirichlet 主题比例后验抽样与基于方法合成的区间 | 词分布、kappa、监督系数的全后验区间 |
| `DTM`、`DETM`、`TopicsOverTime`、`Scholar` | 点估计，或用户提供的 `external_draws` 外部 bootstrap | 模型内部不存在的主题比例后验区间 |
| `tbci.viz` 中的效应图 | 有后验时绘制区间，无后验时只画点估计并说明原因 | 对无后验模型绘制合成置信带 |
| `tbci.causal` | 明确的 `posterior`、`external_bootstrap`、`none` 标记与外部抽样校验 | 不存在的因果效应估计或伪造区间 |

## 文档

- `PORTING_NOTES.md`：拆分范围、迁移名、gold 对照与验收记录。
- `parity/run_all.py`：13组 gold 的离线对照单一入口。