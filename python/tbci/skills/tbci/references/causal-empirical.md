# 因果角色与计量估计器参考

## 一、五类因果角色模块 `tbci.causal`

`tbci.causal` 仅整理主题测量结果与设计矩阵，不拟合外部因果估计器。所有函数默认接受 `nsims` 与 `seed`，便于复现抽样。应先调用 `causal.extract` 或任一因果角色函数检查 `measurement.uncertainty`，再确定是否可以报告区间估计。

五类因果角色分别为暴露 exposure、结局 outcome、中介 mediator、混杂 confounder 与机制 mechanism。

### 1. 核心函数

```python
import tbci
from tbci import causal

m = tbci.LDA(num_topics=3, seed=13).fit(docs)
measurement = causal.extract(m, corpus=docs, nsims=25, seed=0)
assert measurement.uncertainty in {"posterior", "external_bootstrap", "none"}
```

| 函数 | 用途 | 关键输入 |
|---|---|---|
| `extract` | 归一化 `doc_topic` 并标记不确定性 | `model, corpus=None, nsims=25, seed=0, external_draws=None` |
| `uncertainty_level` | 返回 `posterior`、`external_bootstrap` 或 `none` | `model` |
| `require_draws` | 无抽样时抛出带提示的 `ValueError` | `measurement, purpose` |
| `topic_outcome` | 将主题作为结局变量，返回流行率表与协变量效应 | `model, X=None, formula=None, data=None, feature_names=None, nsims=25` |
| `topic_mediator` | 将主题作为中介变量候选，返回内容词项与措辞对比 | `model, anchor_words=None, groups=None` |
| `topic_exposure` | 将主题作为暴露变量，返回结局、设计矩阵与设计名 | `model, outcome=None, covariates=None` |
| `blind_topics` | 将主题测量作为处理变量盲态的混杂控制 | `model`，外部模型须设置 `treatment_blind=True` |
| `cross_fit_folds` | 生成交叉拟合折编号 | `n_docs, k=5, seed=0` |
| `adjusted_design` | 构造协变量设计矩阵 | `covariates, formula=None, data=None` |
| `sentiment_profile` | 主题与情感话语剖面 | `model, strata=None` |
| `wording_contrast` | 主题措辞对比 | `model, topic=None, n=10` |
| `stratified_effects` | 分主题或分层效应 | `model, strata, X=None, formula=None` |
| `content_trajectory` | 词项内容随分组变化 | `model, words, groups=None` |
| `content_divergence` | 分组内容散度 | `model, groups=None, measure='hellinger'` |
| `time_trajectory` | 主题时间轨迹 | `model, timestamps, normalize=True` |
| `estimate_effect` | 主题比例对协变量的线性或链接效应 | `doc_topic, X=None, formula=None, topics=None, ci=0.95` |
| `standard_errors` | 基于方法合成或自助抽样的标准误 | `model, corpus=None, of='effect', method='composition'` |

### 2. 不确定性的三类状态

| 状态 | 触发条件 | 允许的报告 |
|---|---|---|
| `posterior` | `model_family` 为 `dirichlet` 或 `logistic_normal` | 主题比例后验抽样、方法合成区间 |
| `external_bootstrap` | 显式传入 `external_draws`，或外部模型带有 `theta_draws` | 外部自助抽样区间，并记录来源 |
| `none` | `DTM`、`DETM`、`TopicsOverTime`、`Scholar` 未提供抽样，或外部模型无抽样 | 点估计；不绘制置信带 |

`external_draws` 的形状必须为 `S × D × K`，全部有限、非负、每行和为 1。形状或数值不合法时抛出 `ValueError`。

### 3. 外部主题模型的转换与纳入

```python
from tbci.causal.adapters import ExternalTopicModel, from_external_topic_model

external = ExternalTopicModel.from_sklearn(
    fitted_model, X, vocabulary=vocab, display_name="external_nmf",
)
m = causal.extract(external, nsims=25, seed=0)
```

| 工厂函数 | 输入 |
|---|---|
| `from_matrices` | `doc_topic`、可选 `topic_word` 与 `vocabulary` |
| `from_sklearn` | 拟合对象、特征矩阵 `X`、词表 |
| `from_gensim` | gensim 风格模型与词表 |
| `from_bertopic` | BERTopic 风格对象与词表 |
| `from_external_topic_model` | 自动识别或指定 `adapter` |

- `doc_topic` 为必填项，并自动按行归一化；`topic_word` 与 `vocabulary` 必须成对提供。
- 传入 `theta_draws` 时标记为 `external_bootstrap`；未传入时标记为 `none`。
- BERTopic 的 `-1` 离群文档默认丢弃，数量记录在 `source["dropped_outliers"]`；`skip_outliers=False` 时遇到 `-1` 抛出 `ValueError`。
- 外部模型作为混杂变量控制时，必须设置 `treatment_blind=True`。
- 可使用 `register_topic_adapter`、`unregister_topic_adapter` 与 `list_topic_adapters` 注册和管理自定义转换器。

## 二、`tbci.empirical` 估计器参考

`tbci.empirical` 不依赖 SciPy、statsmodels、linearmodels、pandas 或 scikit-learn。所有估计器接受 NumPy 数组或可转换为数组的对象，结果以 `EmpiricalResult` 或模型专属结果对象返回。模型能力不支持时返回 `UnsupportedOperation`，不抛出异常。

### 1. 线性模型与工具变量

```python
import numpy as np
from tbci.empirical import OLS, WLS, IV2SLS

fit = OLS(y, X, columns=["const", "x1", "x2"]).fit(cov_type="HC3")
wfit = WLS(y, X, weights=w).fit(cov_type="cluster", groups=g)
iv = IV2SLS(y, exog, endog, instruments, columns=names).fit(cov_type="robust")
print(fit.summary())
print(iv.first_stage_diagnostics())
```

- `OLS` 与 `WLS` 支持 `nonrobust`、`HC0` 至 `HC3`、`cluster` 与 `clustered`；聚类标准误支持单向与双向聚类。
- `IV2SLS` 支持 `unadjusted`、`robust`、`HC0` 至 `HC3` 与 `cluster`；求解支持 `method="pinv"` 与 `method="qr"`。
- `IV2SLS.predict` 按 `[exog, endog]` 顺序接收新数据。
- `cov_type` 取 `kernel`、`driscoll_kraay`、`dk`、`ac` 或 `autocorrelated` 时，IV 返回 `UnsupportedOperation`。

### 2. 面板数据与双重差分

```python
from tbci.empirical import PanelOLS, twfe_did, event_study, pretrend_test

panel = PanelOLS(y, X, entity, time, entity_effects=True, time_effects=True).fit(
    cov_type="clustered", cluster_entity=True,
)
did = twfe_did(y, policy, entity, time, cluster_entity=True)
es = event_study(y, entity, time, event_time, window=(-3, 3))
test = pretrend_test(es)
```

`PanelOLS` 支持平衡与非平衡面板、实体与时间固定效应、稳健方差、单向与双向聚类、Driscoll-Kraay 与实体自相关协方差。`twfe_did` 的 `cov_type`、`clusters`、`cluster_entity`、`cluster_time`、`group_debias` 与 `debiased` 控制方差计算方式。

### 3. 断点回归

```python
from tbci.empirical import rdrobust, rdbwselect

res = rdrobust(y, x, cutoff=0.0, kernel="triangular", bwselect="mserd")
bw = rdbwselect(y, x, bwselect="msetwo")
print(res.estimate, res.se, res.ci)
```

支持 `mserd`、`msetwo`、`msesum`、`msecomb1`、`msecomb2` 及其 CER 对应选择器；支持三角核、均匀核与 Epanechnikov 核，以及协变量、聚类、权重、donut、fuzzy 与 `vce` 取值 `nn`、`hc0` 至 `hc3`、`cr1` 至 `cr3`。返回对象同时给出常规估计与偏差校正后的稳健估计、标准误与区间。

### 4. 倾向得分、匹配与诊断

```python
from tbci.empirical import propensity_score, aipw, nearest_neighbor_match, overlap_diagnostics

ps = propensity_score(X, treat)
effect = aipw(y, treat, X, estimand="ATE", cross_fit=True, seed=7)
match = nearest_neighbor_match(y, treat, ps.propensity, k=1, caliper=0.1)
overlap = overlap_diagnostics(ps.propensity, treat)
```

- `propensity_score` 返回 `PropensityScoreResult`；`ps_weights` 支持 `ATE`、`ATT`、`ATC`、`ATO`、`ATM` 与稳定化权重。
- `aipw` 默认执行交叉拟合与影响函数标准误；`outcome_model` 可选 `linear`、`logit`、`probit`、`poisson`，`ps_model` 可选 `logit`、`probit`。
- `nearest_neighbor_match` 支持有放回、无放回、卡尺、精确匹配与多近邻匹配。
- `overlap_diagnostics` 报告共同支撑、越界比例、极端得分比例、直方图重叠系数与预警标记；`balance_table` 与 `standardized_mean_differences` 报告平衡性。

### 5. 双重机器学习与元学习器

```python
from tbci.empirical import DoubleMLPLR, DoubleMLIRM, TLearner, DRLearner

plr = DoubleMLPLR(y, d, X, n_folds=5, random_state=7).fit()
irm = DoubleMLIRM(y, binary_d, X, n_folds=5, random_state=7).fit()
t_model = TLearner().fit(y, binary_t, X)
dr_model = DRLearner(n_folds=3, random_state=7).fit(y, binary_t, X)
```

- `DoubleMLPLR` 支持 `partialling out` 与 `IV-type`；`DoubleMLIRM` 支持 `ATE` 与 `ATTE`、`normalize_ipw`、数组或字典权重；`DoubleMLPLIV` 支持 `partial_x`、`partial_z`、`partial_xz` 与单工具变量或多工具变量；`DoubleMLIIVM` 估计 LATE。
- 四个 DML 模型均支持 `dml_procedure` 取 `dml1` 或 `dml2`、`n_folds`、`n_rep`、显式 `smpls` 与 `random_state`。
- 默认学习器为纯 NumPy 实现，包括 `linear`、`ridge`、`logistic` 或 `LinearRegression()`、`Ridge()`、`LogisticRegression()`，也可传入符合 scikit-learn 协议的估计器。
- 元学习器 `TLearner`、`SLearner`、`XLearner` 与 `DRLearner` 支持 `effect(X)`、`predict(X)`、`ate(X)` 与 `score(Y, T, X)`；二值处理标签按升序编码，不要求为 0 和 1。
- 多类别处理、连续处理元学习器与多维结局返回 `UnsupportedOperation`。

### 6. 交错双重差分、合成控制、因果发现与因果森林

```python
from tbci.empirical import callaway_santanna, synthetic_control, pc_algorithm, CausalForest

cs = callaway_santanna(y, entity, time, cohort, control_group="nevertreated")
sc = synthetic_control(y_panel, units, times, treated_unit=0, treatment_time=12.0)
pc = pc_algorithm(data, alpha=0.05)
forest = CausalForest(n_estimators=50, min_samples_leaf=10, random_state=7).fit(y, binary_t, X)
cate = forest.effect(X_new)
```

- `callaway_santanna`、`sun_abraham` 与 `goodman_bacon` 分别提供组别-时期 ATT、事件研究与 TWFE 分解诊断；协变量、抽样权重、重复截面与不平衡面板等不支持情形返回 `UnsupportedOperation`。
- `synthetic_control` 支持 `equal`、`regression`、`nested` 与 `auto` 的 V 选择，默认开启安慰剂或留一推断；有效供体少于 2 个时返回 `UnsupportedOperation`。
- `pc_algorithm` 实现 PC-stable 骨架、Fisher-z 条件独立检验与 Meek 定向规则；`backend` 取 `auto`、`rust` 或 `python`，Rust 扩展提供 `pc_skeleton` 与 `fisher_z_batch`；`fisher_z_pvalues(corr, n, queries, backend="auto")` 批量计算条件独立检验 p 值。非 Fisher-z 检验、奇异相关矩阵、重复列与非数值输入返回 `UnsupportedOperation`。
- `CausalForest` 与 `LinearMomentForest` 采用 honest 森林、矩损失分裂与交叉拟合局部中心化；当前叶子方差为稳健三明治方差加树间方差，未声明与 EconML GRF 逐值等价。

### 7. 外部库结果转换与不支持操作处理

```python
from tbci.empirical import is_unsupported
from tbci.empirical.interop import as_arrays, to_dataframe, to_result_dict
from tbci.empirical.adapters import register_causal_estimator, fit_causal_estimator
from tbci.empirical.capabilities import list_capabilities, capability_matrix

result = fit_causal_estimator("my_estimator", y, d)
if is_unsupported(result):
    print(result.summary())
```

- `as_arrays` 接受数组、映射或 DataFrame 形状对象并拒绝非有限值；`to_dataframe` 仅在调用时导入 pandas。
- `from_statsmodels_result`、`from_linearmodels_result` 与 `from_statspai_result` 使用鸭子类型读取外部结果，不使外部库成为运行时依赖。
- `register_causal_estimator` 支持装饰器、`overwrite`、`result_adapter` 与 `metadata`；`fit_causal_estimator` 调用已注册的估计器。
- `list_capabilities`、`get_capability` 与 `capability_matrix` 集中列出功能、函数、支持选项与拒绝条件。

### 8. 敏感性分析

`tbci.empirical.sensitivity` 提供两类敏感性分析。第一类为 Cinelli-Hazlett 遗漏变量偏误分析，`sensitivity_stats(estimate, se, dof)` 返回 `r2yd_x`、`rv_q`、`rv_qa`、`f2yd_x`，`sensitivity_analysis(ols_result, treatment, benchmark_covariates=None, kd=1.0)` 对经典同方差 OLS 结果计算基准协变量边界与调整后估计，`ovb_contour_grid` 返回部分 R² 网格与临界曲线数据。第二类为 DML 敏感性分析，`dml_sensitivity(dml_result, cf_y=0.03, cf_d=0.03, rho=1.0)` 支持 `DoubleMLPLR` 与 `DoubleMLIRM`，返回 `theta_lower`、`theta_upper`、`se_lower`、`se_upper`、`ci_lower`、`ci_upper`、`rv` 与 `rva`；多重复抽样按中位数聚合。

- `sensitivity_analysis` 仅接受 `method="ols"` 且 `cov_type="nonrobust"` 的结果；稳健或聚类协方差、WLS 与 `IVResult` 返回 `UnsupportedOperation`。2SLS 的排除限制敏感性不属于遗漏变量偏误公式，应改用后续的 `iv_sensitivity`。
- `dml_sensitivity` 对 PLIV 与 IIVM 返回 `UnsupportedOperation`，不输出可能误导的数值区间。
- 引用格式：`sensitivity_stats` 与 `ovb_bounds` 的数值定义遵循 Cinelli 与 Hazlett 的偏误公式；DML 敏感性定义遵循 DoubleML 的 `cf_y`、`cf_d` 与 `rho` 参数化。运行期仅依赖标准库与 NumPy。

### 9. 异质性分析

`tbci.empirical.heterogeneity` 提供交互检验、分组处理效应、CATE 分布汇总、GATES 与 BLP。`interaction_test(y, treat, moderators, covariates=None, cov_type="HC1", use_t=True)` 返回联合 Wald 检验 `joint`、各调节变量对应的交互项斜率 `terms` 与完整模型 `model`。`subgroup_effects(y, treat, groups, covariates=None, cov_type="HC1", use_t=True)` 要求二值处理在每个分组内同时存在处理组与控制组，返回 `rows` 与跨组同质性检验 `homogeneity`。`cate_summary(effects, groups=None)` 返回总体与分组 CATE 汇总统计。`gates(y, treat, effects, covariates=None, scores=None, n_groups=4, ...)` 按 CATE 预测排序分组并以 AIPW 伪结局估计组平均处理效应，返回 `rows`、总体 ATE 与方差分析同质性检验。`blp(y, treat, effects, covariates=None, scores=None, ...)` 返回校准斜率、截距、标准误、置信区间、斜率零检验与斜率一检验。

- 上述协方差仅支持 `nonrobust` 与 `HC0` 至 `HC3`；聚类协方差抛出 `ValueError`。
- `gates` 与 `blp` 可以显式传入 `scores`，此时 `y` 与 `treat` 可为 `None`；未提供 `scores` 时通过 `aipw` 以交叉拟合生成伪结局，不支持的模型返回 `UnsupportedOperation`。
- 若 `effects` 在当前样本内拟合，应使用交叉拟合或留出预测，避免过拟合影响 GATES 与 BLP 的推断。
- 异质性分析不构成新的识别策略；其因果解释依赖处理分配条件可忽略与重叠性假设。

### 10. 安慰剂检验与随机化推断

`tbci.empirical.placebo` 提供 `placebo_test`、`negative_control_test` 与 `permutation_pvalue`。`placebo_test(y, treat, estimator=None, covariates=None, clusters=None, entity=None, time=None, scheme="permutation", n_rep=999, seed=42, alternative="two-sided", exact=False, max_exact=5000)` 默认以含截距回归中处理变量系数作为统计量，支持个体置换、整群置换、实体内伪时间轮换与平衡面板伪单位重分配。结果包含观测统计量、置换分布、双侧与单侧 p 值、成功与失败次数、失败原因、随机种子与是否精确枚举。`negative_control_test` 在负对照结局上以 HC1 协方差检验处理系数；`permutation_pvalue` 用 `(1 + 极值数) / (B + 1)` 计算置换 p 值，对浮点并列统计量使用相对容差 1e-12。

- 整群置换要求处理变量在群内恒定；伪时间要求每个实体至少两个时期；伪单位要求各实体等长。
- 精确枚举仅支持二元处理与个体置换，组合数超过 `max_exact` 时抛出 `ValueError`。
- 安慰剂检验是诊断，不替代识别策略；外部对照包括 R `combn` 精确置换与 `lm`、`sandwich`、`lmtest`。

### 11. 工具变量与 DML-IV 诊断

`tbci.empirical.iv_diagnostics` 提供 `first_stage_f`、`effective_f_test`、`ar_test`、`ar_confidence_set`、`sargan_test`、`direct_effect_sensitivity`、`iv_diagnostics`、`dml_iv_diagnostics` 与 `dml_iv_sensitivity`。经典第一阶段 F 与 HC0/HC1 Wald F 均以控制协变量后的偏回归为基础；有效 F 采用 Olea-Pflueger 公式 `pi' (Z_t' Z_t) pi / tr(Omega (Z_t' Z_t)^-1)`，HC1 路径缩放 `n / df_resid`。经典 Anderson-Rubin 检验与解析置信集对应 R `ivmodel::AR.test` 的二次不等式，HC1 路径使用 Wald 卡方并在网格上反演。Sargan 检验在恰好识别时返回 `UnsupportedOperation`，直接效应敏感性只接受单工具变量。

- `dml_iv_diagnostics` 适用于 `DoubleMLPLIV` 与 `DoubleMLIIVM`，从结果对象读取重复级得分与折编号，报告各折估计、留一折估计与干扰函数 R 方；传入原始数据时附加数据侧工具变量诊断。
- `dml_iv_sensitivity` 比较学习器与折数配置，记录失败原因，不更改原始估计结果。
- 诊断与弱工具稳健置信集是推断工具，不是新的识别策略；外部对照包括 R `ivmodel`、`ivreg` 与 StatsPAI。

### 12. 设计诊断与 PSM 衔接

`tbci.empirical.design_diagnostics` 提供 DiD 预趋势与伪时点/伪单位检验、RD 密度与协变量平衡和敏感性诊断，以及匹配样本到外部路径分析工具的导出接口。

- `did_pretrend_sensitivity` 报告联合预趋势检验、参考期锚定的线性预趋势斜率、处理后相对期的线性外推调整均值与偏差调整量，并逐一删除处理前相对期后重新估计；端点归并开启时删除端点期会同时移除归并到该端点的观测。外推调整用于敏感性展示，不是正式的部分识别边界。
- `did_placebo_time` 与 `did_placebo_unit` 以 `twfe_did` 作为单次估计器，分别按实体内伪时间轮换和平衡面板伪单位重分配调用 `placebo_test`。
- `rd_density_test` 在截断点两侧对称窗口内统计左右样本数并给出精确双侧二项检验，采用与 R `binom.test` 一致的包含容差；该检验是局部对称诊断，不等同于完整 Cattaneo-Jansson-Ma 操纵检验。
- `rd_balance_test`、`rd_placebo_test`、`rd_sensitivity` 复用 `rdrobust`，分别报告协变量断点跳跃、伪断点跳跃与带宽乘数及 donut 网格上的敏感性结果。
- `matched_sample_data` 导出匹配样本唯一行与 ATT 权重；`to_semopy_data` 在 pandas 可用时返回 DataFrame；`to_lavaan_csv` 以标准库写出 CSV 供 R `lavaan` 等工具读取。`MatchResult.weights` 为处理组与对照组各总和为 1 的归一化 ATT 权重，`match_weights` 保留控制槽位 `1/k` 的旧口径。
- 外部对照包括 R `lm`、`binom.test`、`rdrobust` 与读取导出 CSV 的加权统计，复现脚本为 `parity/run_empirical.py --group design_diagnostics`。

### 13. 实验随机化设计、平衡诊断与随机化推断

`tbci.empirical.experiment` 提供简单随机化、完全随机化、分层随机化、区组随机化、整群与分层整群随机化、协变量平衡诊断、随机化推断与均值差效应估计。

- `simple_randomization(n, n_arms=2, prob=None, seed=None)` 独立抽取臂标签；`complete_randomization(n, n_treated=None, n_arms=2, prob=None, seed=None)` 固定总体各臂计数；`stratified_randomization(strata, n_treated=None, n_arms=2, prob=None, seed=None)` 在每个分层内固定分配；`block_randomization(blocks, n_treated=None, n_arms=2, prob=None, seed=None)` 在每个区组内固定分配。二分类设计可用 `n_treated` 指定每个分层或区组的处理数，多臂设计用 `prob` 指定各臂概率。
- `cluster_randomization(cluster_ids, n_clusters_treated=None, n_arms=2, prob=None, strata=None, seed=None)` 对整簇分配并扩展到单位；提供 `strata` 时要求每个簇只属于一个分层并在分层内分配簇。结果保存单位级分配、簇级分配、簇大小、各臂计数、种子与分层或区组标签。
- `randomization_balance(treat, covariates, columns=None, equal_var=False)` 返回各协变量的组均值、均值差、Imbens-Rubin归一化差异、Welch或等方差t检验以及omnibus F检验；协变量共线时 omnibus F 按设计矩阵秩确定分子自由度。
- `randomization_test(y, treat, strata=None, clusters=None, n_rep=999, seed=42, alternative="two-sided", exact=False, max_exact=5000, statistic=None)` 在完全、分层、整群或分层整群设计下做置换检验，默认统计量为均值差；完全随机化支持精确枚举；p值复用 `permutation_pvalue` 的 `(1 + 极值数) / (B + 1)` 规则。
- `experiment_effect(y, treat, alpha=0.05)` 返回均值差、Welch标准误、Welch自由度、t统计量、p值与置信区间；整群设计应按簇级分析另行处理。
- 随机化设计是识别策略，效应估计与置换检验是设计下的推断工具；外部对照包括 StatsPAI 1.43.1 的六类随机化分配与平衡诊断、R `t.test` 与R `combn` 精确置换，复现脚本为 `parity/run_empirical.py --group experiment`。

### 14. 现代双重差分估计量

`tbci.empirical.did_modern` 提供交错处理与异质效应下的现代 DID 估计量，全部返回 `ModernDIDResult`，包含 `att`、`se`、`ci_lower`、`ci_upper`、`event_study`、`nobs`、`n_units`、`metadata` 与 `to_dict()`。这些估计量修正 TWFE 在异质处理效应下的负权重问题，不改变平行趋势或条件平行趋势等识别前提。

- `did_imputation(y, entity, time, cohort, covariates=None, covariate_names=None, cluster=None, alpha=0.05, horizon=None, autosample=False)` 实现 Borusyak-Jaravel-Spiess 插补估计量；未处理观测拟合实体与时间固定效应，处理观测的反事实由该投影预测，支持事件时间 `horizon` 与协变量。
- `wooldridge_did(y, entity, time, cohort, covariates=None, covariate_names=None, cluster=None, alpha=0.05)` 拟合 cohort 与 period 饱和 TWFE，按队列处理观测数聚合 ATT，并按队列规模加权总体 ATT。
- `did_m(y, treatment, entity, time, cluster=None, n_boot=100, seed=None, alpha=0.05)` 实现 de Chaisemartin-D'Haultfoeuille 相邻期配对估计量，按基期处理值分组并计算 ATT 与 bootstrap 标准误；`did_multiplegt` 为兼容别名。
- `stacked_did(y, entity, time, cohort, window=(-5, 5), covariates=None, covariate_names=None, cluster=None, never_treated_only=True, spec="event_study", aggregation="event_time", alpha=0.05)` 按队列构造子实验堆叠，支持 `spec="event_study"` 或 `"pooled"` 与 `aggregation="event_time"` 或 `"treated_obs"`。
- `drdid(y, treat, time, entity=None, covariates=None, covariate_names=None, method="imp", alpha=0.05, weights=None, cluster=None, pscore_trim=0.995)` 实现 Sant'Anna-Zhao 面板双重稳健 2×2 估计量；`method="imp"` 为改进型 IPT，`method="trad"` 为传统估计量。重复截面 `entity=None` 返回 `UnsupportedOperation`。

外部对照包括 StatsPAI 1.43.1 的 BJS、Wooldridge 与 Stacked 估计，以及 R `DRDID::drdid_panel` 与 `DRDID::drdid_imp_panel` 的点估计和标准误；参考值保存在 `parity/modern_did_reference.json`，复现校验脚本为 `parity/verify_modern_did_sem.py`，测试为 `tests/test_empirical_did_modern.py`。

### 15. 结构方程模型

`tbci.empirical.sem` 提供 CB-SEM 与 PLS-SEM，使用 lavaan 风格语法。CB-SEM 支持 `=~`、`~`、`~~`、`~ 1`、固定参数、标签等值约束、`NA`、`std_lv`、`auto_cov_y`、均值结构、标准化解、定义效应 `:=`、拟合指标、因子得分与 R²；`se="standard"` 与 `se="robust"` 分别对应正态理论标准误与 Huber-White 三明治标准误，`se="bootstrap"` 抛出 `ValueError`。多组、分类指标与 FIML 缺失不在当前范围内；缺失行按整行删除并记录 `n_dropped`。PLS-SEM 支持反射块 `=~` 与形成块 `<~`、`scheme="path"|"centroid"|"factorial"`、权重与载荷、AVE、复合信度 DG.rho、Cronbach α、HTMT、Fornell-Larcker、交叉载荷、VIF、f²、冗余度、GoF 与 `n_boot` bootstrap 区间；PLS 中 `:=` 显式抛出 `ValueError`。数值对照为 R `lavaan` 与 R `plspm`，参考文件为 `parity/sem_reference.json`，生成脚本为 `parity/sem_reference.R`，测试为 `tests/test_empirical_sem.py`。SEM 路径系数不构成因果识别，因果解释依赖理论方向、无遗漏混杂与外生性假设。

### 16. 文本测量误差与验证集纠偏

`tbci.empirical.measurement_error` 处理主题比例、embedding 投影与大语言模型打分作为回归变量时的测量误差。模块只依赖标准库与 NumPy，不提供因果识别策略；所有校正结果均在测量误差假设成立时解释。

| 接口 | 关键输入 | 返回对象与关键字段 |
|---|---|---|
| `reliability_ratio(measures, method="anova")` | 形状为 `n_units × n_replicates` 的重复测量矩阵，或两个一维数组组成的 tuple | `ReliabilityResult`：`reliability_single`、`reliability_average`、组间与组内方差 |
| `attenuation_correct(estimate, reliability, se=None, reliability_se=None, term=None, alpha=0.05)` | `EmpiricalResult` 或点估计数组；信度取值在 `(0, 1]` | `MeasurementErrorResult`，参数除以信度并按 delta 法传播协方差 |
| `regression_calibration(y, proxy, covariates=None, true_exposure=None, validation_mask=None, validation_proxy=None, validation_true=None, validation_covariates=None, exposure_name="x", cov_type="delta", n_boot=0, random_state=None, alpha=0.05)` | 主样本代理与结局；内部验证用 `true_exposure` 的有限值或 `validation_mask`，外部验证用 `validation_*` 数组 | `MeasurementErrorResult`：校准系数、校正后参数与协方差；`cov_type="bootstrap"` 做配对重抽样 |
| `measurement_error_iv(y, proxy, instrument, covariates=None, cov_type="robust", clusters=None, exposure_name="x", names=None, alpha=0.05)` | 第一次带噪打分作为暴露，第二次独立打分作为工具变量 | 继承 `IVResult`，增加 `naive_ols`、`implied_attenuation` 与 `diagnostics["measurement_error"]`；参数顺序为常数、协变量、暴露 |
| `pool_rubin(estimates, std_errors=None, variances=None, complete_df=None, names=None, alpha=0.05, nobs=None)` | 形状为 `m × k` 的重复估计与标准误或方差 | `RubinResult`：`params`、`std_errors`、逐参数 `df`、`pvalues`、`conf_int`、`within_var`、`between_var`、`total_var`、`relative_increase`、`fraction_missing` |
| `multiple_imputation(y, proxy, true_exposure=None, validation_mask=None, validation_proxy=None, validation_true=None, covariates=None, validation_covariates=None, exposure_name="x", names=None, m=20, random_state=None, alpha=0.05)` | 验证样本与主样本；内部或外部验证方式同回归校准 | `RubinResult`：按验证样本后验抽取校准系数并插补潜在暴露的条件均值，逐次拟合结局模型后合并；不添加独立残差噪声 |
| `validation_debias_mean(y, yhat, yhat_unlabeled, tune=True, alpha=0.05)` | 人工验证集结局、验证集模型打分与未标注样本模型打分 | `EmpiricalResult`：PPI 或 PPI++ 均值纠偏，`tune=True` 时逐参数计算截断在 `[0, 1]` 的权重 |
| `validation_debias_ols(X, y, yhat, X_unlabeled, yhat_unlabeled, tune=True, add_intercept=True, target=None, alpha=0.05, names=None)` | 验证集协变量、结局、打分与未标注样本协变量、打分 | `EmpiricalResult`：PPI 或 PPI++ 回归系数与标准误，`.detail` 保存调优权重与辅助量 |
| `measurement_error_sensitivity(estimate, reliability_bounds=(0.5, 1.0), se=None, term=None, n_grid=11, alpha=0.05)` | `EmpiricalResult` 与项名，或点估计与标准误 | `MeasurementErrorSensitivityResult`：候选信度网格上的校正系数、标准误与置信区间 |

- 经典衰减校正假设测量误差与真实指标及回归误差独立；信度未知时不得给出单一校正结果，应使用 `measurement_error_sensitivity` 报告区间。
- 回归校准要求校准模型正确并可迁移到主样本；`cov_type="delta"` 与 R `mecor` 的默认标准误口径一致，将校准拟合与结局拟合视作独立估计；内部验证的 `cov_type="bootstrap"` 以配对重抽样传播两步估计的不确定性。
- `measurement_error_iv` 要求两次打分的误差相互独立且第二次打分仅通过真实指标影响结局；若第二次打分直接影响结局，排除限制失败。
- `multiple_imputation` 只插补条件均值，不加入独立残差扰动；加入独立残差会把衰减偏误重新带入模拟结果。该实现针对参数化验证样本插补，不是通用 MICE。
- `validation_debias_mean` 与 `validation_debias_ols` 要求人工验证样本与未标注样本可交换，通常由随机抽取的审核子样本满足；预测打分可以有偏，纠偏不依赖无偏预测。
- 与 `sensitivity.py` 的分工：前者处理测量误差导致的衰减偏误，`sensitivity.py` 处理遗漏变量混杂敏感性。

文本打分与 embedding 的接入规则：

- 大语言模型打分、情感分数或主题比例作为连续变量直接传入 `OLS`、`IV2SLS`、`aipw`、`DoubleMLPLR`、`subgroup_effects` 等估计器；有重复打分时先做信度估计，有人工验证样本时做回归校准、多重插补或 PPI 纠偏。
- embedding 矩阵按文档行对齐后直接作为协变量矩阵进入估计器；若通过聚类或降维得到非负且行归一化的文档-主题矩阵，可传入 `ExternalTopicModel.from_matrices` 后进入 `tbci.causal`。
- 外部打分与 embedding 的行顺序必须与语料、主题比例和结局变量一致；语料过滤后按 `corpus.kept_indices` 取对应行。由结局监督训练出的打分器必须在评估样本之外生成预测，或将其作为 `DoubleMLPLR` 的交叉拟合学习器步骤。
- 数值对照覆盖 R `mecor`、R `ivreg` 与 `sandwich`、R `psych`、R `mice` 与 StatsPAI 1.43.1；参考文件为 `parity/measurement_error_reference.json`、`parity/measurement_error_statspai_reference.json` 与 `parity/measurement_error_report.json`，复现脚本为 `parity/verify_measurement_error.py`，测试为 `tests/test_empirical_measurement_error.py`。

`tbci.empirical` 独立导入，仅依赖标准库与 NumPy，不调用 SciPy、statsmodels、linearmodels、pandas 或 scikit-learn。四类 DoubleML 估计器接收 `progress` 参数，默认显示逐阶段进度；安慰剂检验、随机化检验、精确枚举、合成控制与设计诊断同样支持 `progress`，回调签名为 `callable(done, total, info=None)`，传入 `False` 关闭。外层传入 `progress=False` 时内层不重复输出。

## 三、`tbci.causallearn` 因果发现

`tbci.causallearn` 完整适配 causal-learn 与 LiNGAM 的约束基、评分基、置换基、函数因果模型与隐变量因果发现方法，内部命名空间已改写为 `tbci.causallearn`，并随包分发上游 MIT 许可证。核心包导入保持轻量，运行算法前安装 `pytbci[discovery]`，涉及 CALM、PNL 与 CAMUV 时安装 `pytbci[discovery-torch]`。

```python
from tbci.causallearn import pc, ges, boss, DirectLiNGAM, CIT, GeneralGraph, dag2cpdag

cg = pc(data, alpha=0.05, progress=True)
record = ges(data, score_func="local_score_BIC_from_cov", progress=True)
graph = boss(data, verbose=False, progress=True)
order = DirectLiNGAM(random_state=0).fit(data, progress=True).causal_order
test = CIT(data, method="fisherz")
cpdag = dag2cpdag(general_graph)
```

`tbci.causallearn.__all__`列出全部228项快捷导出，覆盖算法函数、图类、条件独立检验、评分函数与数据加载工具，子模块可用 `from tbci.causallearn import lingam, CAMUV` 直接访问。

所有主入口支持 `progress=True`、`progress=False` 或 `callable(done, total, info=None)`。因果发现结果刻画条件独立结构与函数因果方向，不等同于潜在结果框架下的处理效应估计；需要估计政策或处理效应时继续使用 `tbci.empirical` 的识别策略与估计器，并将因果发现图作为结构假设或混杂诊断的证据。

## 四、解释顺序

1. 先确认测量不确定性：`causal.extract` 的 `uncertainty` 决定后续是否可以报告区间估计。
2. 再确认估计目标与识别假设：OLS 系数、ATE、ATT、CATE、LATE、RD 跳跃与 SCM ATT 不能相互替代。
3. 检查诊断结果：第一阶段 F 统计量、预趋势检验、重叠性、平衡性、VIF、条件数与 DML 交叉拟合折。
4. 检查拒绝对象：出现 `UnsupportedOperation` 时不应读取数值字段，应改为读取 `supported_options` 与 `alternatives`。
5. 最后报告效应与不确定性，并说明模型、协变量设定、聚类层级、随机种子与识别条件。