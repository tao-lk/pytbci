# pytbci

`pytbci` 是面向文本因果推断的主题测量包，发行名为 `pytbci`，导入名为 `tbci`，版本 `0.0.1`。核心数值计算由 `tbci-core` 提供，Python 绑定通过单个 `cp38-abi3` wheel 覆盖 CPython 3.8 至 3.12。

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