# 已知坑与排错速查

## 导入与安装

| 现象 | 原因 | 处理 |
|---|---|---|
| `AttributeError: module 'tbci' has no attribute 'viz'` | `tbci.viz` 是惰性导入 | 写 `import tbci.viz as viz` |
| `ModuleNotFoundError: tbci` | 源码树运行未设置 `PYTHONPATH` | 在仓库根目录把 `python` 加入 `PYTHONPATH`，不要把 `python/tbci` 加入 |
| `tbci.__version__` 与预期不符 | 命中了旧源码树或旧 `.pyd` | 打印 `tbci.__file__` 与 `sys.executable`，清理旧构建后重装 |
| 导入后多了 pandas、matplotlib | 安装或导入路径错误 | `import tbci` 只应加载标准库与 NumPy；可选依赖应显式导入对应模块 |
| skill 没有更新 | 包版本未变，同步按版本跳过 | 执行 `tbci._skill_install.install(tbci.__version__, force=True)`，或升版本后重新安装 |
| 不想写入 `~/.agents/skills` | 自动同步默认开启 | 设置环境变量 `TBCI_NO_SKILL=1` |

## 主题模型

| 现象 | 原因 | 处理 |
|---|---|---|
| 拟合后区间为空或图表没有置信带 | 模型无主题比例后验 | 查看 `model.model_family` 或 `causal.extract(...).uncertainty`；需要区间时传 `external_draws` |
| `DTM`、`DETM`、`TopicsOverTime`、`Scholar` 无法做后验区间 | 这四类模型只给点估计 | 使用外部 bootstrap，形状 `S × D × K`，每行和为 1 |
| `topic_word` 无法直接取矩阵 | 嵌套主题模型按时间返回 | 先看模型专属时间属性，或使用 `tbci.export.export_topic_word` 取时间平均 |
| 主题完全重复或几乎为空 | 主题数过多或预处理噪声 | 先用 `viz.topic_health` 与 `viz.topic_similarity` 检查，再调整 `K` 或词表 |
| STM 协变量没有进入模型 | `prevalence` 缺失或列名未对齐 | 传入 `prevalence` 与 `prevalence_names`，可用 `one_hot`、`spline`、`interaction` 构造 |
| KeyATM 静态拟合读取时间属性报错 | 没有传入 `times` 或 `timestamps` | 不读取未拟合的时间输出，导出时会跳过对应表 |
| 文本全被切碎或领域词消失 | 分词器不认识领域词 | `domain_dict` 保护领域词，`keep_words` 优先于停用词 |
| 中文分词没有生效 | 未安装 jieba 或 `backend` 为 `regex` | 安装 jieba 并用 `backend="jieba"` 或 `auto`，或检查分词结果 |

## 因果适配层

| 现象 | 原因 | 处理 |
|---|---|---|
| `causal.blind_topics` 拒绝外置模型 | 外置模型未声明处理盲 | 在 `ExternalTopicModel` 或 `from_*` 中设置 `treatment_blind=True` |
| `require_draws` 抛 `ValueError` | `theta_draws is None` | 传 `external_draws`，或改用点估计并明确不报告区间 |
| `external_draws` 形状错误 | 必须为 `S × D × K` | 检查文档数、主题数、抽样数，确认非负且行和为 1 |
| BERTopic 接入后行数变少 | `-1` 离群文档被丢弃 | 读取 `source["dropped_outliers"]`；`skip_outliers=False` 可改为直接拒绝 |
| `topic_outcome` 表没有 `ci_low`、`ci_high` | `uncertainty == "none"` | 这是预期行为，不伪造区间 |

## 计量与因果估计

| 现象 | 原因 | 处理 |
|---|---|---|
| 返回 `UnsupportedOperation` | 请求在形式上合法但当前不支持 | `is_unsupported(result)` 判断，读 `summary()`、`supported_options`、`alternatives` |
| `UnsupportedOperation` 被当异常捕获不到 | 它是结果对象，不是异常 | 不要用 `try/except` 代替能力检查 |
| 拟合报 `ValueError` | 输入维度、缺失值、非有限值或处理变量编码不符合要求 | 检查形状、缺失值、二值列是否为两个水平；这类输入错误本来就会抛异常 |
| DML 系数无意义或交叉拟合报错 | 学习器、折叠或样本切分设置不当 | 先用纯 NumPy 默认学习器验证，再替换外部学习器；固定 `random_state` |
| IV 的某些 `cov_type` 返回拒绝对象 | 当前只支持 `unadjusted`、`robust`、`HC0` 至 `HC3`、`cluster` | 换支持的协方差类型，或使用外部库并显式转换 |
| 面板或 DiD 标准误与预期不一致 | `cluster_entity`、`cluster_time`、`group_debias`、`debiased` 口径不同 | 显式记录并固定这些参数，不要混用默认值与外部库默认值 |
| RD 带宽或结果缺失 | 输入在阈值附近支撑不足、核或 `bwselect` 不支持 | 查看返回对象字段与选项，先算 `rdbwselect`，再检查样本密度 |
| 匹配失败或 ATT 为空 | 卡尺下没有可用匹配 | 放宽 `caliper`、修改 `k` 或检查重叠性诊断 |
| 合成控制返回拒绝对象 | 有效供体不足或预处理期协变量缺失 | 检查供体池、处理单元编号和时间列 |

## 导出与可视化

| 现象 | 原因 | 处理 |
|---|---|---|
| `import tbci.viz` 报缺依赖 | 未安装 `viz` extra | `pip install "pytbci[viz]"`，或只用 `to_frame` 获取数值表 |
| 中文显示方框或乱码 | 字体不支持中文 | 给面板传 `font="Microsoft YaHei"` 或本机可用中文字体，不改全局 `rcParams` |
| 图中语言混排 | 运行期切换了语言后未重渲染 | 一次运行只设一种 `set_language`，重新创建或渲染面板 |
| 标题或图注位置仍有空白 | 只隐藏了副标题或图注 | `title=None` 同时隐藏标题、默认副标题与默认图注；清理单个元素用对应参数传 `None` |
| 文档主题概率热力图看不清 | 高维矩阵信息密度低 | 改导出 `doc_topic.csv`，展示用主题文档数量直方图与气泡图 |
| 交互图导出缺数据 | 某种面板没有 `to_frame` 或无可视化依赖 | 先调 `to_frame` 验证数值，再渲染；Dashboard 缺失面板会在文末列出原因 |
| 导出 CSV 中文乱码 | 用 Excel 直接打开 UTF-8 文件 | 导出文件使用 `utf-8-sig`，可直接用 Excel 打开；程序读取时保留编码声明 |

## 路径与复现

- 所有脚本示例使用相对路径，例如 `examples/data/zh_template.csv`、`examples/output/figures`、`output/lda`。
- 自定义输出目录时使用相对路径或环境变量，不在代码与文档中写死盘符与用户目录。
- 固定 `seed`、记录输入数据路径与模型超参数，结果才可复现。
- 跨版本问题先确认 Python 版本与 `tbci.__file__`，再在同一进程中重新导入；修改包后必须开新进程复验。