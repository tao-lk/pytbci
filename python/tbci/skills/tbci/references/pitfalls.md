# 常见问题与诊断顺序

## 导入与安装

| 现象 | 原因 | 处理 |
|---|---|---|
| `AttributeError: module 'tbci' has no attribute 'viz'` | `tbci.viz` 采用惰性导入 | 使用 `import tbci.viz as viz` |
| `ModuleNotFoundError: tbci` | 从源码目录运行时未设置 `PYTHONPATH` | 在仓库根目录将 `python` 加入 `PYTHONPATH`，不要将 `python/tbci` 加入 |
| `tbci.__version__` 与预期不一致 | 命中了旧源码目录或旧 `.pyd` 文件 | 输出 `tbci.__file__` 与 `sys.executable`，清理旧构建后重新安装 |
| 导入后额外加载 pandas 或 matplotlib | 安装或导入路径错误 | `import tbci` 仅应加载标准库与 NumPy；可选依赖应在对应模块中显式导入 |
| skill 未更新 | 包版本未变化，同步逻辑按版本跳过 | 执行 `tbci._skill_install.install(tbci.__version__, force=True)`，或提升版本后重新安装 |
| 不希望写入 `~/.agents/skills` | 自动同步默认开启 | 设置环境变量 `TBCI_NO_SKILL=1` |

## 进度、调度与分片载入

| 现象 | 原因 | 处理 |
|---|---|---|
| 并行路径看不到内层进度 | 外层已统一报告，内层显式关闭以避免重复进度条 | 需要自定义逐任务观测时改用外层回调读取 `(done, total, info)` |
| `from_dataframe` 抛出 `ValueError` | 同时传入 `verbose` 与 `progress` | 只保留其中一个参数 |
| 进度回调不触发或未显示 | 传入 `progress=False` | 改为 `progress=True` 或自定义回调 |
| 内存预算未限制并行数 | 未设置 `memory_limit` 且未设置 `TBCI_MEMORY_LIMIT` | 显式传入 `memory_limit`，或设置环境变量为字节数或 `2GB` 等字符串 |
| BLAS 线程控制返回 `False` | 当前加载的后端既不支持 `threadpoolctl`，也未导出 OpenBLAS 或 MKL 符号 | 通过 `describe_runtime()` 查看 `blas_backend` 与 `blas_thread_control`，结果仍精确一致 |
| 分片语料比一次性载入少一个空文档 | 词项文件最后一行是空文档但缺少末尾换行符 | 保留末尾换行符，或使用 `CorpusBuilder.add_documents` 传入空列表 |
| `CorpusBuilder.finish` 二次调用报错 | 构建器已完成汇总 | 每次汇总使用独立构建器 |

## 主题模型

| 现象 | 原因 | 处理 |
|---|---|---|
| 拟合后区间为空或图件无置信带 | 模型无主题比例后验抽样 | 查看 `model.model_family` 或 `causal.extract(...).uncertainty`；需要区间时传入 `external_draws` |
| `DTM`、`DETM`、`TopicsOverTime`、`Scholar` 无法生成后验区间 | 这四类模型仅提供点估计 | 使用外部自助抽样，形状为 `S × D × K`，每行和为 1 |
| `topic_word` 无法直接获取矩阵 | 嵌套主题模型按时间返回结果 | 先查看模型专属时间属性，或使用 `tbci.export.export_topic_word` 获取时间平均 |
| 主题完全重复或几乎为空 | 主题数过多或预处理噪声较高 | 先使用 `viz.topic_health` 与 `viz.topic_similarity` 检查，再调整 `K` 或词表 |
| STM 协变量未进入模型 | 缺少 `prevalence` 或列名未对应 | 传入 `prevalence` 与 `prevalence_names`，可使用 `one_hot`、`spline` 或 `interaction` 构造 |
| KeyATM 静态拟合读取时间属性时报错 | 未传入 `times` 或 `timestamps` | 不读取未拟合的时间输出；导出时会跳过对应表格 |
| 文本被过度切分或领域词消失 | 分词器无法识别领域词 | 使用 `domain_dict` 保护领域词，`keep_words` 的优先级高于停用词 |
| 中文分词未生效 | 未安装 jieba 或 `backend` 为 `regex` | 安装 jieba 并使用 `backend="jieba"` 或 `auto`，或检查分词结果 |

## 因果角色模块

| 现象 | 原因 | 处理 |
|---|---|---|
| `causal.blind_topics` 拒绝外部模型 | 外部模型未声明处理变量盲态 | 在 `ExternalTopicModel` 或 `from_*` 中设置 `treatment_blind=True` |
| `require_draws` 抛出 `ValueError` | `theta_draws is None` | 传入 `external_draws`，或改用点估计并明确不报告区间 |
| `external_draws` 形状错误 | 必须为 `S × D × K` | 检查文档数、主题数与抽样数，并确认非负且行和为 1 |
| BERTopic 转换后行数减少 | `-1` 离群文档被丢弃 | 读取 `source["dropped_outliers"]`；设置 `skip_outliers=False` 可直接拒绝 |
| `topic_outcome` 表缺少 `ci_low` 与 `ci_high` | `uncertainty == "none"` | 属于预期行为，不生成区间 |

## 计量与因果估计

| 现象 | 原因 | 处理 |
|---|---|---|
| 返回 `UnsupportedOperation` | 请求在形式上合法但当前不支持 | 使用 `is_unsupported(result)` 判断，读取 `summary()`、`supported_options` 与 `alternatives` |
| `UnsupportedOperation` 无法被异常捕获 | 该对象是结果对象，不是异常 | 不应使用 `try/except` 代替能力检查 |
| 拟合抛出 `ValueError` | 输入维度、缺失值、非有限值或处理变量编码不符合要求 | 检查形状、缺失值与二值列是否恰好包含两个水平；此类输入错误会抛出异常 |
| DML 系数异常或交叉拟合报错 | 学习器、折叠或样本划分设置不当 | 先使用纯 NumPy 默认学习器验证，再替换外部学习器；固定 `random_state` |
| IV 的某些 `cov_type` 返回拒绝对象 | 当前仅支持 `unadjusted`、`robust`、`HC0` 至 `HC3` 与 `cluster` | 改用支持的协方差类型，或使用外部库并显式转换 |
| 面板或 DiD 标准误与预期不一致 | `cluster_entity`、`cluster_time`、`group_debias`、`debiased` 的参数设定不同 | 显式记录并固定这些参数，不混用默认值与外部库默认值 |
| RD 带宽或结果缺失 | 阈值附近支撑不足，或核与 `bwselect` 不受支持 | 查看返回对象字段与选项，先计算 `rdbwselect`，再检查样本密度 |
| 匹配失败或 ATT 为空 | 卡尺范围内无可用匹配 | 放宽 `caliper`、修改 `k` 或检查重叠性诊断 |
| 合成控制返回拒绝对象 | 有效供体不足或预处理期协变量缺失 | 检查供体池、处理单元编号与时间列 |

## 导出与可视化

| 现象 | 原因 | 处理 |
|---|---|---|
| `import tbci.viz` 提示缺少依赖 | 未安装 `viz` 依赖组 | 执行 `pip install "pytbci[viz]"`，或仅使用 `to_frame` 获取数值表 |
| 中文显示方框或乱码 | 字体不支持中文 | 向面板传入 `font="Microsoft YaHei"` 或本机可用中文字体，不修改全局 `rcParams` |
| 图件语言混排 | 运行时切换语言后未重新绘制 | 一次运行仅设置一种 `set_language`，重新创建或绘制面板 |
| 标题或图注位置仍有空白 | 仅隐藏了副标题或图注 | `title=None` 同时隐藏标题、默认副标题与默认图注；隐藏单个元素应使用对应参数传入 `None` |
| 文档-主题概率热力图难以辨认 | 高维矩阵信息密度过高 | 改为导出 `doc_topic.csv`，展示时使用主题文档数量直方图与气泡图 |
| 交互图导出缺少数据 | 某面板无 `to_frame` 或缺少可视化依赖 | 先调用 `to_frame` 验证数值，再绘制；Dashboard 缺失面板会在文末列出原因 |
| 导出 CSV 中文乱码 | 使用 Excel 直接打开 UTF-8 文件 | 导出文件使用 `utf-8-sig`，可直接使用 Excel 打开；程序读取时保留编码声明 |

## 路径与复现

- 所有程序示例使用相对路径，例如 `examples/data/zh_template.csv`、`examples/output/figures` 与 `output/lda`。
- 自定义输出目录时使用相对路径或环境变量，不在代码与文档中写死盘符与用户目录。
- 固定 `seed`，记录输入数据路径与模型超参数，以保证结果可复现。
- 遇到跨版本问题时，先确认 Python 版本与 `tbci.__file__`，再在同一进程中重新导入；修改包后应在新的 Python 进程中重新验证。