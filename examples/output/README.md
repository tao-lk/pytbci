# 中英文演示运行结果

本目录保存 `tbci` 在中文与英文 480 行模板数据上的全量演示输出，运行环境为 Python 3.12，运行日期为 2026-12-28，代码版本为 `0.0.8`。

## 检查结论

两套语言的 9 个检查程序全部通过。

| 检查项 | 中文 | 英文 |
| --- | ---: | ---: |
| 原生主题模型、参数矩阵与因果抽取接口约定 | 13/13 | 13/13 |
| 五类因果角色模块 | 9/9 | 9/9 |
| 计量与因果估计器 | 36/36 | 36/36 |
| 外部主题模型转换 | pass | pass |
| 模型与面板导出 | 14/14 | 14/14 |
| 主题可视化 | 39/39 | 39/39 |
| 计量因果可视化 | 7/7 | 7/7 |
| Dashboard 版式与语言约定 | 3/3 | 3/3 |
| 样式选项与 16 主题色差 | 6/6 | 6/6 |

中英文真实模板数据另进行了优化前后 48 项数值一致性比较，覆盖 OLS、WLS、设计诊断、匹配、IPW、AIPW 与两个森林模型。结构差异为 0，130 项数值字段存在浮点尾差，最大绝对差 `1.14e-13`，最大相对差 `1.88e-13`。

## 目录内容

| 路径 | 内容 |
| --- | --- |
| `figures/` | 96 张 PNG、8 份交互 HTML 与 2 份 K 寻优 CSV，文件名以 `zh_` 或 `en_` 开头 |
| `exports/zh/` | 13 个中文主题模型目录与 `panels/` 面板数据表 |
| `exports/en/` | 13 个英文主题模型目录与 `panels/` 面板数据表 |
| `style/` | 中英文自定义样式、隐藏标题、文档地图、Dashboard 与 16 主题气泡图 |
| `reports/zh/` | 中文 9 个检查程序的完整运行日志 |
| `reports/en/` | 英文 9 个检查程序的完整运行日志 |
| `reports/summary.json` | 输出数量、字节大小与一致性审计摘要 |

模型导出目录统一包含 `topic_word.csv`、`doc_topic.csv`、`top_words.csv`、`topic_summary.csv`、`arrays.npz`、`manifest.json` 与模型专属表。交互 HTML 包括中英文 LDA Dashboard、文档地图、样式检查 Dashboard 与样式检查文档地图。

## 复现方式

在仓库根目录执行相对路径命令。重新运行将覆盖对应语言的图件、导出、样式与日志。

```powershell
$env:PYTHONPATH = "python"
$env:MPLBACKEND = "Agg"
python examples\check_topic_models.py --lang zh
python examples\check_causal_layer.py --lang zh
python examples\check_empirical_suite.py --lang zh
python examples\check_external_topic.py --lang zh
python examples\check_exports.py --lang zh
python examples\check_topic_visuals.py --lang zh
python examples\check_causal_visuals.py --lang zh
python examples\check_dashboard.py --lang zh
python examples\check_style_options.py --lang zh
```

英文结果将 `--lang zh` 替换为 `--lang en` 后按同样顺序执行。