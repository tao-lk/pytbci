# pytbci 架构更新对照记录

测试环境：Windows-11-10.0.22631-SP0

CPU 核心数：12

Python 版本：3.12.3

NumPy 版本：2.4.6

## 进度与并行对照

速度比为对照耗时除以基线耗时，小于1表示对照实现更快，大于1表示对照实现更慢。

| 类别 | 函数或模型 | 基线 | 对照实现 | 基线耗时秒 | 对照耗时秒 | 速度比 | 精度指标 | 误差 | 容差 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| progress | coherence_u_mass | progress=False | callback | 0.001352 | 0.001336 | 0.988 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | coherence_c_v | progress=False | callback | 0.002779 | 0.003039 | 1.094 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | coherence_ci_u_mass | progress=False | callback | 0.020475 | 0.017899 | 0.874 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | standard_errors_bootstrap | progress=False | callback | 0.189513 | 0.189123 | 0.998 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | permutation_test | progress=False | callback | 0.134011 | 0.134496 | 1.004 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | search_k_serial | progress=False | callback | 0.414037 | 0.408705 | 0.987 | max_abs_diff | 0 | 1e-10 | 通过 |
| scheduling | search_k_parallel_2 | n_jobs=1 | n_jobs=2 | 0.414037 | 0.287107 | 0.693 | max_abs_diff | 0 | 1e-10 | 通过 |
| scheduling | search_k_parallel_4 | n_jobs=1 | n_jobs=4 | 0.414037 | 0.156947 | 0.379 | max_abs_diff | 0 | 1e-10 | 通过 |
| scheduling | search_k_memory_capped | n_jobs=1 | n_jobs=4 with 1KB budget | 0.414037 | 0.418586 | 1.011 | max_abs_diff | 0 | 1e-10 | 通过 |
| progress | cross_validate_serial | progress=False | callback | 0.372618 | 0.363466 | 0.975 | max_abs_diff | 0 | 1e-10 | 通过 |
| scheduling | cross_validate_parallel_2 | n_jobs=1 | n_jobs=2 | 0.372618 | 0.200121 | 0.537 | max_abs_diff | 0 | 1e-10 | 通过 |
| scheduling | cross_validate_parallel_4 | n_jobs=1 | n_jobs=4 | 0.372618 | 0.152137 | 0.408 | max_abs_diff | 0 | 1e-10 | 通过 |
| progress | doublemlplr | progress=False | callback | 0.001626 | 0.001518 | 0.933 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | doublemlpliv | progress=False | callback | 0.001687 | 0.001700 | 1.008 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | doublemlirm | progress=False | callback | 0.003280 | 0.003404 | 1.038 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | doublemliivm | progress=False | callback | 0.006528 | 0.006044 | 0.926 | max_abs_diff | 0 | 1e-12 | 通过 |
| progress | placebo_test | progress=False | callback | 0.001755 | 0.001648 | 0.939 | max_abs_diff | 0 | 0 | 通过 |
| progress | randomization_test | progress=False | callback | 0.003835 | 0.003409 | 0.889 | max_abs_diff | 0 | 0 | 通过 |
| progress | synthetic_control | progress=False | callback | 0.003947 | 0.003738 | 0.947 | max_abs_diff | 0 | 0 | 通过 |
| blas | single_dot_threads_2 | blas_threads(1) | blas_threads(2) | 0.030521 | 0.019557 | 0.641 | max_abs_diff | 0 | 1e-08 | 通过 |
| blas | single_dot_threads_4 | blas_threads(1) | blas_threads(4) | 0.030521 | 0.012769 | 0.418 | max_abs_diff | 5.68434e-14 | 1e-08 | 通过 |
| blas | single_dot_threads_12 | blas_threads(1) | blas_threads(12) | 0.030521 | 0.014905 | 0.488 | max_abs_diff | 0 | 1e-08 | 通过 |
| blas | concurrent_4_tasks_threads_1 | default BLAS threads | blas_threads(1) | 0.034318 | 0.043740 | 1.275 | max_abs_diff | 2.84217e-14 | 1e-08 | 通过 |
| blas | concurrent_4_tasks_threads_3 | default BLAS threads | blas_threads(3) | 0.034318 | 0.035494 | 1.034 | max_abs_diff | 0 | 1e-08 | 通过 |
| sharding | Corpus.from_shards_vs_from_documents | Corpus.from_documents | Corpus.from_shards | 0.033258 | 0.017595 | 0.529 | exact_equality | 0 | 0 | 通过 |
| sharding | CorpusBuilder_vs_from_documents | Corpus.from_documents | CorpusBuilder | 0.033258 | 0.024483 | 0.736 | exact_equality | 0 | 0 | 通过 |
| sharding | from_dataframe_streaming_vs_oneshot | one-shot DataFrame tokenization | shard_size=500 | 0.037499 | 0.055545 | 1.481 | exact_equality | 0 | 0 | 通过 |
| sharding | from_dataframe_tracemalloc_peak | one-shot tokenization | shard_size=250 | 1.022953 | 0.713205 | 0.697 | python_peak_bytes | -8.42042e+06 | 0 | 通过 |

## 运行期调度与分片检查

| 类别 | 函数 | 输入或基线 | 精度指标 | 实际值 | 期望或容差 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| blas | blas_threads_restored | initial=12 | threads_restored | 0 | 0 | 通过 |
| scheduling | resolve_workers | n_jobs=1 tasks=6 bytes=0 limit=None | workers | 1 | 1 | 通过 |
| scheduling | resolve_workers | n_jobs=2 tasks=6 bytes=0 limit=None | workers | 2 | 2 | 通过 |
| scheduling | resolve_workers | n_jobs=-1 tasks=4 bytes=0 limit=None | workers | 4 | 4 | 通过 |
| scheduling | resolve_workers | n_jobs=8 tasks=8 bytes=600 limit=1000 | workers | 1 | 1 | 通过 |
| scheduling | resolve_workers | n_jobs=8 tasks=8 bytes=400 limit=1000 | workers | 2 | 2 | 通过 |

## 一致性与模型耗时占比

- single_lda_fit_seconds：0.067487
- coherence_c_v_seconds：0.001794
- coherence_u_mass_seconds：0.001352
- search_k_serial_seconds：0.414037
- cross_validate_serial_seconds：0.372618
- coherence_c_v_share_of_fit：0.026584
- search_k_best_parallel_speedup：2.638063
- cross_validate_best_parallel_speedup：2.449221

## 结论

- 进度回调在全部覆盖函数中不改变数值结果，额外耗时为毫秒级。
- NumPy 没有按调用设置核心数的接口；本实现先尝试 threadpoolctl，未识别到 BLAS 线程池时直接调用已加载 OpenBLAS 或 MKL 的线程设置符号，并在退出上下文时恢复原线程数。
- 单任务矩阵乘法增加 BLAS 线程数可以明显缩短耗时；多任务并发时按 CPU 核心数除以 worker 数分配每个 worker 的 BLAS 线程数，避免每个任务都占满全部核心。
- 一致性评分单次耗时远小于模型拟合，Rust 重写一致性评分的收益有限，保留现有 Rust 共现核心与 Python 编排。
- 选择与交叉验证编排在较大工作量下由多线程拟合获得加速，内存预算通过 resolve_workers 限制 worker 数量，结果与串行完全一致。
- 分片流式语料与一次性载入在词表、文档、保留索引和元数据上完全一致，并显著降低 Python 侧分词峰值内存。
