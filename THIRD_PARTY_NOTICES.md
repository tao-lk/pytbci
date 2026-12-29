# 第三方代码与许可证声明

本仓库主体使用顶层 `LICENSE` 中的许可证。`tbci.empirical` 中来自上游项目的算法与代码片段按下列来源逐项声明，未被复制的项目仅作为测试期金标准或公式参考，不随本包分发。本文件同时进入源码仓库、sdist 与 wheel，供许可证审查与再分发时保留。

## StatsPAI

- 版本与来源：StatsPAI，版本 1.61.0，Git 提交 `b0a29a3`；测试环境另安装 1.43.1 用于逐元素对照。
- 许可证：MIT License，Copyright (c) 2025 Bryce Wang。
- 直接复制并修改的文件：
  - `python/tbci/empirical/rd_cct/_core.py`
  - `python/tbci/empirical/rd_cct/_nn_variance.py`
  - `python/tbci/empirical/rd_cct/_cct_side.py`
  - `python/tbci/empirical/rd_cct/_cct_bandwidth.py`
  - `python/tbci/empirical/rd_cct/_cct_inference.py`
- 修改内容：将 `from ..exceptions import ...` 改为本地 `exceptions.py`；将 SciPy 正态密度替换为标准库数学表达式；将 SciPy `solve_triangular` 替换为 `numpy.linalg.solve`；不改变数值公式、带宽级联、偏差校正、最近邻方差或聚类方差。
- 复刻并兼容修正的算法：匹配模块的逻辑倾向得分、IPW 与 AIPW 影响函数、倾向得分权重、最近邻匹配；断点回归入口 `rd.py` 的输入清洗、带宽选项与结果统计量；P3 的 `staggered.py`、`synth.py` 与 `discovery.py` 为独立 NumPy 实现，StatsPAI 1.43.1 仅作为 Callaway-Sant'Anna、Sun-Abraham、Goodman-Bacon、合成控制与 PC-stable 的逐值对照金标准，未直接复制这些模块的源码。
- 上游许可证全文：

```text
MIT License

Copyright (c) 2025 Bryce Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## linearmodels

- 版本与来源：linearmodels，版本 7.1，Git 提交 `7864297`；测试环境另安装 4.31 用于 Python 3.8 对照。
- 许可证：BSD 三条款风格许可证，Copyright (c) 2017 Kevin Sheppard。
- 使用方式：作为 OLS、WLS、稳健与聚类协方差、IV2SLS 的pinv与QR求解、IV诊断、面板固定效应及Driscoll-Kraay与实体自相关协方差的公式和语义参考；没有直接复制源码文件，`_linalg.py`、`ols.py`、`iv.py`、`panel.py` 为独立 NumPy 实现。
- 上游许可证全文：

```text
Copyright (c) 2017 Kevin Sheppard. All rights reserved.

Developed by: Kevin Sheppard (kevin.sheppard@economics.ox.ac.uk,
kevin.k.sheppard@gmail.com)
http://www.kevinsheppard.com

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the
"Software"), to deal with the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimers.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimers in the
  documentation and/or other materials provided with the distribution.

- Neither the name of Kevin Sheppard, nor the names of other
  contributors may be used to endorse or promote products derived from
  this Software without specific prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR
ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
```

## statsmodels

- 版本与来源：测试环境安装 0.14.1 与 0.23.3。
- 许可证：BSD-3-Clause，Copyright (c) Statsmodels Developers。
- 使用方式：作为 OLS、WLS、HC0 至 HC3 与结果字段的金标准；没有复制 statsmodels 源码。`interop.py` 中的 `from_statsmodels_result` 只在使用者主动调用时读取外部结果对象。

## DoubleML-Python

- 版本与来源：DoubleML-Python，Git 提交 `db4b33a`。
- 许可证：BSD 3-Clause License，Copyright (c) 2019-2026, Philipp Bach, Victor Chernozhukov, Sven Klaassen, Malte S. Kurz, Martin Spindler。
- 使用方式：作为 `python/tbci/empirical/dml.py` 中 `DoubleMLPLR`、`DoubleMLIRM`、`DoubleMLPLIV`、`DoubleMLIIVM` 的估计方程、Neyman 正交得分、交叉拟合、DML1 与 DML2 聚合、重复抽样中位数聚合、IPW 归一化、IIVM subgroups、标准误与异常语义参考；没有直接复制源码文件，`dml.py` 与 `learners.py` 为独立 NumPy 实现，依赖闭包不包含 DoubleML、Optuna 或 sparse。
- 上游许可证全文：

```text
BSD 3-Clause License

Copyright (c) 2019-2026, Philipp Bach, Victor Chernozhukov, Sven Klaassen, Malte S. Kurz, Martin Spindler
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## EconML

- 版本与来源：EconML，版本 0.17.1，Git 提交 `0a42032`。
- 许可证：MIT License，Copyright (c) PyWhy contributors；上游 LICENSE 同时包含 econml.tree 与 econml.grf 中来自 scikit-learn 的 BSD 3-Clause 条款。本仓库未复制上述树模块或 grf 模块。
- 使用方式：作为 `python/tbci/empirical/metalearners.py` 中 `TLearner`、`SLearner`、`XLearner` 与 `DRLearner` 的效应公式、交叉拟合、倾向得分截断、`DRLearner` 的 `n_rep` 重复交叉拟合聚合与伪结局构造参考；作为 `python/tbci/empirical/forest.py` 中因果森林与线性矩森林的矩分裂准则、honest splitting 与局部中心化语义参考。没有直接复制源码文件，`metalearners.py`、`learners.py` 与 `forest.py` 为独立 NumPy 实现，运行期依赖不包含 EconML、scikit-learn 或 joblib；因果森林的方差定义未与 EconML GRF 做逐值对照。
- 上游许可证全文：

```text
    MIT License

    Copyright (c) PyWhy contributors. All rights reserved.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
```

## causal-learn 与 LiNGAM

- 版本与来源：causal-learn，Git 提交取自本仓库引入的上游源码，GitHub 项目 `py-why/causal-learn`；LiNGAM 模块版本 1.5.4，来源 `cdt15/lingam`。
- 许可证：两者均为 MIT License；causal-learn 为 Copyright (c) 2022 cmu-phil，LiNGAM 为 Copyright (c) 2019 T.Ikeuchi, G.Haraoka, M.Ide, W.Kurebayashi, S.Shimizu。
- 直接复制并修改的文件：`python/tbci/causallearn/` 下的全部算法源码。
- 修改内容：将内部绝对导入从 `causallearn` 改写为 `tbci.causallearn`；将 `pydot`、`momentchi2`、`pygam`、`graphviz`、`matplotlib`、`pandas` 与 `networkx` 等可选依赖改为延迟导入并给出安装提示；Fisher-z 检验使用标准库 `math.erfc` 计算双侧正态尾概率；新增统一进度参数与进度回调；补充运行期依赖声明、许可证文件与包级延迟导出。核心数值公式与算法流程未改变。
- 许可证全文随包保存在 `python/tbci/causallearn/LICENSES/causal-learn-LICENSE.txt` 与 `python/tbci/causallearn/LICENSES/lingam-LICENSE.txt`。

## 停用词与示例数据

- stopwords-iso，MIT License，Copyright (c) 2020 Gene Diaz，许可证全文随包保存在 `python/tbci/shared/_data/STOPWORDS_ISO_LICENSE.txt`。
- `stopwords-master/` 中的中文停用词表来自公开停用词集合，来源说明见该目录的 `README.md`。
- `python/tbci/shared/datasets/_data/gadarian.csv` 为 Gadarian 与 Albertson 移民实验开放式回答的公开教学数据集，引用见 `tbci.shared.datasets` 注册信息。

## 测试期使用但未复制的项目

- causal-learn，MIT：作为 PC-stable 骨架、Fisher-z 条件独立检验与 Meek 定向规则的概念与结果参考；`discovery.py` 为独立 NumPy 实现，完整适配副本位于 `tbci.causallearn`。
- Tigramite，GPL-3：许可证不兼容，不复制。
- CausalPFN，自定义许可证：许可边界不清且依赖 PyTorch，不复制。