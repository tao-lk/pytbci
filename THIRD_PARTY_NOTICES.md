# 第三方代码与许可证声明

本仓库主体使用顶层 `LICENSE` 中的许可证。`tbci.empirical` 中来自上游项目的算法与代码片段按下列来源逐项声明，未被复制的项目仅作为测试期金标准或公式参考，不随本包分发。

## StatsPAI

- 版本与来源：本地源码 `F:\因果学习算法包\01_核心效应估计\StatsPAI`，版本 1.61.0，Git 提交 `b0a29a3`；测试环境另安装 1.43.1 用于逐元素对照。
- 许可证：MIT License，Copyright (c) 2025 Bryce Wang。
- 直接复制并修改的文件：
  - `python/tbci/empirical/rd_cct/_core.py`
  - `python/tbci/empirical/rd_cct/_nn_variance.py`
  - `python/tbci/empirical/rd_cct/_cct_side.py`
  - `python/tbci/empirical/rd_cct/_cct_bandwidth.py`
  - `python/tbci/empirical/rd_cct/_cct_inference.py`
- 修改内容：将 `from ..exceptions import ...` 改为本地 `exceptions.py`；将 SciPy 正态密度替换为标准库数学表达式；将 SciPy `solve_triangular` 替换为 `numpy.linalg.solve`；不改变数值公式、带宽级联、偏差校正、最近邻方差或聚类方差。
- 复刻并兼容修正的算法：匹配模块的逻辑倾向得分、IPW 与 AIPW 影响函数、倾向得分权重、最近邻匹配；断点回归入口 `rd.py` 的输入清洗、带宽选项与结果统计量。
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

- 版本与来源：本地源码 `F:\因果学习算法包\03_准实验与计量\linearmodels`，版本 7.1，Git 提交 `7864297`；测试环境另安装 4.31 用于 Python 3.8 对照。
- 许可证：BSD 三条款风格许可证，Copyright (c) 2017 Kevin Sheppard。
- 使用方式：作为 OLS、WLS、稳健与聚类协方差、IV2SLS 与诊断、面板固定效应的公式和语义参考；没有直接复制源码文件，`_linalg.py`、`ols.py`、`iv.py`、`panel.py` 为独立 NumPy 实现。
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

## 测试期使用但未复制的项目

- DoubleML-Python，BSD-3-Clause：计划用于 P2 双重机器学习参考，尚未复制。
- EconML，MIT：计划用于 P2 元学习器公式参考，尚未复制。
- causal-learn，MIT：计划用于 P3 因果发现评估，尚未复制。
- Tigramite，GPL-3：许可证不兼容，不复制。
- CausalPFN，自定义许可证：许可边界不清且依赖 PyTorch，不复制。