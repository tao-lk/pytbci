"""CCT bandwidth, bias correction and nearest-neighbour variance for RD.

The numerical modules in this package are copied from StatsPAI 1.43.1 and
modified only to replace its exception module and two SciPy calls with
NumPy equivalents. They remain under the MIT licence; see
``THIRD_PARTY_NOTICES.md``.
"""

from ._cct_bandwidth import (
    BW_SELECTORS,
    cct_bandwidth,
    cct_bias_corrected,
    masspoint_shares,
    release_conventions,
)
from ._core import _check_covariate_rank, _kernel_constants, _kernel_fn

__all__ = [
    "BW_SELECTORS",
    "cct_bandwidth",
    "cct_bias_corrected",
    "masspoint_shares",
    "release_conventions",
]