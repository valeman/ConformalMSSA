"""ConformalMSSA: Distribution-free Conformalized Multivariate & Univariate SSA."""

from .model import ConformalMSSA, ConformalSSA, MSSAForecastResult, MSSAImputeResult

__version__ = "0.1.0"
__all__ = [
    "ConformalMSSA",
    "ConformalSSA",
    "MSSAForecastResult",
    "MSSAImputeResult",
    "__version__",
]
