"""Extension base class and built-in extensions for model components."""

from harv.models.extensions.base import AbstractExtension, ParamInfo
from harv.models.extensions.frame_offset import FrameOffset
from harv.models.extensions.gp import GP
from harv.models.extensions.jitter import Jitter
from harv.models.extensions.multi_survey import MultiSurveyOffset
from harv.models.extensions.multi_survey_jitter import MultiSurveyJitter
from harv.models.extensions.perspective import PerspectiveAcceleration
from harv.models.extensions.trend import MonomialTrend

__all__ = (
    "AbstractExtension",
    "FrameOffset",
    "GP",
    "Jitter",
    "KeplerianCompanion",
    "MonomialTrend",
    "MultiSurveyJitter",
    "MultiSurveyOffset",
    "ParamInfo",
    "PerspectiveAcceleration",
)


def __getattr__(name: str) -> object:
    # KeplerianCompanion wraps parameterizations, whose base module imports
    # ParamInfo from this package: importing it eagerly here would be circular.
    if name == "KeplerianCompanion":
        from harv.models.extensions.companion import (  # noqa: PLC0415
            KeplerianCompanion,
        )

        return KeplerianCompanion
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
