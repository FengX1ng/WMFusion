"""WMFusion package."""

from .config import load_config
from .models.wmfusion import WMFusion, build_model

__all__ = ["load_config", "WMFusion", "build_model"]
