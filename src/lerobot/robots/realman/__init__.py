"""Realman robot integration.

Exports Realman and its config for factory discovery.
"""

from .config_realman import ConfigRealman
from .realman import Realman

__all__ = ["ConfigRealman", "Realman"]
