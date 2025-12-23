"""Realman robot integration.

Exports Realman and its config for factory discovery.
"""

# The realman implementation files use names `realman_config.py` and
# `realman_robot.py`. Import the actual classes exported there so the
# package can be imported without ModuleNotFoundError.
from .realman_config import RealmanRobotConfig, SimpleCameraConfig
from .realman_robot import RealmanRobot

__all__ = ["RealmanRobotConfig", "SimpleCameraConfig", "RealmanRobot"]
