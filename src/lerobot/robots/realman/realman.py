"""Realman robot implementation skeleton.

Replace placeholders with actual SDK calls.
"""
from __future__ import annotations

import time
from typing import Dict, Any, Optional

import numpy as np

from ..robot import Robot
from .config_realman import ConfigRealman

Observation = Dict[str, Any]
Action = Dict[str, Any]


class Realman(Robot):
    """Skeleton Realman robot with joint-velocity control and optional gripper.

    Contract:
    - observation: proprio.q (dof,), proprio.dq (dof,), optional proprio.gripper (1,)
      plus cameras defined in config.cameras.
    - action: flat vector (dof + gripper?) with convention +1=open, -1=close.
    """

    config_class = ConfigRealman
    name = "realman"

    def __init__(self, config: ConfigRealman):
        super().__init__(config)
        self.config = config
        self._connected: bool = False
        self._calibrated: bool = bool(self.calibration)
        self._last_obs: Optional[Observation] = None
        self._sdk = None  # real SDK client placeholder

    # ---- Feature specs ----
    @property
    def observation_features(self) -> Dict[str, Any]:
        ft: Dict[str, Any] = {
            "proprio.q": (self.config.dof,),
            "proprio.dq": (self.config.dof,),
        }
        if self.config.has_gripper:
            ft["proprio.gripper"] = (1,)
        for cam, cam_cfg in self.config.cameras.items():
            ft[cam] = (cam_cfg.height, cam_cfg.width, 3)
        return ft

    @property
    def action_features(self) -> Dict[str, Any]:
        dim = self.config.dof + (1 if self.config.has_gripper else 0)
        return {"action": (dim,)}

    # ---- Lifecycle ----
    def connect(self, calibrate: bool = True) -> None:
        # TODO: Initialize SDK connection
        self._connected = True
        if not self.is_calibrated and calibrate:
            self.calibrate()

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def calibrate(self) -> None:
        # TODO: homing & offsets acquisition via SDK
        self._calibrated = True
        self._save_calibration()

    def configure(self) -> None:
        # TODO: set gains, modes, etc.
        pass

    # ---- IO ----
    def get_observation(self) -> Observation:
        q = np.zeros((self.config.dof,), dtype=np.float32)
        dq = np.zeros((self.config.dof,), dtype=np.float32)
        obs: Dict[str, Any] = {"proprio.q": q, "proprio.dq": dq}
        if self.config.has_gripper:
            obs["proprio.gripper"] = np.array([0.0], dtype=np.float32)
        for cam in self.config.cameras.keys():
            pass  # attach real frames here
        self._last_obs = obs
        return obs

    def send_action(self, action: Action) -> Action:
        vec = action["action"].astype(np.float32)
        assert vec.shape[0] == self.action_features["action"][0]
        dq = vec[: self.config.dof] * float(self.config.action_scale_joint)
        grip = None
        if self.config.has_gripper:
            grip = float(vec[-1]) * float(self.config.action_scale_gripper)
        vmax = float(self.config.max_joint_velocity)
        dq = np.clip(dq, -vmax, vmax)
        # TODO: send dq + grip via SDK
        return action

    def disconnect(self) -> None:
        self._connected = False
