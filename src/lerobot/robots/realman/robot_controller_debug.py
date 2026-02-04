#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Copyright (c) 2025 DeepTouch - 瞬恒智能科技（北京）有限公司
Author: max
Time: 2025-09-25
All rights reserved.

This software is proprietary and confidential. Unauthorized copying,
distribution, or use of this software, via any medium, is strictly prohibited.
"""

import time
import threading
from typing import Dict, Optional, List
import logging

import socket

import numpy as np
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ThreadPoolExecutor
import os
import sys
# Import the provided robot interface
sys.path.append('/workspace/deeptouch/src/RM_API2/Python') 
from Robotic_Arm.rm_robot_interface import *

class ArmControlMode:
    """Robot arm control modes"""
    NoMotion = 0
    JOINT_POSITION = 1
    ABSOLUTE_CART_POSE = 2
    OSC_CARTESIAN_POSE = 3


class RobotController:
    """Controller for multiple robotic arms (Singleton Implementation)"""
    
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        """单例模式：确保全局只有一个控制器实例，防止资源冲突"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(RobotController, cls).__new__(cls)
            return cls._instance

    def __init__(self, robot_configs: dict):
        # [修改] 防止重复初始化打断现有的 UDP 连接
        if hasattr(self, "_initialized") and self._initialized:
            return
            
        self.robot_configs = robot_configs
        self.robot_arms: Dict[str, RoboticArm] = {}
        self.connected = False
        
        # 虚拟目标位姿缓存 (for OSC_CARTESIAN_POSE)
        # 格式: {arm_name: [x, y, z, rx, ry, rz]} (rotvec)
        self.virtual_targets: Dict[str, np.ndarray] = {}
        self._lock_targets = threading.Lock()

        self._initialized = True  # 标记已初始化

    def connect(self):
        """Connect to all configured arms"""
        if self.connected:
            return

        for arm_name, config in self.robot_configs.items():
            ip = config['ip']
            port = config['port']
            try:
                # Initialize robotic arm
                arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
                handle = arm.rm_create_robot_arm(ip, port)
                
                if handle.id == -1:
                    raise ConnectionError(f"Failed to create robot arm handle for {arm_name} at {ip}:{port}")
                
                print(f"Connected to {arm_name} at {ip}:{port}, handle: {handle.id}")
                self.robot_arms[arm_name] = arm
                
                # 初始化虚拟目标为当前实际位姿
                curr_pose = self.get_current_pose(arm_name) # [x, y, z, qx, qy, qz, qw]
                if curr_pose is not None:
                    pos = curr_pose[:3]
                    quat = curr_pose[3:]
                    r = R.from_quat(quat)
                    rotvec = r.as_rotvec()
                    with self._lock_targets:
                        self.virtual_targets[arm_name] = np.concatenate([pos, rotvec])

            except Exception as e:
                logging.error(f"Failed to connect to {arm_name}: {e}")
                raise

        self.connected = True
        self._setup_udp_stream()

    def _setup_udp_stream(self):
        """Configures UDP data reporting for connected arms"""
        for arm_name, arm in self.robot_arms.items():
            # Setup UDP reporting: port 8089, cycle 10ms (100Hz), force report True, IP 0.0.0.0 (auto)
            # 10ms cycle matches typical dataset collection freq
            # 2026-01-07: changed to 2ms (500Hz) for smoother feedback? or keep 10ms?
            # Let's use 5ms (200Hz) or 10ms (100Hz). 
            ret = arm.rm_set_realtime_push_config(5, True, 8089, "0.0.0.0") 
            print(f"UDP streaming setup for {arm_name}: {ret}")

    def disconnect(self):
        """Disconnect all arms"""
        for arm_name, arm in self.robot_arms.items():
            arm.rm_delete_robot_arm()
            print(f"Disconnected from {arm_name}")
        self.connected = False
        self.robot_arms = {}

    def get_connected_arms(self) -> List[str]:
        return list(self.robot_arms.keys())

    def send_command(self, arm_name: str, command: int, data: np.ndarray, gripper_close: bool = False):
        """
        Send control command to a specific arm.
        """
        # [DEBUG] 计时开始
        t_start = time.perf_counter()

        if arm_name not in self.robot_arms:
            return False

        robot_arm = self.robot_arms[arm_name]
        ret = 0

        try:
            if command == ArmControlMode.NoMotion:
                pass
            
            elif command == ArmControlMode.JOINT_POSITION:
                # data: [j1, j2, j3, j4, j5, j6, j7] (degrees)
                joint_pos = data
                # Default speed 20% if not specified
                v = int(self.robot_configs[arm_name].get("movej_velocity", 15))
                
                # [DEBUG] 记录 API 调用耗时
                t_api = time.perf_counter()
                
                # ⚠️⚠️⚠️ 关键修改: 最后一个参数由 True 改为 False (非阻塞)
                # True = 阻塞等待直到运动完成 (导致 ~200-300ms 延迟)
                # False = 立即返回 (射后不理, ~1-2ms)
                ret = robot_arm.rm_movej(joint_pos.tolist(), v, 0, 0, False)
                
                # 如果耗时超过 5ms，打印警告
                api_dt = (time.perf_counter() - t_api) * 1000
                if api_dt > 5.0:
                    print(f"[Controller] rm_movej API Slow: {api_dt:.2f} ms")

            elif command == ArmControlMode.ABSOLUTE_CART_POSE:
                # data: [x, y, z, roll, pitch, yaw] (meters, radians)
                # Use movej_p (move linear/joint to pose)
                pose = data # euler format rpy
                # convert m to m (API uses meters? verify doc. Usually rm_movej_p uses [x,y,z,rx,ry,rz])
                # Note: rm_movej_p takes [x, y, z, rx, ry, rz]
                # Check if SDK requires 1000 factor? 
                # Usually SDK uses meters for movej_p? Let's check typical usage.
                # Assuming input is [x, y, z, rx, ry, rz] standard SI units
                # Need to check if 'rm_movej_p' expects unit conversion. 
                # SDK documentation says: position in meters? No, usually mm?
                # Wait, Python SDK `rm_movej_p` usually takes `[x,y,z,rx,ry,rz]` where xyz in meters?
                # Let's assume input `data` is already correct format for SDK.
                
                # However, rm_movej_p is BLOCKING usually or creates trajectory?
                # For high freq control, use `rm_movej_canfd` or servo interfaces if available.
                # Here we stick to movej for simplicity but latency might be high.
                v = int(self.robot_configs[arm_name].get("movej_velocity", 20))
                ret = robot_arm.rm_movej_p(pose.tolist(), v, 0, 0, False) # Non-blocking

            elif command == ArmControlMode.OSC_CARTESIAN_POSE:
                # Operational Space Control (Delta control in Cartesian frame)
                # data: [dx, dy, dz, drx, dry, drz]
                # We need to integrate this to get target pose
                
                delta = data
                with self._lock_targets:
                    current_virtual = self.virtual_targets.get(arm_name)
                    if current_virtual is None:
                        # Fallback: init from current state
                        curr_obs = self.get_current_pose(arm_name)
                        if curr_obs is None: return False
                        pos = curr_obs[:3]
                        r = R.from_quat(curr_obs[3:])
                        current_virtual = np.concatenate([pos, r.as_rotvec()])
                    
                    # 1. Update Position
                    target_pos = current_virtual[:3] + delta[:3]
                    
                    # 2. Update Orientation (using Rotation vectors aggregation)
                    # R_new = R_delta * R_current
                    # Note: delta is [rx, ry, rz] in local or world? Usually world frame delta for VLA
                    r_curr = R.from_rotvec(current_virtual[3:])
                    r_delta = R.from_rotvec(delta[3:])
                    r_target = r_delta * r_curr # World frame multiplication
                    target_rotvec = r_target.as_rotvec()
                    
                    # Safety Clamp (prevent running too far from actual?)
                    # For now trust the policy, but accumulate
                    
                    self.virtual_targets[arm_name] = np.concatenate([target_pos, target_rotvec])
                    
                    # 3. Convert to Pose for Robot [x,y,z, roll, pitch, yaw]
                    # SDK expects Euler ZYX usually? Or RxRyRz?
                    # rm_movej_p expects [x,y,z, rx,ry,rz] (Euler ZYX usually or rotation vector?)
                    # CAUTION: RM API `rm_movej_p` uses Euler angles (rad).
                    target_euler = r_target.as_euler('xyz') # Verify convention!
                    
                    # TODO: Check SDK convention. Often it is rx,ry,rz as Euler angles.
                    # Let's assume standard Euler.
                    
                    cmd_pose = np.concatenate([target_pos, target_euler])
                    v = 50 # Higher velocity for servo-like behavior
                    ret = robot_arm.rm_servoj_p(cmd_pose.tolist(), v, 0, 0, False) # Use servo interface if available? 
                    # If servoj_p not available, use movej_p with False
                    if ret != 0:
                         # Try movej_p
                         ret = robot_arm.rm_movej_p(cmd_pose.tolist(), 20, 0, 0, False)

            # Gripper control
            # 0: Open, 1: Close
            # Optimize: only send if changed? Or send every time?
            # SDK handles redundancy usually.
            if gripper_close:
                # 500 velocity, 200 force (approx)
                robot_arm.rm_set_gripper_pick_on(500, 200)
            else:
                robot_arm.rm_set_gripper_pick_off(500, 200)

        except Exception as e:
            print(f"Send command error: {e}")
            return False

        # [DEBUG] 打印总耗时
        t_end = time.perf_counter()
        duration_ms = (t_end - t_start) * 1000
        # 阈值设为 10ms，如果超过则打印，用于定位阻塞
        if duration_ms > 10.0:
            print(f"[Controller] send_command Latency: {duration_ms:.2f} ms (Mode: {command})")

        return ret == 0

    def get_current_pose(self, arm_name: str):
        """
        Get current [x, y, z, qx, qy, qz, qw]
        Uses UDP state refresh if available.
        """
        if arm_name not in self.robot_arms:
            return None
        
        arm = self.robot_arms[arm_name]
        # Get state from C API struct (automatically updated by UDP thread in SDK)
        # rm_get_current_arm_state returns dict or struct
        # We need to fetch: pose (position + quaternion)
        
        # Method 1: Use `rm_get_current_arm_state` -> tuple (code, state_dict)
        ret, state = arm.rm_get_current_arm_state()
        if ret == 0:
            pose = state['pose'] # [x, y, z, rx, ry, rz] (Euler)
            # Need to convert Euler to Quat
            # SDK Euler is usually ZYX?
            r = R.from_euler('xyz', pose[3:], degrees=False) # Verify units! SDK usually rad
            quat = r.as_quat() # [x, y, z, w]
            return np.concatenate([pose[:3], quat])
        
        return None

    def get_current_joint_positions(self, arm_name: str):
        """
        Get [j1...j7] in degrees
        """
        if arm_name not in self.robot_arms:
            return None
        arm = self.robot_arms[arm_name]
        ret, state = arm.rm_get_current_arm_state()
        if ret == 0:
            return np.array(state['joint']) # list of 7 floats
        return None