# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Unitree G1 velocity-tracking environment on rough terrain."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns

from isaaclab_tasks.core.velocity.config.g1.rough_env_cfg import (
    G1DepthStudentSceneCfg,
    G1RoughTeacherEnvCfg,
    G1StudentObservationsCfg,
)

from velocity_task.assets.robots.unitree import UNITREE_G1_29DOF_Physx_CFG
from ... import mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class G1RoughTeacherEnvCfgv1(G1RoughTeacherEnvCfg):

    def __post_init__(self):
        super().__post_init__()

        self.sim.physics.ovphysx.gpu_max_rigid_patch_count = 10 * 2**16
        self.sim.physics.ovphysx.gpu_collision_stack_size = 2**27
        self.scene.robot = UNITREE_G1_29DOF_Physx_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/[^/]*", history_length=3, track_air_time=True, update_period=0.005
        )
        self.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs"].step_height_range = (0.05, 0.17)
        self.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_height_range = (0.05, 0.17)

        self.actions.joint_pos.joint_names = ["^(?!.*_wrist_).*"]
        self.actions.joint_pos.scale = 0.25

        self.commands.base_velocity.rel_standing_envs = 0.1

        self.events.asset_parameters = None

        self.rewards.pelvis_height.params["target_height"] = 0.76
        self.rewards.pelvis_height.weight = -30
        self.rewards.joint_deviation_fingers = None
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.feet_support_edge.weight = -15.0
        self.rewards.feet_support_edge.params["sole_size"] = (0.20, 0.07, 0.019)
        self.rewards.feet_support_edge.params["sole_offset"] = (0.045, 0.0, -0.0255)
        self.rewards.joint_deviation_arms.params["asset_cfg"].joint_names = [".*_shoulder_.*_joint", ".*_elbow_joint"]
        self.rewards.stand_still = RewTerm(
            func=mdp.stand_wo_ang_still_joint_deviation_l1,
            weight=-1.0,
            params={
                "command_name": "base_velocity",
                "command_threshold": 0.1,
                "ang_command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", joint_names=["^(?!.*_wrist_).*"]),
            },
        )
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-0.1,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["^(?!.*_ankle_roll_link).*"]), "threshold": 1.0},
        )


@configclass
class G1RoughDepthStudentEnvCfgv1(G1RoughTeacherEnvCfgv1):

    scene: G1DepthStudentSceneCfg = G1DepthStudentSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: G1StudentObservationsCfg = G1StudentObservationsCfg()