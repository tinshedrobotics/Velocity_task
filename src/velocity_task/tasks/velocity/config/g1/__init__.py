# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym


##
# Register Gym environments.
##


gym.register(
    id="VelocityTask-Velocity-Rough-G1-29DoF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:G1RoughTeacherEnvCfgv1",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1RoughTeacherPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="VelocityTask-Velocity-Rough-G1-Depth-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:G1RoughDepthStudentEnvCfgv1",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1RoughDepthStudentRunnerCfg",
        "default_agent": "rsl_rl",
    },
)