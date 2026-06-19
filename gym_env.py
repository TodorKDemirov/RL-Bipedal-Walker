import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer


class BipedEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, xml_path="assets/biped_3d_rl.xml", render_mode=None):
        super().__init__()

        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.viewer = None

        self.frame_skip = 10
        self.max_steps = 1000
        self.step_count = 0

        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.model.nu,),
            dtype=np.float32,
        )

        obs = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs.shape,
            dtype=np.float32,
        )

    def _set_joint(self, name, value):
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        qpos_id = self.model.jnt_qposadr[joint_id]
        self.data.qpos[qpos_id] = value

    def _get_joint(self, name):
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        qpos_id = self.model.jnt_qposadr[joint_id]
        return self.data.qpos[qpos_id]

    def _get_obs(self):
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()

        obs = np.concatenate([
            qpos[2:],
            qvel,
            self.prev_action,
        ])

        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0
        self.prev_action[:] = 0.0

        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = 0.72

        self.data.qpos[3] = 1.0
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = 0.0

        self._set_joint("left_hip_pitch", -0.25)
        self._set_joint("right_hip_pitch", -0.25)

        self._set_joint("left_knee_joint", 0.45)
        self._set_joint("right_knee_joint", 0.45)

        self._set_joint("left_ankle_pitch", -0.20)
        self._set_joint("right_ankle_pitch", -0.20)

        self.data.qpos[:] += self.np_random.normal(
            0.0,
            0.01,
            size=self.model.nq,
        )
        self.data.qvel[:] = self.np_random.normal(
            0.0,
            0.01,
            size=self.model.nv,
        )

        self.data.qpos[3:7] /= np.linalg.norm(self.data.qpos[3:7])

        mujoco.mj_forward(self.model, self.data)

        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        self.data.ctrl[:] = action

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        torso_height = self.data.qpos[2]
        quat = self.data.qpos[3:7]
        upright = self._upright_from_quat(quat)

        x_vel = self.data.qvel[0]
        y_vel = self.data.qvel[1]
        z_vel = self.data.qvel[2]

        roll_rate = self.data.qvel[3]
        pitch_rate = self.data.qvel[4]
        yaw_rate = self.data.qvel[5]

        joint_vel = self.data.qvel[6:]

        angular_stability_penalty = 4 * (
            abs(roll_rate) + abs(pitch_rate) + abs(yaw_rate)
        )

        joint_speed_penalty = 0.75 * np.sum(np.square(joint_vel))

        height_target = 0.70
        height_error = abs(torso_height - height_target)

        alive_reward = 1.0
        forward_reward = 2.0 * max(0.0, x_vel)
        upright_reward = 3.0 * upright
        height_reward = 1.0 * np.exp(-10.0 * height_error)

        side_penalty = 1.2 * abs(y_vel)
        y_position_penalty = 1.2 * abs(self.data.qpos[1])
        yaw_penalty = 0.25 * abs(yaw_rate)
        vertical_penalty = 0.2 * abs(z_vel)

        energy_penalty = 4 * np.sum(np.square(action))
        smooth_penalty = 0.12 * np.sum(np.square(action - self.prev_action))

        left_foot_y = self.data.body("left_foot").xpos[1]
        right_foot_y = self.data.body("right_foot").xpos[1]
        stance_width = abs(left_foot_y - right_foot_y)

        target_stance = 0.40
        stance_penalty = 2.0 * max(0.0, stance_width - target_stance) ** 2

        left_foot_pos = self.data.body("left_foot").xpos
        right_foot_pos = self.data.body("right_foot").xpos

        left_foot_z = left_foot_pos[2]
        right_foot_z = right_foot_pos[2]

        left_foot_vel = self.data.body("left_foot").cvel[3:6]
        right_foot_vel = self.data.body("right_foot").cvel[3:6]

        foot_speed_penalty = 0.08 * (
            np.sum(np.square(left_foot_vel)) +
            np.sum(np.square(right_foot_vel))
        )

        foot_height_diff = abs(left_foot_z - right_foot_z)

        one_foot_lift_reward = 1.1 * np.exp(
            -30.0 * abs(foot_height_diff - 0.10)
        )

        both_feet_high_penalty = 4.0 * max(
            0.0,
            min(left_foot_z, right_foot_z) - 0.06
        ) ** 2

        left_knee = self._get_joint("left_knee_joint")
        right_knee = self._get_joint("right_knee_joint")

        knee_reward = 0.75 * (
            np.exp(-5.0 * abs(left_knee - 0.55)) +
            np.exp(-5.0 * abs(right_knee - 0.55))
        )

        reward = (
            alive_reward
            + forward_reward
            + upright_reward
            + height_reward
            + knee_reward
            + one_foot_lift_reward
            - side_penalty
            - y_position_penalty
            - yaw_penalty
            - vertical_penalty
            - energy_penalty
            - smooth_penalty
            - joint_speed_penalty
            - stance_penalty
            - foot_speed_penalty
            - both_feet_high_penalty
            - angular_stability_penalty
        )

        fallen = torso_height < 0.40 or upright < 0.55

        if fallen:
            reward -= 20.0

        terminated = fallen
        truncated = self.step_count >= self.max_steps

        self.prev_action = action.copy()

        info = {
            "torso_height": torso_height,
            "upright": upright,
            "x_vel": x_vel,
            "y_vel": y_vel,
            "roll_rate": roll_rate,
            "pitch_rate": pitch_rate,
            "yaw_rate": yaw_rate,
            "joint_speed_penalty": joint_speed_penalty,
            "angular_stability_penalty": angular_stability_penalty,
            "left_foot_z": left_foot_z,
            "right_foot_z": right_foot_z,
            "foot_height_diff": foot_height_diff,
            "one_foot_lift_reward": one_foot_lift_reward,
            "both_feet_high_penalty": both_feet_high_penalty,
            "foot_speed_penalty": foot_speed_penalty,
            "knee_reward": knee_reward,
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def _upright_from_quat(self, quat):
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        mat = mat.reshape(3, 3)
        return mat[2, 2]

    def render(self):
        if self.render_mode != "human":
            return

        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(
                self.model,
                self.data,
            )

        self.viewer.sync()
        time.sleep(self.model.opt.timestep * self.frame_skip)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None