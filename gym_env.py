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

        self.prev_stance_width = 0.34
        self.prev_left_foot_z = 0.0
        self.prev_right_foot_z = 0.0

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

    def _foot_in_contact(self, foot_geom_name):
        foot_geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            foot_geom_name,
        )

        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 == foot_geom_id or contact.geom2 == foot_geom_id:
                return 1.0

        return 0.0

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

        self.prev_stance_width = 0.34
        self.prev_left_foot_z = 0.0
        self.prev_right_foot_z = 0.0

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

        self.data.qpos[7:] += self.np_random.normal(
            0.0,
            0.01,
            size=self.model.nq - 7,
        )

        self.data.qvel[:] = self.np_random.normal(
            0.0,
            0.01,
            size=self.model.nv,
        )

        mujoco.mj_forward(self.model, self.data)

        left_foot_y = self.data.body("left_foot").xpos[1]
        right_foot_y = self.data.body("right_foot").xpos[1]
        self.prev_stance_width = abs(left_foot_y - right_foot_y)

        self.prev_left_foot_z = self.data.body("left_foot").xpos[2]
        self.prev_right_foot_z = self.data.body("right_foot").xpos[2]

        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        self.data.ctrl[:] = action

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        torso_height = self.data.qpos[2]
        quat = self.data.qpos[3:7]
        upright = np.clip(self._upright_from_quat(quat), -1.0, 1.0)

        x_vel = self.data.qvel[0]
        y_vel = self.data.qvel[1]
        z_vel = self.data.qvel[2]

        # New: lateral root position. This is used only in reward,
        # not in observation shape, so old models can continue training.
        y_pos = self.data.qpos[1]

        height_target = 0.70
        height_error = abs(torso_height - height_target)

        alive_reward = 1.0

        # Conservative speed; straight walking is the goal now.
        target_vel = 0.18

        forward_target_reward = 2.0 * np.exp(
            -6.0 * abs(x_vel - target_vel)
        )

        progress_reward = 0.20 * x_vel

        upright_reward = 4.7 * upright
        height_reward = 2.0 * np.exp(-5.0 * height_error)

        # Stronger straight-line control.
        side_penalty = 1.0 * abs(y_vel)
        lateral_position_penalty = 0.8 * abs(y_pos)

        vertical_penalty = 0.35 * abs(z_vel)

        energy_penalty = 0.001 * np.sum(np.square(action))
        smooth_penalty = 0.0045 * np.sum(
            np.square(action - self.prev_action)
        )

        left_foot_y = self.data.body("left_foot").xpos[1]
        right_foot_y = self.data.body("right_foot").xpos[1]
        stance_width = abs(left_foot_y - right_foot_y)

        target_stance = 0.40
        stance_penalty = 2.0 * max(
            0.0,
            stance_width - target_stance,
        ) ** 2

        stance_change_penalty = 0.35 * abs(
            stance_width - self.prev_stance_width
        )

        left_foot_z = self.data.body("left_foot").xpos[2]
        right_foot_z = self.data.body("right_foot").xpos[2]

        foot_height_change_penalty = 0.35 * (
            abs(left_foot_z - self.prev_left_foot_z)
            + abs(right_foot_z - self.prev_right_foot_z)
        )

        left_contact = self._foot_in_contact("left_foot_geom")
        right_contact = self._foot_in_contact("right_foot_geom")
        contact_count = left_contact + right_contact

        single_contact_reward = 0.35 if contact_count == 1.0 else 0.0
        double_contact_reward = 0.25 if contact_count == 2.0 else 0.0

        if contact_count == 0.0:
            jump_penalty = 12.0 + 2.0 * abs(z_vel)
        else:
            jump_penalty = 0.0

        # Do not increase height in this stage.
        swing_clearance_reward = 0.0
        swing_clearance_target = 0.095

        if left_contact == 0.0 and right_contact == 1.0:
            swing_clearance_reward += 0.45 * np.exp(
                -28.0 * abs(left_foot_z - swing_clearance_target)
            )

        if right_contact == 0.0 and left_contact == 1.0:
            swing_clearance_reward += 0.45 * np.exp(
                -28.0 * abs(right_foot_z - swing_clearance_target)
            )

        drag_penalty = 0.0

        if left_contact == 0.0 and right_contact == 1.0 and left_foot_z < 0.055:
            drag_penalty += 1.2

        if right_contact == 0.0 and left_contact == 1.0 and right_foot_z < 0.055:
            drag_penalty += 1.2

        foot_height_diff = abs(left_foot_z - right_foot_z)
        step_reward = 0.20 * np.tanh(20.0 * foot_height_diff)

        left_foot_vel = self.data.body("left_foot").cvel[3:6]
        right_foot_vel = self.data.body("right_foot").cvel[3:6]

        foot_speed_penalty = 0.0005 * (
            np.sum(np.square(left_foot_vel)) +
            np.sum(np.square(right_foot_vel))
        )

        left_knee = self._get_joint("left_knee_joint")
        right_knee = self._get_joint("right_knee_joint")
        left_hip_pitch = self._get_joint("left_hip_pitch")
        right_hip_pitch = self._get_joint("right_hip_pitch")
        left_ankle_pitch = self._get_joint("left_ankle_pitch")
        right_ankle_pitch = self._get_joint("right_ankle_pitch")

        knee_reward = 0.12 * (
            np.exp(-5.0 * abs(left_knee - 0.55)) +
            np.exp(-5.0 * abs(right_knee - 0.55))
        )

        pose_penalty = (
            0.04 * abs(left_knee - 0.45)
            + 0.04 * abs(right_knee - 0.45)
            + 0.025 * abs(left_hip_pitch + 0.25)
            + 0.025 * abs(right_hip_pitch + 0.25)
            + 0.02 * abs(left_ankle_pitch + 0.20)
            + 0.02 * abs(right_ankle_pitch + 0.20)
        )

        reward = (
            alive_reward
            + upright_reward
            + height_reward
            + forward_target_reward
            + progress_reward
            + step_reward
            + knee_reward
            + single_contact_reward
            + double_contact_reward
            + swing_clearance_reward
            - side_penalty
            - lateral_position_penalty
            - vertical_penalty
            - energy_penalty
            - smooth_penalty
            - stance_penalty
            - stance_change_penalty
            - foot_height_change_penalty
            - pose_penalty
            - jump_penalty
            - drag_penalty
            - foot_speed_penalty
        )

        fallen = torso_height < 0.45 or upright < 0.60

        if fallen:
            reward -= 20.0

        terminated = fallen
        truncated = self.step_count >= self.max_steps

        self.prev_action = action.copy()

        self.prev_stance_width = stance_width
        self.prev_left_foot_z = left_foot_z
        self.prev_right_foot_z = right_foot_z

        info = {
            "torso_height": torso_height,
            "upright": upright,
            "x_vel": x_vel,
            "y_vel": y_vel,
            "y_pos": y_pos,
            "z_vel": z_vel,
            "target_vel": target_vel,
            "forward_target_reward": forward_target_reward,
            "progress_reward": progress_reward,
            "side_penalty": side_penalty,
            "lateral_position_penalty": lateral_position_penalty,
            "stance_width": stance_width,
            "stance_penalty": stance_penalty,
            "stance_change_penalty": stance_change_penalty,
            "left_foot_z": left_foot_z,
            "right_foot_z": right_foot_z,
            "foot_height_change_penalty": foot_height_change_penalty,
            "left_contact": left_contact,
            "right_contact": right_contact,
            "contact_count": contact_count,
            "single_contact_reward": single_contact_reward,
            "double_contact_reward": double_contact_reward,
            "jump_penalty": jump_penalty,
            "drag_penalty": drag_penalty,
            "step_reward": step_reward,
            "swing_clearance_reward": swing_clearance_reward,
            "foot_speed_penalty": foot_speed_penalty,
            "knee_reward": knee_reward,
            "pose_penalty": pose_penalty,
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