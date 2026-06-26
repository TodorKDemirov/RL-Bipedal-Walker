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

        self.joint_names = [
            "left_hip_yaw",
            "left_hip_roll",
            "left_hip_pitch",
            "left_knee_joint",
            "left_ankle_roll",
            "left_ankle_pitch",
            "right_hip_yaw",
            "right_hip_roll",
            "right_hip_pitch",
            "right_knee_joint",
            "right_ankle_roll",
            "right_ankle_pitch",
        ]

        self.base_pose = np.array([
            0.0, 0.0, -0.25, 0.45, 0.0, -0.20,
            0.0, 0.0, -0.25, 0.45, 0.0, -0.20,
        ], dtype=np.float32)

        self.joint_qpos_addr = []
        self.joint_qvel_addr = []

        for name in self.joint_names:
            joint_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            self.joint_qpos_addr.append(self.model.jnt_qposadr[joint_id])
            self.joint_qvel_addr.append(self.model.jnt_dofadr[joint_id])

        self.joint_qpos_addr = np.array(self.joint_qpos_addr)
        self.joint_qvel_addr = np.array(self.joint_qvel_addr)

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

        # PD controller settings
        self.kp = np.array([
            45, 55, 75, 75, 35, 40,
            45, 55, 75, 75, 35, 40,
        ], dtype=np.float32)

        self.kd = np.array([
            2.5, 3.0, 4.0, 4.0, 2.0, 2.5,
            2.5, 3.0, 4.0, 4.0, 2.0, 2.5,
        ], dtype=np.float32)

        # MuJoCo actuator gear values
        self.gear = np.array([
            35, 45, 60, 60, 35, 40,
            35, 45, 60, 60, 35, 40,
        ], dtype=np.float32)

        # Stage 2 change:
        # hip pitch and knees get larger target range for longer steps.
        self.action_scale = np.array([
            0.25, 0.25, 0.60, 0.60, 0.25, 0.25,
            0.25, 0.25, 0.60, 0.60, 0.25, 0.25,
        ], dtype=np.float32)

    def _set_joint(self, name, value):
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        qpos_id = self.model.jnt_qposadr[joint_id]
        self.data.qpos[qpos_id] = value

    def _get_joint_positions(self):
        return self.data.qpos[self.joint_qpos_addr].copy()

    def _get_joint_velocities(self):
        return self.data.qvel[self.joint_qvel_addr].copy()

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

        for name, value in zip(self.joint_names, self.base_pose):
            self._set_joint(name, float(value))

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

        return self._get_obs(), {}

    def _apply_pd_action(self, action):
        current_q = self._get_joint_positions()
        current_dq = self._get_joint_velocities()

        target_q = self.base_pose + self.action_scale * action

        torque = self.kp * (target_q - current_q) - self.kd * current_dq

        # MuJoCo motor ctrl is multiplied by gear internally:
        # actual torque ~= ctrl * gear
        ctrl = torque / self.gear

        self.data.ctrl[:] = np.clip(ctrl, -1.0, 1.0)

        return target_q, torque

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        target_q, torque = self._apply_pd_action(action)

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        torso_height = self.data.qpos[2]
        quat = self.data.qpos[3:7]
        upright = np.clip(self._upright_from_quat(quat), -1.0, 1.0)

        x_vel = self.data.qvel[0]
        y_vel = self.data.qvel[1]
        z_vel = self.data.qvel[2]

        y_pos = self.data.qpos[1]

        height_target = 0.70
        height_error = abs(torso_height - height_target)

        alive_reward = 1.0

        # Stage 2 change:
        # higher target walking speed.
        target_vel = 0.28

        forward_target_reward = 2.0 * np.exp(
            -6.0 * abs(x_vel - target_vel)
        )

        # Stage 2 change:
        # stronger progress reward.
        progress_reward = 0.45 * x_vel

        upright_reward = 4.7 * upright
        height_reward = 2.0 * np.exp(-5.0 * height_error)

        side_penalty = 1.0 * abs(y_vel)
        lateral_position_penalty = 0.8 * abs(y_pos)
        vertical_penalty = 0.35 * abs(z_vel)

        action_penalty = 0.01 * np.sum(np.square(action))
        smooth_penalty = 0.02 * np.sum(np.square(action - self.prev_action))
        torque_penalty = 0.0001 * np.sum(np.square(torque))

        left_foot_y = self.data.body("left_foot").xpos[1]
        right_foot_y = self.data.body("right_foot").xpos[1]
        stance_width = abs(left_foot_y - right_foot_y)

        target_stance = 0.40
        stance_penalty = 2.0 * max(
            0.0,
            stance_width - target_stance,
        ) ** 2

        left_foot_z = self.data.body("left_foot").xpos[2]
        right_foot_z = self.data.body("right_foot").xpos[2]

        left_contact = self._foot_in_contact("left_foot_geom")
        right_contact = self._foot_in_contact("right_foot_geom")
        contact_count = left_contact + right_contact

        single_contact_reward = 0.30 if contact_count == 1.0 else 0.0
        double_contact_reward = 0.20 if contact_count == 2.0 else 0.0

        if contact_count == 0.0:
            jump_penalty = 12.0 + 2.0 * abs(z_vel)
        else:
            jump_penalty = 0.0

        swing_clearance_reward = 0.0
        swing_clearance_target = 0.095

        if left_contact == 0.0 and right_contact == 1.0:
            swing_clearance_reward += 0.40 * np.exp(
                -28.0 * abs(left_foot_z - swing_clearance_target)
            )

        if right_contact == 0.0 and left_contact == 1.0:
            swing_clearance_reward += 0.40 * np.exp(
                -28.0 * abs(right_foot_z - swing_clearance_target)
            )

        drag_penalty = 0.0

        if left_contact == 0.0 and right_contact == 1.0 and left_foot_z < 0.055:
            drag_penalty += 1.2

        if right_contact == 0.0 and left_contact == 1.0 and right_foot_z < 0.055:
            drag_penalty += 1.2

        foot_height_diff = abs(left_foot_z - right_foot_z)

        # Stage 2 change:
        # stronger reward for actual stepping / foot separation.
        step_reward = 0.40 * np.tanh(20.0 * foot_height_diff)

        # Stage 2 new:
        # reward front-back separation of the feet.
        left_forward = self.data.body("left_foot").xpos[0]
        right_forward = self.data.body("right_foot").xpos[0]
        step_length = abs(left_forward - right_forward)

        alternating_reward = 0.35 * np.tanh(6.0 * step_length)

        current_q = self._get_joint_positions()

        # Stage 2 change:
        # weaker target tracking penalty, more freedom to walk.
        target_tracking_penalty = 0.02 * np.mean(
            np.square(current_q - target_q)
        )

        left_knee = current_q[self.joint_names.index("left_knee_joint")]
        right_knee = current_q[self.joint_names.index("right_knee_joint")]
        left_hip_pitch = current_q[self.joint_names.index("left_hip_pitch")]
        right_hip_pitch = current_q[self.joint_names.index("right_hip_pitch")]
        left_ankle_pitch = current_q[self.joint_names.index("left_ankle_pitch")]
        right_ankle_pitch = current_q[self.joint_names.index("right_ankle_pitch")]

        knee_reward = 0.10 * (
            np.exp(-5.0 * abs(left_knee - 0.55)) +
            np.exp(-5.0 * abs(right_knee - 0.55))
        )

        # Stage 2 change:
        # weaker pose penalty, so it does not only return to reset pose.
        pose_penalty = (
            0.015 * abs(left_knee - 0.45)
            + 0.015 * abs(right_knee - 0.45)
            + 0.010 * abs(left_hip_pitch + 0.25)
            + 0.010 * abs(right_hip_pitch + 0.25)
            + 0.008 * abs(left_ankle_pitch + 0.20)
            + 0.008 * abs(right_ankle_pitch + 0.20)
        )

        reward = (
            alive_reward
            + upright_reward
            + height_reward
            + forward_target_reward
            + progress_reward
            + step_reward
            + alternating_reward
            + knee_reward
            + single_contact_reward
            + double_contact_reward
            + swing_clearance_reward
            - side_penalty
            - lateral_position_penalty
            - vertical_penalty
            - stance_penalty
            - action_penalty
            - smooth_penalty
            - torque_penalty
            - target_tracking_penalty
            - pose_penalty
            - jump_penalty
            - drag_penalty
        )

        fallen = torso_height < 0.45 or upright < 0.60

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
            "y_pos": y_pos,
            "z_vel": z_vel,
            "target_vel": target_vel,
            "stance_width": stance_width,
            "left_contact": left_contact,
            "right_contact": right_contact,
            "contact_count": contact_count,
            "jump_penalty": jump_penalty,
            "drag_penalty": drag_penalty,
            "step_reward": step_reward,
            "alternating_reward": alternating_reward,
            "step_length": step_length,
            "swing_clearance_reward": swing_clearance_reward,
            "target_tracking_penalty": target_tracking_penalty,
            "torque_penalty": torque_penalty,
            "pose_penalty": pose_penalty,
        }

        return self._get_obs(), float(reward), terminated, truncated, info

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