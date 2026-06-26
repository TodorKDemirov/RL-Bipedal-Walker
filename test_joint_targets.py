from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from gym_env_joint_targets import BipedEnv


BASE_DIR = Path(__file__).parent
XML_PATH = "assets/biped_3joint_legs.xml"

MODEL_PATH = "walk_joint_targets_stage_2"
VEC_PATH = "walk_joint_targets_stage_2_vecnormalize.pkl"


def make_env():
    return BipedEnv(
        xml_path=str(XML_PATH),
        render_mode="human",
    )


env = DummyVecEnv([make_env])

env = VecNormalize.load(VEC_PATH, env)
env.training = False
env.norm_reward = False

model = PPO.load(MODEL_PATH, env=env, device="cpu")

obs = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)

    env.envs[0].render()

    if done[0]:
        obs = env.reset()