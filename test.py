from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from gym_env import BipedEnv


BASE_DIR = Path(__file__).parent
XML_PATH = "assets/biped_3joint_legs.xml"


def make_env():
    return BipedEnv(
        xml_path=str(XML_PATH),
        render_mode="human",
    )

env = DummyVecEnv([make_env])

env = VecNormalize.load("walk_stage_7c_new_vecnormalize.pkl", env)
env.training = False
env.norm_reward = False

model = PPO.load("walk_stage_7c_new", env=env)

obs = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)

    obs, reward, done, info = env.step(action)

    env.envs[0].render()

    if done[0]:
        obs = env.reset()