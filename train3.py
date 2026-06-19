from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from gym_env import BipedEnv


BASE_DIR = Path(__file__).parent
XML_PATH = "assets/biped_3joint_legs.xml"


def make_env():
    return Monitor(BipedEnv(xml_path=str(XML_PATH)))


env = DummyVecEnv([make_env])

env = VecNormalize.load("walk_stage_2c_vecnormalize.pkl", env)

env.training = True
env.norm_reward = True

model = PPO.load("walk_stage_2c", env=env)

model.ent_coef = 0.003

model.learn(total_timesteps=2_000_000)

model.save("walk_stage_3f")
env.save("walk_stage_3f_vecnormalize.pkl")

env.close()