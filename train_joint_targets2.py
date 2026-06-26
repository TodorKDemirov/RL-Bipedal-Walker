from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from gym_env_joint_targets import BipedEnv


BASE_DIR = Path(__file__).parent
XML_PATH = "assets/biped_3joint_legs.xml"


def make_env():
    env = BipedEnv(xml_path=str(XML_PATH))
    return Monitor(env)


env = DummyVecEnv([make_env])

env = VecNormalize.load("walk_joint_targets_stage_1_vecnormalize.pkl", env)
env.training = True
env.norm_reward = True

model = PPO.load(
    "walk_joint_targets_stage_1",
    env=env,
    device="cpu",
)

model.ent_coef = 0.01

model.learn(total_timesteps=1_000_000)

model.save("walk_joint_targets_stage_2")
env.save("walk_joint_targets_stage_2_vecnormalize.pkl")

env.close()