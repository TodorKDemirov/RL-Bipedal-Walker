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

env = VecNormalize(
    env,
    norm_obs=True,
    norm_reward=True,
    clip_obs=10.0,
)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=128,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.02,
    vf_coef=0.5,
    max_grad_norm=0.5,
    tensorboard_log="./ppo_joint_targets_tensorboard/",
)

model.learn(total_timesteps=500_000)

model.save("walk_joint_targets_stage_1")
env.save("walk_joint_targets_stage_1_vecnormalize.pkl")

env.close()