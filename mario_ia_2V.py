import warnings
warnings.filterwarnings("ignore")

import multiprocessing
import os

import gymnasium as gym
from gymnasium.spaces import Box, Discrete
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation, TimeLimit

import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
    BaseCallback,
)

REWARD_WEIGHTS = dict(
    x_progress = 0.75,
    death_penalty = -100.0,
    stagnation_per_step = 0.05,
    stagnation_grace = 30,        
    stagnation_cap = 50,   
    flag_bonus = 25.0,
    score_scale = 100.0,
    idle_start_penalty = 0.05,
)


class MarioGymnasiumWrapper(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env):
        super().__init__()
        self._env = env
        self.observation_space = Box(
            low=0, high=255,
            shape=self._env.observation_space.shape,
            dtype=np.uint8,
        )
        self.action_space = Discrete(self._env.action_space.n)
        self.max_x_reached = 0
        self._reset_state()

    def _reset_state(self):
        self.last_x = 0
        self.stagnant_steps = 0
        self.last_life = 3
        self.last_score = 0
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        obs = self._env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        self._reset_state()
        return obs, {}

    def step(self, action):
        obs, _base_reward, done, info = self._env.step(action)

        self.step_count += 1
        reward = 0.0
        W = REWARD_WEIGHTS

        current_x    = info.get('x_pos', 0)
        current_life = info.get('life', 3)
        current_score = info.get('score', 0)
        flag_get     = info.get('flag_get', False)

        died = current_life < self.last_life
        if died:
            reward += W['death_penalty']
            self.last_life = current_life
            self.last_x = current_x
            self.stagnant_steps = 0
            return obs, float(reward), bool(done), False, info
        
        if current_x > self.max_x_reached:
            reward += (current_x - self.max_x_reached) * 0.3
            self.max_x_reached = current_x

        if flag_get:
            reward += W['flag_bonus']

        delta_x = current_x - self.last_x
        if delta_x > 0:
            reward += delta_x * W['x_progress']
            self.stagnant_steps = 0
        else:
            self.stagnant_steps += 1

        self.last_x = current_x

        if self.stagnant_steps > W['stagnation_grace']:
            excess = self.stagnant_steps - W['stagnation_grace']
            reward -= W['stagnation_per_step'] * min(excess, W['stagnation_cap'])

        delta_score = current_score - self.last_score
        if delta_score > 0:
            reward += delta_score / W['score_scale']
        self.last_score = current_score

        if self.step_count < 50 and delta_x <= 0:
            reward -= W['idle_start_penalty']

        self.last_life = current_life
        return obs, float(reward), bool(done), False, info

    def render(self):
        return self._env.render()

    def close(self):
        return self._env.close()


# ---------------------------------------------------------------------------
class RewardStatsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._ep_rewards = []
        self._ep_x_positions = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
            if "x_pos" in info:
                self._ep_x_positions.append(info["x_pos"])

        if len(self._ep_rewards) >= 10:
            self.logger.record("custom/ep_rew_mean", np.mean(self._ep_rewards))
            self._ep_rewards = []
        if len(self._ep_x_positions) >= 100:
            self.logger.record("custom/x_pos_mean", np.mean(self._ep_x_positions))
            self._ep_x_positions = []
        return True

# ---------------------------------------------------------------------------
def make_env(rank: int = 0):
    def _init():
        env = gym_super_mario_bros.make("SuperMarioBros-v0")

        if hasattr(env, "env"):
            env = env.env

        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        env = MarioGymnasiumWrapper(env)
        env = TimeLimit(env, max_episode_steps=9999)
        env = ResizeObservation(env, shape=(84, 84))
        env = GrayscaleObservation(env, keep_dim=True)
        return env

    return _init

# ---------------------------------------------------------------------------
def train():
    num_cpu = multiprocessing.cpu_count()
    print(f"Usando {num_cpu} processos paralelos.")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    env = SubprocVecEnv([make_env(i) for i in range(num_cpu)])
    env = VecFrameStack(env, n_stack=4, channels_order="last")
    #env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    eval_env = SubprocVecEnv([make_env(0)])
    eval_env = VecFrameStack(eval_env, n_stack=4, channels_order="last")
    #eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False, training=False)

    checkpoint_path = "mario_model_v2.zip"

    if os.path.exists(checkpoint_path):
        print(f"Carregando modelo existente: {checkpoint_path}")
        model = PPO.load(checkpoint_path, env=env, device="cuda")
    else:
        print("Criando novo modelo...")
        model = PPO(
            "CnnPolicy",
            env,
            verbose=1,
            device="cuda",
            learning_rate=2.5e-4,
            n_steps=1024,
            batch_size=256,
            n_epochs=4,  
            gamma=0.99,    
            gae_lambda=0.95,
            clip_range=0.2,   
            ent_coef=0.01,    
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=0.02,

            tensorboard_log="./mario_tensorboard/",
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=100_000 // num_cpu,
        save_path="./checkpoints/",
        name_prefix="mario_v2_ckpt",
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="./best_model/",
        log_path="./logs/",
        eval_freq=200_000 // num_cpu,
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )

    reward_cb = RewardStatsCallback()

    callbacks = CallbackList([checkpoint_cb, eval_cb, reward_cb])

    TOTAL_STEPS = 30_000_000
    print(f"Iniciando treino: {TOTAL_STEPS:,} steps...")

    model.learn(
        total_timesteps=TOTAL_STEPS,
        callback=callbacks,
        reset_num_timesteps=True,
        tb_log_name="ppo_mario_v2",
    )

    model.save("mario_model_v2")
    print("\nTreino finalizado! Modelo salvo como 'mario_model_v2.zip'")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    train()
