"""
play.py — visualizador do modelo Mario treinado com PPO

Replica EXATAMENTE a estrutura de make_env() do treino (mario_ia.py):
  gym_super_mario_bros → env.env → JoypadSpace(SIMPLE_MOVEMENT)
  → MarioGymnasiumWrapper → TimeLimit → ResizeObservation → GrayscaleObservation
  → DummyVecEnv → VecFrameStack(n_stack=4)

Diferença: adiciona FrameCaptureWrapper para mandar frames raw para a GUI
sem interferir no pipeline de observação do modelo.
"""
import threading
import queue
import traceback
import warnings
import time

warnings.filterwarnings("ignore")

import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

import gymnasium as gym
from gymnasium.spaces import Box, Discrete
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation, TimeLimit

import numpy as np
import pygame

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack


# ---------------------------------------------------------------------------
# Comunicação thread-safe: model thread → GUI thread
# ---------------------------------------------------------------------------
frame_queue = queue.Queue(maxsize=4)
stop_event  = threading.Event()
model_error = [None]


def _push_frame(frame):
    if frame is None:
        return
    if frame_queue.full():
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass
    try:
        frame_queue.put_nowait(frame)
    except queue.Full:
        pass


# ---------------------------------------------------------------------------
# Cópia exata do MarioGymnasiumWrapper do treino
# ---------------------------------------------------------------------------
class MarioGymnasiumWrapper(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env):
        super().__init__()
        # NÃO usa .unwrapped — mantém JoypadSpace ativo (7 ações)
        self._env = env
        # Referência ao NESEnv base só para capturar .screen
        self._nes = env
        while hasattr(self._nes, 'env'):
            self._nes = self._nes.env

        self.observation_space = Box(
            low=0, high=255,
            shape=self._env.observation_space.shape,
            dtype=np.uint8
        )
        self.action_space = Discrete(self._env.action_space.n)  # 7

    def reset(self, *, seed=None, options=None):
        obs = self._env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        _push_frame(self._get_raw_frame())
        return obs, {}

    def step(self, action):
        obs, reward, done, info = self._env.step(action)
        _push_frame(self._get_raw_frame())
        return obs, reward, bool(done), False, info

    def _get_raw_frame(self):
        try:
            return self._nes.screen.copy()
        except Exception:
            return None

    def render(self):
        return self._get_raw_frame()

    def close(self):
        return self._env.close()


# ---------------------------------------------------------------------------
# Factory — sem JoypadSpace (modelo usa action space bruto do NES, 256 ações)
# ---------------------------------------------------------------------------
def make_env():
    env = gym_super_mario_bros.make('SuperMarioBros-v0')
    if hasattr(env, 'env'):
        env = env.env
    env = JoypadSpace(env, SIMPLE_MOVEMENT)   # 7 ações — igual ao treino
    env = MarioGymnasiumWrapper(env)
    env = TimeLimit(env, max_episode_steps=9999)
    env = ResizeObservation(env, shape=(84, 84))
    env = GrayscaleObservation(env, keep_dim=True)
    return env


# ---------------------------------------------------------------------------
# Loop do modelo (thread separada)
# ---------------------------------------------------------------------------
def model_loop():
    try:
        env = DummyVecEnv([make_env])
        env = VecFrameStack(env, n_stack=4, channels_order='last')

        print("Carregando modelo 'mario_model_arch'...")
        model = PPO.load("best_model/best_model")
        print(f"Action space: {model.action_space}")

        obs = env.reset()
        print("Modelo rodando!")

        while not stop_event.is_set():
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            if done.any():
                obs = env.reset()
            time.sleep(0.03)

        env.close()
        print("Thread do modelo encerrada.")

    except Exception:
        model_error[0] = traceback.format_exc()
        print(f"\n[ERRO NA THREAD DO MODELO]\n{model_error[0]}")


# ---------------------------------------------------------------------------
# GUI principal (thread principal)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pygame.init()
    SCALE  = 3
    W, H   = 256 * SCALE, 240 * SCALE
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Mario IA")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("monospace", 20)

    t = threading.Thread(target=model_loop, daemon=True)
    t.start()

    print("GUI iniciada. Pressione Q para sair.")

    last_surf = None
    running   = True

    while running:
        if model_error[0] is not None:
            print("[GUI] Modelo crashou — encerrando.")
            running = False
            break

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                running = False

        latest_frame = None
        while True:
            try:
                latest_frame = frame_queue.get_nowait()
            except queue.Empty:
                break

        if latest_frame is not None:
            surf = pygame.surfarray.make_surface(
                latest_frame.swapaxes(0, 1)   # (H,W,3) → (W,H,3)
            )
            last_surf = pygame.transform.scale(surf, (W, H))

        if last_surf is not None:
            screen.blit(last_surf, (0, 0))
        else:
            screen.fill((0, 0, 0))
            label = font.render("Carregando modelo...", True, (255, 255, 255))
            screen.blit(label, (W // 2 - label.get_width() // 2, H // 2))

        pygame.display.flip()
        clock.tick(60)

    stop_event.set()
    t.join(timeout=5)
    pygame.quit()
