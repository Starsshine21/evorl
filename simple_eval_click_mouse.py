#!/usr/bin/env python3
"""Simple evaluation script for click_mouse task."""
import sys
sys.path.insert(0, "/home/yangrongzheng/Evo-RL/src")
sys.path.insert(0, "/home/yangrongzheng/Evo-RL/dexjoco/dexjoco")
sys.path.insert(0, "/home/yangrongzheng/Evo-RL/dexjoco/openpi/packages/openpi-client/src")

import time
import numpy as np
import tyro
import yaml
from openpi_client import websocket_client_policy

from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv


def main(
    config: str = "/home/yangrongzheng/Evo-RL/dexjoco/configs/rand_obj/click_mouse.yaml",
    port: int = 8005,
    host: str = "127.0.0.1",
    episodes: int = 20,
    seed: int = 0,
):
    with open(config) as f:
        cfg = yaml.safe_load(f)

    env_name = cfg["env_name"]
    camera_mapping = cfg["camera_mapping"]
    prompt = cfg.get("prompt", "click_mouse")
    rand_full = cfg.get("rand_full", False)
    randomize_dynamics = cfg.get("randomize_dynamics", False)
    dual_arm = cfg.get("dual_arm", False)
    render_mode = "none"

    print(f"Connecting to {host}:{port}...", flush=True)
    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
    print(f"Connected!", flush=True)

    print(f"Creating env: {env_name}...", flush=True)
    env = DexJoCoOpenPIEnv(
        env_name=env_name,
        camera_mapping=camera_mapping,
        seed=seed,
        rand_full=rand_full,
        randomize_dynamics=randomize_dynamics,
        dual_arm=dual_arm,
        prompt=prompt,
        render_mode=render_mode,
    )
    print(f"Env created!", flush=True)
    env.start()

    num_success = 0
    for ep in range(episodes):
        print(f"Episode {ep+1}/{episodes}...", flush=True)
        env.reset()
        done = False
        step = 0
        while not done:
            obs = env.get_obs()
            action = client.infer(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
            if step > 500:
                break

        success = env.is_success
        if success:
            num_success += 1
            print(f"  SUCCESS (steps: {step})", flush=True)
        else:
            print(f"  FAILED (steps: {step})", flush=True)

    print(f"\nFinal: {num_success}/{episodes} = {num_success/episodes*100:.1f}%", flush=True)
    env.close()


if __name__ == "__main__":
    tyro.cli(main)
