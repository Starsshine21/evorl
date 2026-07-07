from __future__ import annotations

import multiprocessing as mp
import os
import random
import signal
import time
from collections import deque
from dataclasses import dataclass
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
from queue import Empty

import numpy as np
import tyro
import yaml
from openpi_client import websocket_client_policy
from scipy.spatial.transform import Rotation as R

from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv
from lerobot.datasets.lerobot_dataset import LeRobotDataset


@dataclass
class Observation:
    obs: dict
    timestamp: int


@dataclass
class Action:
    action: np.ndarray
    timestamp: int


ActionChunk = Action


FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (23,), "names": None},
    "action": {"dtype": "float32", "shape": (22,), "names": None},
    "episode_success": {"dtype": "bool", "shape": (1,), "names": None},
    "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
}


def get_latest(q: mp.Queue):
    latest = None
    try:
        while True:
            latest = q.get_nowait()
    except Empty:
        pass
    return latest


def _set_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)


def _interp_rotvec_geodesic(rotvec0: np.ndarray, rotvec1: np.ndarray, t: float) -> np.ndarray:
    if t <= 0.0:
        return rotvec0.copy()
    if t >= 1.0:
        return rotvec1.copy()
    r0 = R.from_rotvec(rotvec0)
    r1 = R.from_rotvec(rotvec1)
    relative_rotvec = (r0.inv() * r1).as_rotvec()
    return (r0 * R.from_rotvec(relative_rotvec * t)).as_rotvec()


def _interp_single_arm_action(old_action: np.ndarray, new_action: np.ndarray, t: float) -> np.ndarray:
    interp_action = (1.0 - t) * old_action + t * new_action
    rotvec_slice = slice(3, 6)
    interp_action[rotvec_slice] = _interp_rotvec_geodesic(
        old_action[rotvec_slice], new_action[rotvec_slice], t
    ).astype(interp_action.dtype, copy=False)
    return interp_action


def inference_process(
    obs_queue: mp.Queue,
    action_queue: mp.Queue,
    stop_event: MpEvent,
    port: int,
    inferencing_event: MpEvent,
    seed: int,
    host: str,
):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _set_seed(seed)
    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
    while not stop_event.is_set():
        obs: Observation | None = get_latest(obs_queue)
        if obs is None:
            stop_event.wait(0.01)
            continue
        result = client.infer(obs.obs)
        action_chunk = result["actions"]
        timestamp_mode = os.environ.get("OPENPI_ACTION_CHUNK_TIMESTAMP_MODE", "obs_plus_1")
        if timestamp_mode == "obs_plus_1":
            chunk_timestamp = obs.timestamp + 1
        elif timestamp_mode == "zero":
            chunk_timestamp = 0
        else:
            chunk_timestamp = obs.timestamp
        action_queue.put(ActionChunk(action=action_chunk, timestamp=chunk_timestamp))
        inferencing_event.clear()


def receive_actions(action_queue: mp.Queue, actions_buffer: deque, now_timestamp: int):
    while actions_buffer and actions_buffer[0].timestamp < now_timestamp:
        actions_buffer.popleft()
    while True:
        try:
            action_chunk: ActionChunk = action_queue.get_nowait()
            action_chunk_timestamp_range = (
                action_chunk.timestamp,
                action_chunk.timestamp + action_chunk.action.shape[0],
            )
            if action_chunk_timestamp_range[1] <= now_timestamp:
                continue
            effective_start = max(action_chunk_timestamp_range[0], now_timestamp)
            action = action_chunk.action[
                (effective_start - action_chunk.timestamp) : (
                    action_chunk_timestamp_range[1] - action_chunk.timestamp
                )
            ]
            action_chunk_timestamp_range = (effective_start, action_chunk_timestamp_range[1])
            if not actions_buffer:
                for ts in range(action_chunk_timestamp_range[0], action_chunk_timestamp_range[1]):
                    action_idx = ts - action_chunk_timestamp_range[0]
                    actions_buffer.append(Action(action=action[action_idx], timestamp=ts))
                continue
            buffer_timestamp_range = (actions_buffer[0].timestamp, actions_buffer[-1].timestamp + 1)
            overlap_timestamp_range = (
                max(buffer_timestamp_range[0], action_chunk_timestamp_range[0]),
                min(buffer_timestamp_range[1], action_chunk_timestamp_range[1]),
            )
            if overlap_timestamp_range[0] < overlap_timestamp_range[1]:
                actions_buffer = deque([a for a in actions_buffer if a.timestamp < overlap_timestamp_range[0]])
                for ts in range(overlap_timestamp_range[0], overlap_timestamp_range[1]):
                    old_action = actions_buffer[-1].action if actions_buffer else action[ts - action_chunk_timestamp_range[0]]
                    new_action = action[ts - action_chunk_timestamp_range[0]]
                    alpha = (ts - overlap_timestamp_range[0] + 1) / (overlap_timestamp_range[1] - overlap_timestamp_range[0] + 1)
                    actions_buffer.append(Action(action=_interp_single_arm_action(old_action, new_action, alpha), timestamp=ts))
            non_overlap_timestamp_range = (max(buffer_timestamp_range[1], action_chunk_timestamp_range[0]), action_chunk_timestamp_range[1])
            for ts in range(non_overlap_timestamp_range[0], non_overlap_timestamp_range[1]):
                action_idx = ts - action_chunk_timestamp_range[0]
                actions_buffer.append(Action(action=action[action_idx], timestamp=ts))
        except Empty:
            break
    return actions_buffer


def main(
    config: Path,
    dataset_repo_id: str = "local/click_mouse_value_train",
    dataset_root: Path = Path("/home/yangrongzheng/Evo-RL/outputs/click_mouse_lerobot"),
    seed: int = 0,
    port: int = 8005,
    host: str = "127.0.0.1",
    episodes: int = 200,
    replan_ratio: float = 0.8,
):
    for proxy_var in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
        "no_proxy",
        "NO_PROXY",
    ):
        os.environ.pop(proxy_var, None)
    os.environ.setdefault("MUJOCO_GL", "egl")
    with open(config, "r") as f:
        cfg = yaml.safe_load(f)

    env = DexJoCoOpenPIEnv(
        env_name=cfg["env_name"],
        camera_mapping=cfg["camera_mapping"],
        seed=seed,
        rand_full=False,
        randomize_dynamics=False,
        dual_arm=False,
        prompt=cfg["prompt"],
        render_mode="none",
        pad_state_dim46=False,
        password=cfg.get("password", None),
    )
    env.start()

    if dataset_root.exists():
        raise FileExistsError(f"Dataset root already exists: {dataset_root}")
    dataset = LeRobotDataset.create(
        repo_id=dataset_repo_id,
        root=dataset_root,
        fps=30,
        features=FEATURES,
        robot_type="dexjoco_click_mouse",
        use_videos=False,
    )

    obs_queue = mp.Queue()
    action_queue = mp.Queue()
    stop_event = mp.Event()
    inferencing_event = mp.Event()
    inference_proc = mp.Process(
        target=inference_process,
        args=(obs_queue, action_queue, stop_event, port, inferencing_event, seed, host),
    )
    inference_proc.start()

    num_success = 0
    try:
        for ep in range(episodes):
            print(f"Episode {ep + 1}/{episodes}")
            env.reset()
            timestamp = 0
            actions_buffer = deque()
            episode_frames = []

            for _ in range(30):
                env.step(
                    action=np.array([
                        -4.4294e-01, 1.3729e-06, 1.5170e00,
                        -3.14156462e00, -6.91584035e-05, -1.40317984e-03,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0.263, 0, 0, 0
                    ])
                )

            inferencing_event.set()
            obs_queue.put(Observation(env.get_obs(), timestamp - 1))
            in_stay_state = False

            while True:
                actions_buffer = receive_actions(action_queue, actions_buffer, timestamp)
                current_state = env.get_obs()["state"].astype(np.float32)
                if actions_buffer:
                    assert actions_buffer[0].timestamp == timestamp
                    action = actions_buffer.popleft().action.astype(np.float32)
                    env.step(action)
                    in_stay_state = False
                else:
                    env.stay(continue_stay=in_stay_state)
                    in_stay_state = True
                    action = np.zeros((22,), dtype=np.float32)

                    timestamp += 1
                    reward = np.array([1.0 if env.is_success else 0.0], dtype=np.float32)
                    done = np.array([env.is_done], dtype=bool)
                    frame = {
                        "observation.state": current_state,
                        "action": action,
                        "task": cfg["prompt"],
                        "episode_success": np.array([False], dtype=bool),
                        "next.reward": reward,
                        "next.done": done,
                    }
                    episode_frames.append(frame)

                    if obs_queue.empty() and not inferencing_event.is_set():
                        inferencing_event.set()
                        obs_queue.put(Observation(env.get_obs(), timestamp - 1))

                    if env.is_done:
                        success = env.is_success
                        if success:
                            num_success += 1
                        for f in episode_frames:
                            f["episode_success"] = np.array([success], dtype=bool)
                            dataset.add_frame(f)
                        dataset.save_episode(extra_episode_metadata={"episode_success": [success]})
                        print("Success!" if success else "Failed")
                        break
                    continue

                timestamp += 1
                reward = np.array([1.0 if env.is_success else 0.0], dtype=np.float32)
                done = np.array([env.is_done], dtype=bool)
                frame = {
                    "observation.state": current_state,
                    "action": action,
                    "task": cfg["prompt"],
                    "episode_success": np.array([False], dtype=bool),
                    "next.reward": reward,
                    "next.done": done,
                }
                episode_frames.append(frame)

                should_send_obs = (
                    len(actions_buffer) < replan_ratio * 30
                    and obs_queue.empty()
                    and not inferencing_event.is_set()
                    and action_queue.empty()
                )
                if should_send_obs:
                    inferencing_event.set()
                    obs_queue.put(Observation(env.get_obs(), timestamp - 1))

                if env.is_done:
                    success = env.is_success
                    if success:
                        num_success += 1
                    for f in episode_frames:
                        f["episode_success"] = np.array([success], dtype=bool)
                        dataset.add_frame(f)
                    dataset.save_episode(extra_episode_metadata={"episode_success": [success]})
                    print("Success!" if success else "Failed")
                    break

        dataset.finalize()
        (dataset_root / f"success_rate_{num_success}_{episodes}.txt").touch()
        print(f"Success rate: {num_success}/{episodes} ({100 * num_success / episodes:.1f}%)")
    finally:
        stop_event.set()
        inference_proc.join(timeout=2)
        if inference_proc.is_alive():
            inference_proc.terminate()
            inference_proc.join(timeout=2)
        obs_queue.cancel_join_thread()
        obs_queue.close()
        action_queue.cancel_join_thread()
        action_queue.close()
        env.close()


if __name__ == "__main__":
    tyro.cli(main)
