from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import datasets
import numpy as np
import pandas as pd
import tyro

from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION
from lerobot.datasets.compute_stats import get_feature_stats
from lerobot.datasets.utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_EPISODES_PATH,
    create_empty_dataset_info,
    flatten_dict,
    get_hf_features_from_features,
    to_parquet_with_hf_images,
    write_episodes,
    write_info,
    write_stats,
    write_tasks,
)

BASE_FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (23,), "names": None},
    "action": {"dtype": "float32", "shape": (22,), "names": None},
    "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
}
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}


def _image_feature(shape: tuple[int, ...]) -> dict:
    if len(shape) != 3:
        raise ValueError(f"Expected image shape rank 3 [H,W,C], got {shape}")
    return {
        "dtype": "image",
        "shape": tuple(int(x) for x in shape),
        "names": ["height", "width", "channel"],
    }


@dataclass
class Args:
    raw_root: Path
    dataset_root: Path
    dataset_repo_id: str = "local/click_mouse_value_train"
    fps: int = 30
    robot_type: str = "dexjoco_click_mouse"


def main(args: Args):
    raw_root = args.raw_root
    dataset_root = args.dataset_root

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root not found: {raw_root}")
    if dataset_root.exists():
        raise FileExistsError(f"Dataset root already exists: {dataset_root}")

    all_episode_files = sorted(raw_root.glob("episode_*.npz"))
    if not all_episode_files:
        raise FileNotFoundError(f"No episode_*.npz found in: {raw_root}")

    episode_files = []
    for episode_file in all_episode_files:
        try:
            with np.load(episode_file, allow_pickle=True) as probe:
                _ = probe.files
            episode_files.append(episode_file)
        except (BadZipFile, ValueError, OSError) as exc:
            print(f"Skip corrupted episode file: {episode_file.name} ({exc})")

    if not episode_files:
        raise FileNotFoundError(f"No valid episode_*.npz found in: {raw_root}")

    with np.load(episode_files[0], allow_pickle=True) as first:
        if "observation_images_base" not in first or "observation_images_wrist" not in first:
            raise KeyError(
                "Raw episodes do not contain image keys observation_images_base and "
                "observation_images_wrist. Recollect image-capable raw data before converting to pistar06 dataset."
            )
        base_images0 = np.asarray(first["observation_images_base"], dtype=np.uint8)
        wrist_images0 = np.asarray(first["observation_images_wrist"], dtype=np.uint8)
        if base_images0.ndim != 4 or wrist_images0.ndim != 4:
            raise ValueError(
                "Expected raw image arrays with shape [T,H,W,C]; got "
                f"base={base_images0.shape}, wrist={wrist_images0.shape}"
            )

    features = {
        **BASE_FEATURES,
        **DEFAULT_FEATURES,
        "observation.images.ego_right": _image_feature(tuple(base_images0.shape[1:])),
        "observation.images.wrist": _image_feature(tuple(wrist_images0.shape[1:])),
    }
    hf_features = get_hf_features_from_features(features)

    dataset_root.mkdir(parents=True, exist_ok=False)

    info = create_empty_dataset_info(
        CODEBASE_VERSION,
        args.fps,
        features,
        use_videos=False,
        robot_type=args.robot_type,
    )

    all_rows: dict[str, list] = {k: [] for k in features.keys()}
    task_to_index: dict[str, int] = {}
    episodes_rows: list[dict] = []
    dataset_cursor = 0
    global_index = 0
    num_success = 0

    for episode_index, episode_file in enumerate(episode_files):
        with np.load(episode_file, allow_pickle=True) as data:
            states = np.asarray(data["observation_state"], dtype=np.float32)
            base_images = np.asarray(data["observation_images_base"], dtype=np.uint8)
            wrist_images = np.asarray(data["observation_images_wrist"], dtype=np.uint8)
            actions = np.asarray(data["action"], dtype=np.float32)
            rewards = np.asarray(data["reward"], dtype=np.float32)
            dones = np.asarray(data["done"], dtype=bool)
            success = bool(np.asarray(data["episode_success"]).reshape(-1)[0])
            task = str(np.asarray(data["task"]).reshape(-1)[0])

        if not (len(states) == len(base_images) == len(wrist_images) == len(actions) == len(rewards) == len(dones)):
            raise ValueError(
                f"Length mismatch in {episode_file.name}: "
                f"states={len(states)}, base_images={len(base_images)}, wrist_images={len(wrist_images)}, "
                f"actions={len(actions)}, rewards={len(rewards)}, dones={len(dones)}"
            )

        if task not in task_to_index:
            task_to_index[task] = len(task_to_index)
        task_index = task_to_index[task]
        if success:
            num_success += 1

        print(f"Episode {episode_index + 1}/{len(episode_files)}: {episode_file.name} -> {'Success' if success else 'Failed'}")

        for frame_idx, (state, base_image, wrist_image, action, reward, done) in enumerate(
            zip(states, base_images, wrist_images, actions, rewards, dones, strict=True)
        ):
            all_rows["observation.state"].append(state)
            all_rows["observation.images.ego_right"].append(base_image)
            all_rows["observation.images.wrist"].append(wrist_image)
            all_rows["action"].append(action)
            all_rows["next.reward"].append(np.array([reward], dtype=np.float32))
            all_rows["next.done"].append(np.array([done], dtype=bool))
            all_rows["timestamp"].append(np.array([frame_idx / args.fps], dtype=np.float32))
            all_rows["frame_index"].append(np.array([frame_idx], dtype=np.int64))
            all_rows["episode_index"].append(np.array([episode_index], dtype=np.int64))
            all_rows["index"].append(np.array([global_index], dtype=np.int64))
            all_rows["task_index"].append(np.array([task_index], dtype=np.int64))

            global_index += 1

        episode_len = len(states)
        episodes_rows.append({
            "episode_index": episode_index,
            "tasks": [task],
            "length": episode_len,
            "episode_success": "success" if success else "failure",
            "dataset_from_index": dataset_cursor,
            "dataset_to_index": dataset_cursor + episode_len,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        })
        dataset_cursor += episode_len

    data_df = pd.DataFrame(all_rows)
    data_path = dataset_root / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    to_parquet_with_hf_images(data_df, data_path, hf_features)

    tasks_df = pd.DataFrame({"task_index": list(task_to_index.values())}, index=list(task_to_index.keys()))
    write_tasks(tasks_df, dataset_root)

    episodes_ds = datasets.Dataset.from_dict({k: [row[k] for row in episodes_rows] for k in episodes_rows[0].keys()})
    write_episodes(episodes_ds, dataset_root)

    info["total_episodes"] = len(episode_files)
    info["total_frames"] = len(data_df)
    info["total_tasks"] = len(task_to_index)
    info["splits"] = {"train": f"0:{len(episode_files)}"}
    write_info(info, dataset_root)

    def _numeric_stats(arr: np.ndarray) -> dict[str, np.ndarray]:
        keepdims = arr.ndim == 1
        return get_feature_stats(arr, axis=0, keepdims=keepdims)

    def _image_stats(sample_list: list[np.ndarray]) -> dict[str, np.ndarray]:
        if not sample_list:
            zero = np.zeros((3, 1, 1), dtype=np.float32)
            return {k: (np.array([0], dtype=np.int64) if k == 'count' else zero.copy()) for k in ['min','max','mean','std','count','q01','q10','q50','q90','q99']}
        imgs = np.stack(sample_list)
        chw = np.moveaxis(imgs, -1, 1)
        stats = get_feature_stats(chw, axis=(0, 2, 3), keepdims=True)
        return {k: (v if k == 'count' else np.squeeze(v / 255.0, axis=0)) for k, v in stats.items()}

    sample_stride = max(1, len(all_rows['observation.images.ego_right']) // 64)
    sampled_base = all_rows['observation.images.ego_right'][::sample_stride]
    sampled_wrist = all_rows['observation.images.wrist'][::sample_stride]
    stats = {
        'observation.state': _numeric_stats(np.stack(all_rows['observation.state'])),
        'action': _numeric_stats(np.stack(all_rows['action'])),
        'next.reward': _numeric_stats(np.stack(all_rows['next.reward'])),
        'next.done': _numeric_stats(np.stack(all_rows['next.done']).astype(np.uint8)),
        'timestamp': _numeric_stats(np.stack(all_rows['timestamp'])),
        'frame_index': _numeric_stats(np.stack(all_rows['frame_index'])),
        'episode_index': _numeric_stats(np.stack(all_rows['episode_index'])),
        'index': _numeric_stats(np.stack(all_rows['index'])),
        'task_index': _numeric_stats(np.stack(all_rows['task_index'])),
        'observation.images.ego_right': _image_stats(sampled_base),
        'observation.images.wrist': _image_stats(sampled_wrist),
    }
    write_stats(stats, dataset_root)

    summary_file = dataset_root / f"success_rate_{num_success}_{len(episode_files)}.txt"
    summary_file.touch()
    print(f"\nSuccess rate: {num_success}/{len(episode_files)} ({100 * num_success / len(episode_files):.1f}%)")
    print(f"Dataset written to: {dataset_root}")


if __name__ == "__main__":
    tyro.cli(main)
