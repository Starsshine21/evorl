from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import datasets
import numpy as np
import pandas as pd
import tyro
from PIL import Image

from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION
from lerobot.datasets.compute_stats import get_feature_stats
from lerobot.datasets.utils import (
    DEFAULT_DATA_PATH,
    create_empty_dataset_info,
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
    return {"dtype": "image", "shape": tuple(int(x) for x in shape), "names": ["height", "width", "channel"]}


@dataclass
class Args:
    raw_root: Path
    dataset_root: Path
    dataset_repo_id: str = "local/click_mouse_value_train_fixed"
    fps: int = 30
    robot_type: str = "dexjoco_click_mouse"
    overwrite: bool = False
    source_dataset_root: Path | None = Path('/share_data/yangrongzheng/click_mouse_value_train_200_img')
    max_episodes: int | None = None
    image_format: str = "JPEG"
    image_quality: int = 85
    num_workers: int = 8


def _save_image(image: np.ndarray, path: Path, fmt: str = "JPEG", quality: int = 85) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(image)
    if fmt == "JPEG" and img.mode == "RGBA":
        img = img.convert("RGB")
    img.save(path, format=fmt, quality=quality)
    return str(path)


def main(args: Args):
    raw_root = args.raw_root
    dataset_root = args.dataset_root
    if not raw_root.exists():
        raise FileNotFoundError(raw_root)
    if dataset_root.exists():
        if not args.overwrite:
            raise FileExistsError(dataset_root)
        import shutil

        shutil.rmtree(dataset_root)

    ext = "jpg" if args.image_format == "JPEG" else "png"
    all_episode_files = sorted(raw_root.glob('episode_*.npz'))
    episode_files = []
    for episode_file in all_episode_files:
        try:
            with np.load(episode_file, allow_pickle=True) as probe:
                _ = probe.files
            episode_files.append(episode_file)
        except (BadZipFile, ValueError, OSError):
            pass
    if not episode_files:
        raise FileNotFoundError(f'No valid episode files in {raw_root}')
    if args.max_episodes is not None:
        episode_files = episode_files[:args.max_episodes]

    with np.load(episode_files[0], allow_pickle=True) as first:
        base_images0 = np.asarray(first['observation_images_base'], dtype=np.uint8)
        wrist_images0 = np.asarray(first['observation_images_wrist'], dtype=np.uint8)

    features = {
        **BASE_FEATURES,
        **DEFAULT_FEATURES,
        'complementary_info.value': {"dtype": "float32", "shape": (1,), "names": None},
        'complementary_info.advantage': {"dtype": "float32", "shape": (1,), "names": None},
        'complementary_info.acp_indicator': {"dtype": "int64", "shape": (1,), "names": None},
        'observation.images.ego_right': _image_feature(tuple(base_images0.shape[1:])),
        'observation.images.wrist': _image_feature(tuple(wrist_images0.shape[1:])),
    }

    dataset_root.mkdir(parents=True, exist_ok=False)
    info = create_empty_dataset_info(CODEBASE_VERSION, args.fps, features, use_videos=False, robot_type=args.robot_type)

    all_rows: dict[str, list] = {k: [] for k in features.keys()}
    task_to_index: dict[str, int] = {}
    episodes_rows: list[dict] = []
    dataset_cursor = 0
    global_index = 0
    num_success = 0

    image_root = dataset_root / 'images'

    source_by_key: dict[tuple[int, int], tuple[float, float, int]] = {}
    if args.source_dataset_root is not None and (args.source_dataset_root / 'data').exists():
        import pyarrow.parquet as pq

        source_table = pq.read_table(
            args.source_dataset_root / 'data/chunk-000/file-000.parquet',
            columns=[
                'episode_index',
                'frame_index',
                'complementary_info.value',
                'complementary_info.advantage',
                'complementary_info.acp_indicator',
            ],
        )
        source_dict = source_table.to_pydict()
        for epi, frame, value, advantage, indicator in zip(
            source_dict['episode_index'],
            source_dict['frame_index'],
            source_dict['complementary_info.value'],
            source_dict['complementary_info.advantage'],
            source_dict['complementary_info.acp_indicator'],
            strict=True,
        ):
            source_by_key[(int(epi), int(frame))] = (float(value), float(advantage), int(indicator))

    pool = ThreadPoolExecutor(max_workers=args.num_workers)
    for episode_index, episode_file in enumerate(episode_files):
        with np.load(episode_file, allow_pickle=True) as data:
            states = np.asarray(data['observation_state'], dtype=np.float32)
            base_images = np.asarray(data['observation_images_base'], dtype=np.uint8)
            wrist_images = np.asarray(data['observation_images_wrist'], dtype=np.uint8)
            actions = np.asarray(data['action'], dtype=np.float32)
            rewards = np.asarray(data['reward'], dtype=np.float32)
            dones = np.asarray(data['done'], dtype=bool)
            success = bool(np.asarray(data['episode_success']).reshape(-1)[0])
            task = str(np.asarray(data['task']).reshape(-1)[0])

        task_index = task_to_index.setdefault(task, len(task_to_index))
        num_success += int(success)

        futures = []
        for frame_idx, (state, base_image, wrist_image, action, reward, done) in enumerate(zip(states, base_images, wrist_images, actions, rewards, dones, strict=True)):
            if source_by_key:
                value, advantage, indicator = source_by_key.get((int(episode_index), int(frame_idx)), (0.0, 0.0, 0))
            else:
                value, advantage, indicator = 0.0, 0.0, 0
            all_rows['observation.state'].append(state)
            base_path = image_root / f'episode_{episode_index:03d}' / f'ego_right_{frame_idx:05d}.{ext}'
            wrist_path = image_root / f'episode_{episode_index:03d}' / f'wrist_{frame_idx:05d}.{ext}'
            all_rows['observation.images.ego_right'].append(str(base_path))
            all_rows['observation.images.wrist'].append(str(wrist_path))
            futures.append(pool.submit(_save_image, base_image, base_path, args.image_format, args.image_quality))
            futures.append(pool.submit(_save_image, wrist_image, wrist_path, args.image_format, args.image_quality))
            all_rows['action'].append(action)
            all_rows['next.reward'].append(float(reward))
            all_rows['next.done'].append(bool(done))
            all_rows['timestamp'].append(float(frame_idx / args.fps))
            all_rows['frame_index'].append(int(frame_idx))
            all_rows['episode_index'].append(int(episode_index))
            all_rows['index'].append(int(global_index))
            all_rows['task_index'].append(int(task_index))
            all_rows['complementary_info.value'].append(float(value))
            all_rows['complementary_info.advantage'].append(float(advantage))
            all_rows['complementary_info.acp_indicator'].append(int(indicator))
            global_index += 1

        for f in futures:
            f.result()

        episode_len = len(states)
        episodes_rows.append({
            'episode_index': episode_index,
            'tasks': [task],
            'length': episode_len,
            'episode_success': 'success' if success else 'failure',
            'dataset_from_index': dataset_cursor,
            'dataset_to_index': dataset_cursor + episode_len,
            'meta/episodes/chunk_index': 0,
            'meta/episodes/file_index': 0,
        })
        dataset_cursor += episode_len
    pool.shutdown()

    data_df = pd.DataFrame(all_rows)
    data_path = dataset_root / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_df.to_parquet(data_path, index=False)

    tasks_df = pd.DataFrame({'task_index': list(task_to_index.values())}, index=list(task_to_index.keys()))
    write_tasks(tasks_df, dataset_root)
    episodes_ds = datasets.Dataset.from_dict({k: [row[k] for row in episodes_rows] for k in episodes_rows[0].keys()})
    write_episodes(episodes_ds, dataset_root)

    info['total_episodes'] = len(episode_files)
    info['total_frames'] = len(data_df)
    info['total_tasks'] = len(task_to_index)
    info['splits'] = {'train': f'0:{len(episode_files)}'}
    write_info(info, dataset_root)

    def _numeric_stats(arr: np.ndarray) -> dict[str, np.ndarray]:
        keepdims = arr.ndim == 1
        return get_feature_stats(arr, axis=0, keepdims=keepdims)

    def _image_stats(sample_list: list[np.ndarray]) -> dict[str, np.ndarray]:
        imgs = np.stack(sample_list)
        chw = np.moveaxis(imgs, -1, 1)
        stats = get_feature_stats(chw, axis=(0, 2, 3), keepdims=True)
        return {k: (v if k == 'count' else np.squeeze(v / 255.0, axis=0)) for k, v in stats.items()}

    sample_stride = max(1, len(all_rows['action']) // 64)
    sampled_base = [np.asarray(Image.open(p)) for p in all_rows['observation.images.ego_right'][::sample_stride]]
    sampled_wrist = [np.asarray(Image.open(p)) for p in all_rows['observation.images.wrist'][::sample_stride]]
    stats = {
        'observation.state': _numeric_stats(np.stack(all_rows['observation.state'])),
        'action': _numeric_stats(np.stack(all_rows['action'])),
        'next.reward': _numeric_stats(np.asarray(all_rows['next.reward'], dtype=np.float32)),
        'next.done': _numeric_stats(np.asarray(all_rows['next.done'], dtype=np.uint8)),
        'timestamp': _numeric_stats(np.asarray(all_rows['timestamp'], dtype=np.float32)),
        'frame_index': _numeric_stats(np.asarray(all_rows['frame_index'], dtype=np.int64)),
        'episode_index': _numeric_stats(np.asarray(all_rows['episode_index'], dtype=np.int64)),
        'index': _numeric_stats(np.asarray(all_rows['index'], dtype=np.int64)),
        'task_index': _numeric_stats(np.asarray(all_rows['task_index'], dtype=np.int64)),
        'complementary_info.value': _numeric_stats(np.asarray(all_rows['complementary_info.value'], dtype=np.float32)),
        'complementary_info.advantage': _numeric_stats(np.asarray(all_rows['complementary_info.advantage'], dtype=np.float32)),
        'complementary_info.acp_indicator': _numeric_stats(np.asarray(all_rows['complementary_info.acp_indicator'], dtype=np.int64)),
        'observation.images.ego_right': _image_stats(sampled_base),
        'observation.images.wrist': _image_stats(sampled_wrist),
    }
    write_stats(stats, dataset_root)

    summary_file = dataset_root / f'success_rate_{num_success}_{len(episode_files)}.txt'
    summary_file.touch()
    print(f'Dataset written to: {dataset_root}')


if __name__ == '__main__':
    tyro.cli(main)
