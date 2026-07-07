#!/usr/bin/env python
"""Generate ACP sidecar NPZ from value model checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import tyro
from safetensors.torch import load_file as load_safetensors

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.utils import load_info, load_stats
from lerobot.policies.factory import make_policy
from lerobot.scripts.lerobot_value_infer import (
    _binarize_advantages,
    _compute_dense_rewards_from_targets,
    _compute_n_step_advantages,
    _compute_task_thresholds,
)
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config


@dataclass
class Args:
    raw_root: Path = Path("/share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img")
    checkpoint_path: Path = Path("/share_data/yangrongzheng/value_train/click_mouse_pistar06_200_10k/checkpoints/010000/pretrained_model")
    out_path: Path = Path("/share_data/yangrongzheng/value_train/click_mouse_pistar06_200_10k/value_infer/010000_acp_sidecar.npz")
    max_episodes: int = -1
    device: str = "cpu"
    batch_size: int = 8
    n_step: int = 50
    positive_ratio: float = 0.3
    vision_repo_id: str = "/home/yangrongzheng/Evo-RL/siglip2"
    language_repo_id: str = "/home/yangrongzheng/Evo-RL/gemma"


def main(args: Args) -> None:
    raw_files_all = sorted(args.raw_root.glob("episode_*.npz"))
    raw_files = raw_files_all if args.max_episodes < 0 else raw_files_all[:args.max_episodes]
    if not raw_files:
        raise FileNotFoundError(f"No raw episodes found under {args.raw_root}")
    print(f"[raw-acp] episodes selected: {len(raw_files)} / {len(raw_files_all)}")

    # Load value model
    print("Loading value model...")
    value_cfg = PreTrainedConfig.from_pretrained(args.checkpoint_path)
    if not isinstance(value_cfg, Pistar06Config):
        raise ValueError(f"Expected Pistar06Config, got {type(value_cfg)}")

    value_cfg.pretrained_path = args.checkpoint_path
    value_cfg.device = args.device

    if not value_cfg.camera_features:
        value_cfg.camera_features = ["observation.images.ego_right", "observation.images.wrist"]
    if args.vision_repo_id is not None:
        value_cfg.vision_repo_id = args.vision_repo_id
    if args.language_repo_id is not None:
        value_cfg.language_repo_id = args.language_repo_id

    # Load dataset metadata for policy initialization
    dataset_root = Path('/share_data/yangrongzheng/click_mouse_value_train_200_img')
    info = load_info(dataset_root)
    stats = load_stats(dataset_root)

    # Create a simple meta object for policy
    meta = SimpleNamespace(
        tasks=pd.DataFrame({'task_index': [0]}, index=['click_mouse']),
        stats=stats,
        features=info['features'],
    )

    policy = make_policy(cfg=value_cfg, ds_meta=meta, rename_map={})
    state_dict = load_safetensors(args.checkpoint_path / "model.safetensors")
    policy.load_state_dict(state_dict)
    policy.to(args.device)
    policy.eval()
    print("Value model loaded")

    # Process each episode
    all_indices = []
    all_episode_indices = []
    all_frame_indices = []
    all_task_indices = []
    all_success = []
    global_index = 0

    for ep_idx, raw_file in enumerate(raw_files):
        with np.load(raw_file, allow_pickle=True) as data:
            states = np.asarray(data['observation_state'], dtype=np.float32)
            base_images = np.asarray(data['observation_images_base'], dtype=np.uint8)
            wrist_images = np.asarray(data['observation_images_wrist'], dtype=np.uint8)
            success = bool(np.asarray(data['episode_success']).reshape(-1)[0])

        n = len(states)
        all_indices.append(np.arange(global_index, global_index + n, dtype=np.int64))
        all_episode_indices.append(np.full(n, ep_idx, dtype=np.int64))
        all_frame_indices.append(np.arange(n, dtype=np.int64))
        all_task_indices.append(np.zeros(n, dtype=np.int64))
        all_success.append(success)

        # Run value inference
        episode_values = None
        with torch.no_grad():
            for i in range(0, n, args.batch_size):
                batch_end = min(i + args.batch_size, n)
                batch_base = torch.from_numpy(base_images[i:batch_end]).to(args.device).float() / 255.0
                batch_wrist = torch.from_numpy(wrist_images[i:batch_end]).to(args.device).float() / 255.0

                model_input = {
                    "observation.images.ego_right": batch_base,
                    "observation.images.wrist": batch_wrist,
                }

                values = policy.predict_value(model_input)
                if episode_values is None:
                    episode_values = values.cpu().numpy()
                else:
                    episode_values = np.concatenate([episode_values, values.cpu().numpy()])

        if ep_idx == 0:
            all_values = episode_values
        else:
            all_values = np.concatenate([all_values, episode_values])

        global_index += n

        if (ep_idx + 1) % 10 == 0:
            print(f"Processed {ep_idx + 1}/{len(raw_files)} episodes")

    # Concatenate results
    absolute_indices = np.concatenate(all_indices)
    episode_indices = np.concatenate(all_episode_indices)
    frame_indices = np.concatenate(all_frame_indices)
    task_indices = np.concatenate(all_task_indices)

    # Compute rewards and advantages
    rewards = _compute_dense_rewards_from_targets(all_values, episode_indices, frame_indices)
    advantages = _compute_n_step_advantages(
        rewards=rewards,
        values=all_values,
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        n_step=args.n_step,
    )
    thresholds = _compute_task_thresholds(task_indices, advantages, positive_ratio=args.positive_ratio)
    interventions = np.zeros_like(advantages, dtype=np.float32)
    indicators = _binarize_advantages(
        task_indices=task_indices,
        advantages=advantages,
        thresholds=thresholds,
        interventions=interventions,
        force_intervention_positive=True,
    )

    # Save ACP sidecar
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_path,
        index=absolute_indices,
        episode_index=episode_indices,
        frame_index=frame_indices,
        task_index=task_indices,
        value=all_values,
        reward=rewards,
        advantage=advantages,
        acp_indicator=indicators,
    )
    print(f"Saved ACP sidecar to {args.out_path}")
    print(f"Episodes={len(raw_files)}, Frames={len(absolute_indices)}, Positive={int(indicators.sum())}/{len(indicators)}")


if __name__ == "__main__":
    tyro.cli(main)