#!/usr/bin/env python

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
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.scripts.lerobot_value_infer import (
    _binarize_advantages,
    _compute_dense_rewards_from_targets,
    _compute_n_step_advantages,
    _compute_task_thresholds,
)
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config
from lerobot.values.pistar06.modeling_pistar06 import Pistar06Model
from lerobot.values.pistar06.processor_pistar06 import PISTAR06_IMAGE_MASK_KEY, PISTAR06_IMAGES_KEY


@dataclass
class Args:
    raw_root: Path
    checkpoint_path: Path
    checkpoint_ref: str = "10000"
    out_path: Path = Path("/tmp/value_infer_raw.npz")
    max_episodes: int = -1
    device: str = "cuda"
    batch_size: int = 8
    n_step: int = 50
    positive_ratio: float = 0.3
    force_intervention_positive: bool = True
    vision_repo_id: str | None = "/home/yangrongzheng/Evo-RL/siglip2"
    language_repo_id: str | None = "/home/yangrongzheng/Evo-RL/gemma"


def _resolve_pretrained_model_dir(checkpoint_path: Path, checkpoint_ref: str) -> Path:
    step_ref = f"{int(checkpoint_ref):06d}"
    candidate = checkpoint_path / "checkpoints" / step_ref / "pretrained_model"
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"Missing pretrained model dir: {candidate}")


def _build_prompt(task: str, states: np.ndarray, max_state_dim: int, bins: int) -> list[str]:
    state_t = torch.as_tensor(states, dtype=torch.float32)
    if state_t.ndim == 1:
        state_t = state_t.unsqueeze(0)
    if state_t.shape[-1] < max_state_dim:
        pad = max_state_dim - state_t.shape[-1]
        state_t = torch.nn.functional.pad(state_t, (0, pad))
    elif state_t.shape[-1] > max_state_dim:
        state_t = state_t[:, :max_state_dim]
    bins_arr = np.linspace(-1.0, 1.0, bins + 1, dtype=np.float32)[:-1]
    discretized = np.digitize(state_t.numpy(), bins=bins_arr) - 1
    cleaned_task = str(task).strip().replace("_", " ").replace("\n", " ").strip()
    return [f"Task: {cleaned_task}, State: {' '.join(map(str, row.tolist()))}\nValue: " for row in discretized]


def _encode_prompts_ascii(prompts: list[str], max_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    token_ids = torch.zeros((len(prompts), max_length), dtype=torch.long)
    attention_mask = torch.zeros((len(prompts), max_length), dtype=torch.bool)
    for i, prompt in enumerate(prompts):
        encoded = [min(ord(ch), 255) + 1 for ch in prompt[:max_length]]
        if not encoded:
            encoded = [1]
        token_ids[i, : len(encoded)] = torch.tensor(encoded, dtype=torch.long)
        attention_mask[i, : len(encoded)] = True
    return token_ids.to(device), attention_mask.to(device)


def main(args: Args) -> None:
    raw_files_all = sorted(args.raw_root.glob("episode_*.npz"))
    raw_files = raw_files_all if args.max_episodes < 0 else raw_files_all[: args.max_episodes]
    if not raw_files:
        raise FileNotFoundError(f"No raw episodes found under {args.raw_root}")
    print(f"[raw-acp] episodes selected: {len(raw_files)} / {len(raw_files_all)}")

    pretrained_dir = _resolve_pretrained_model_dir(args.checkpoint_path, args.checkpoint_ref)
    value_cfg = PreTrainedConfig.from_pretrained(pretrained_dir)
    if not isinstance(value_cfg, Pistar06Config):
        raise ValueError(f"Expected Pistar06Config, got {type(value_cfg)}")

    value_cfg.pretrained_path = pretrained_dir
    value_cfg.device = args.device

    if not value_cfg.camera_features:
        value_cfg.camera_features = ["observation.images.ego_right", "observation.images.wrist"]
    if args.vision_repo_id is not None:
        value_cfg.vision_repo_id = args.vision_repo_id
    if args.language_repo_id is not None:
        value_cfg.language_repo_id = args.language_repo_id

    dataset_root = Path('/share_data/yangrongzheng/click_mouse_value_train_200_img')
    info = load_info(dataset_root)
    stats = load_stats(dataset_root)
    task_names = []
    for file in raw_files:
        with np.load(file, allow_pickle=True) as data:
            task = str(np.asarray(data["task"]).reshape(-1)[0])
        if task not in task_names:
            task_names.append(task)
    tasks_df = pd.DataFrame({"task_index": list(range(len(task_names)))}, index=task_names)
    ds_meta = SimpleNamespace(features=info["features"], stats=stats, tasks=tasks_df)

    try:
        policy = make_policy(cfg=value_cfg, ds_meta=ds_meta, rename_map={})
    except Exception as exc:
        print(f"make_policy failed with overridden backbones: {exc}")
        print("falling back to direct Pistar06Model restore from checkpoint weights")
        fallback_cfg = value_cfg
        fallback_cfg.vision_repo_id = "google/siglip-so400m-patch14-384"
        fallback_cfg.language_repo_id = "Qwen/Qwen2.5-0.5B"
        fallback_cfg.pretrained_path = pretrained_dir
        fallback_cfg.device = args.device
        if not fallback_cfg.camera_features:
            fallback_cfg.camera_features = ["observation.images.ego_right", "observation.images.wrist"]
        policy = Pistar06Model(fallback_cfg)
        state_dict = load_safetensors(pretrained_dir / "model.safetensors")
        load_result = policy.load_state_dict(state_dict, strict=False)
        print(
            "direct restore load_state_dict:",
            f"missing={len(load_result.missing_keys)} unexpected={len(load_result.unexpected_keys)}",
        )
        if load_result.missing_keys:
            print("first missing keys:", load_result.missing_keys[:20])
        if load_result.unexpected_keys:
            print("first unexpected keys:", load_result.unexpected_keys[:20])
        if load_result.missing_keys:
            raise RuntimeError("Direct checkpoint restore still requires unavailable backbone weights.") from exc
    policy.eval()

    all_indices = []
    all_episode_indices = []
    all_frame_indices = []
    all_task_indices = []
    all_values = []
    all_success = []

    task_to_index: dict[str, int] = {}
    global_index = 0

    with torch.no_grad():
        for ep_idx, file in enumerate(raw_files):
            with np.load(file, allow_pickle=True) as data:
                states = np.asarray(data["observation_state"], dtype=np.float32)
                imgs_base = np.asarray(data["observation_images_base"], dtype=np.uint8)
                imgs_wrist = np.asarray(data["observation_images_wrist"], dtype=np.uint8)
                task = str(np.asarray(data["task"]).reshape(-1)[0])
                success = bool(np.asarray(data["episode_success"]).reshape(-1)[0])

            if task not in task_to_index:
                task_to_index[task] = len(task_to_index)
            task_index = task_to_index[task]

            for start in range(0, len(states), args.batch_size):
                end = min(start + args.batch_size, len(states))
                raw_batch = {
                    "observation.state": torch.from_numpy(states[start:end]),
                    "observation.images.ego_right": torch.from_numpy(imgs_base[start:end]),
                    "observation.images.wrist": torch.from_numpy(imgs_wrist[start:end]),
                }
                prompts = _build_prompt(
                    task=task,
                    states=states[start:end],
                    max_state_dim=value_cfg.max_state_dim,
                    bins=value_cfg.state_discretization_bins,
                )
                input_ids, attention_mask = _encode_prompts_ascii(
                    prompts=prompts,
                    max_length=value_cfg.tokenizer_max_length,
                    device=args.device,
                )
                images = torch.stack(
                    [
                        torch.from_numpy(imgs_base[start:end]).permute(0, 3, 1, 2),
                        torch.from_numpy(imgs_wrist[start:end]).permute(0, 3, 1, 2),
                    ],
                    dim=1,
                ).to(args.device, dtype=torch.float32)
                image_attention_mask = torch.ones((end - start, 2), dtype=torch.bool, device=args.device)
                processed = {
                    OBS_LANGUAGE_TOKENS: input_ids,
                    OBS_LANGUAGE_ATTENTION_MASK: attention_mask,
                    PISTAR06_IMAGES_KEY: images,
                    PISTAR06_IMAGE_MASK_KEY: image_attention_mask,
                }
                pred = policy.predict_value(processed).detach().cpu().numpy().astype(np.float32)
                all_values.append(pred)

            n = len(states)
            all_indices.append(np.arange(global_index, global_index + n, dtype=np.int64))
            all_episode_indices.append(np.full(n, ep_idx, dtype=np.int64))
            all_frame_indices.append(np.arange(n, dtype=np.int64))
            all_task_indices.append(np.full(n, task_index, dtype=np.int64))
            all_success.append(success)
            global_index += n

    absolute_indices = np.concatenate(all_indices)
    episode_indices = np.concatenate(all_episode_indices)
    frame_indices = np.concatenate(all_frame_indices)
    task_indices = np.concatenate(all_task_indices)
    predicted_values = np.concatenate(all_values)

    rewards = _compute_dense_rewards_from_targets(predicted_values, episode_indices, frame_indices)
    advantages = _compute_n_step_advantages(
        rewards=rewards,
        values=predicted_values,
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
        force_intervention_positive=args.force_intervention_positive,
    )

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_path,
        index=absolute_indices,
        episode_index=episode_indices,
        frame_index=frame_indices,
        task_index=task_indices,
        value=predicted_values,
        reward=rewards,
        advantage=advantages,
        acp_indicator=indicators,
    )
    print(f"saved raw ACP inference to {args.out_path}")
    print(f"episodes={len(raw_files)} frames={len(absolute_indices)} positive={int(indicators.sum())}/{len(indicators)}")


if __name__ == "__main__":
    tyro.cli(main)
