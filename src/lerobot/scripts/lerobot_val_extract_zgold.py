#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Extract z_gold (golden center vector) from high-advantage validation samples.

This script traverses the validation dataset, identifies samples with high advantage values,
encodes them through the VALEncoder to extract their mu vectors, and computes the
global average as z_gold. The result is saved as z_gold.pt for inference injection.

Usage:
    python -m lerobot.scripts.lerobot_val_extract_zgold \\
        --policy.path=/path/to/val/checkpoint \\
        --dataset.repo_id=org/dataset \\
        --advantage_field=complementary_info.advantage \\
        --positive_ratio=0.3 \\
        --output=z_gold.pt
"""

import argparse
import logging
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.utils import cycle
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging


def extract_z_gold(
    policy: PI05Policy,
    dataloader: DataLoader,
    advantage_field: str,
    positive_ratio: float,
    accelerator: Accelerator,
) -> torch.Tensor:
    """Extract z_gold from high-advantage samples in the validation set.

    Args:
        policy: Trained PI05Policy with VALEncoder.
        dataloader: Validation data loader.
        advantage_field: Batch key for advantage values.
        positive_ratio: Fraction of top-advantage samples to use.
        accelerator: Accelerator for distributed processing.

    Returns:
        z_gold: [latent_dim] global mean mu vector.
    """
    policy.eval()
    all_mus = []

    unwrapped_policy = accelerator.unwrap_model(policy)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting z_gold", disable=not accelerator.is_main_process):
            batch = accelerator.prepare(batch)

            # Get advantage values
            if advantage_field not in batch:
                continue
            advantages = batch[advantage_field]
            if isinstance(advantages, torch.Tensor):
                advantages = advantages.float()
                if advantages.ndim > 1:
                    advantages = advantages.mean(dim=tuple(range(1, advantages.ndim)))
            else:
                advantages = torch.as_tensor(advantages, dtype=torch.float32)

            # Select top-k advantage samples
            threshold = torch.quantile(advantages, 1.0 - positive_ratio)
            mask = advantages >= threshold

            if mask.sum() == 0:
                continue

            # Get vision features and actions for high-advantage samples
            images, img_masks = unwrapped_policy._preprocess_images(batch)
            actions = unwrapped_policy.prepare_action(batch)

            # Filter by advantage mask
            images_filtered = [img[mask] for img in images]
            img_masks_filtered = [m[mask] for m in img_masks]
            actions_filtered = actions[mask]

            # Pool vision features
            pooled_vision = unwrapped_policy._pool_vision_features(images_filtered, img_masks_filtered)

            # Flatten actions
            bsize = actions_filtered.shape[0]
            action_flat = actions_filtered.reshape(bsize, -1)

            # Encode to get mu
            _, _, mu, _ = unwrapped_policy.model.val_encoder(pooled_vision, action_flat)
            all_mus.append(mu.detach().cpu())

    if not all_mus:
        raise RuntimeError("No high-advantage samples found. Check advantage_field and positive_ratio.")

    # Gather from all processes
    all_mus_tensor = torch.cat(all_mus, dim=0)
    gathered_mus = accelerator.gather(all_mus_tensor.to(accelerator.device))

    if accelerator.is_main_process:
        z_gold = gathered_mus.mean(dim=0)
        return z_gold.cpu()
    return None


def main():
    register_third_party_plugins()
    args = argparse.ArgumentParser()
    args.add_argument("--policy.path", type=str, required=True, help="Path to trained VAL policy checkpoint")
    args.add_argument("--dataset.repo_id", type=str, required=True, help="Dataset repo ID for extraction")
    args.add_argument("--dataset.root", type=str, default=None, help="Local dataset root")
    args.add_argument("--advantage_field", type=str, default="complementary_info.advantage")
    args.add_argument("--positive_ratio", type=float, default=0.3)
    args.add_argument("--batch_size", type=int, default=32)
    args.add_argument("--output", type=str, default="z_gold.pt")
    parsed = args.parse_args()

    accelerator = Accelerator()
    init_logging(accelerator=accelerator)
    is_main = accelerator.is_main_process

    # Load dataset
    from lerobot.datasets.factory import make_dataset
    from lerobot.configs.default import DatasetConfig
    ds_cfg = DatasetConfig(repo_id=parsed.dataset.repo_id, root=parsed.dataset.root)
    dataset = make_dataset(ds_cfg)

    # Load policy
    config = PreTrainedConfig.from_pretrained(parsed.policy.path)
    config.pretrained_path = Path(parsed.policy.path)
    config.val_config.enable = True
    config.device = str(accelerator.device)

    policy = make_policy(cfg=config, ds_meta=dataset.meta)
    policy, = accelerator.prepare(policy),

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=parsed.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    dataloader = accelerator.prepare(dataloader)

    if is_main:
        logging.info("Extracting z_gold with positive_ratio=%.2f from %d frames",
                     parsed.positive_ratio, dataset.num_frames)

    z_gold = extract_z_gold(policy, dataloader, parsed.advantage_field, parsed.positive_ratio, accelerator)

    if is_main and z_gold is not None:
        output_path = Path(parsed.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(z_gold, output_path)
        logging.info("Saved z_gold (shape=%s) to %s", list(z_gold.shape), output_path)

    accelerator.end_training()


if __name__ == "__main__":
    main()
