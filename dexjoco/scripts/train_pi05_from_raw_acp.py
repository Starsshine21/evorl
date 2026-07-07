#!/usr/bin/env python
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import tyro
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.utils import load_info, load_stats
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.rl.acp_hook import build_acp_raw_batch_hook
from lerobot.scripts.lerobot_train import update_policy
from lerobot.scripts.lerobot_value_train import cycle
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed


class RawNPZACPDataset(Dataset):
    def __init__(self, raw_root: Path, acp_npz: Path):
        self.raw_root = raw_root
        self.files = sorted(raw_root.glob('episode_*.npz'))
        if not self.files:
            raise FileNotFoundError(f'No episode_*.npz found in {raw_root}')

        payload = np.load(acp_npz)
        self.acp_index = np.asarray(payload['index'], dtype=np.int64)
        self.acp_value = np.asarray(payload['value'], dtype=np.float32)
        self.acp_adv = np.asarray(payload['advantage'], dtype=np.float32)
        self.acp_ind = np.asarray(payload['acp_indicator'], dtype=np.int64)
        self._acp_lookup = {
            'value': self.acp_value,
            'advantage': self.acp_adv,
            'indicator': self.acp_ind,
        }

        self.rows = []
        global_index = 0
        task_to_index: dict[str, int] = {}
        for ep_idx, file in enumerate(self.files):
            with np.load(file, allow_pickle=True) as data:
                states = np.asarray(data['observation_state'], dtype=np.float32)
                actions = np.asarray(data['action'], dtype=np.float32)
                task = str(np.asarray(data['task']).reshape(-1)[0])
            if task not in task_to_index:
                task_to_index[task] = len(task_to_index)
            for frame_idx in range(len(states)):
                self.rows.append((file, ep_idx, frame_idx, global_index + frame_idx, task, task_to_index[task]))
            global_index += len(states)
        self.num_frames = len(self.rows)
        self.num_episodes = len(self.files)
        self.tasks = pd.DataFrame({'task_index': list(task_to_index.values())}, index=list(task_to_index.keys()))
        self.stats = load_stats(Path('/share_data/yangrongzheng/click_mouse_value_train_200_img'))
        info = load_info(Path('/share_data/yangrongzheng/click_mouse_value_train_200_img'))
        self.features = info['features']
        self.meta = SimpleNamespace(tasks=self.tasks, stats=self.stats, features=self.features)

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx):
        file, ep_idx, frame_idx, abs_idx, task, task_idx = self.rows[idx]
        with np.load(file, allow_pickle=True) as data:
            state = np.asarray(data['observation_state'][frame_idx], dtype=np.float32)
            action = np.asarray(data['action'][frame_idx], dtype=np.float32)
            base = np.asarray(data['observation_images_base'][frame_idx], dtype=np.uint8).transpose(2,0,1)
            wrist = np.asarray(data['observation_images_wrist'][frame_idx], dtype=np.uint8).transpose(2,0,1)
        return {
            'observation.state': torch.from_numpy(state),
            'observation.images.ego_right': torch.from_numpy(base).to(torch.float32) / 255.0,
            'observation.images.wrist': torch.from_numpy(wrist).to(torch.float32) / 255.0,
            'action': torch.from_numpy(action),
            'index': torch.tensor(abs_idx, dtype=torch.int64),
            'episode_index': torch.tensor(ep_idx, dtype=torch.int64),
            'frame_index': torch.tensor(frame_idx, dtype=torch.int64),
            'task_index': torch.tensor(task_idx, dtype=torch.int64),
            'task': task,
            'complementary_info.value': torch.tensor(self._acp_lookup['value'][abs_idx], dtype=torch.float32),
            'complementary_info.advantage': torch.tensor(self._acp_lookup['advantage'][abs_idx], dtype=torch.float32),
            'complementary_info.acp_indicator': torch.tensor(self._acp_lookup['indicator'][abs_idx], dtype=torch.int64),
        }


@dataclass
class Args:
    raw_root: Path
    acp_npz: Path
    pretrained_path: Path
    output_dir: Path
    steps: int = 100
    batch_size: int = 2
    num_workers: int = 0
    device: str = 'cpu'
    seed: int = 1000


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(asctime)s %(message)s')
    accelerator = Accelerator(cpu=args.device == 'cpu')
    set_seed(args.seed, accelerator=accelerator)

    dataset = RawNPZACPDataset(args.raw_root, args.acp_npz)
    cfg = PreTrainedConfig.from_pretrained(args.pretrained_path)
    if not isinstance(cfg, PI05Config):
        raise TypeError(f'Expected PI05Config, got {type(cfg)}')
    cfg.pretrained_path = args.pretrained_path
    cfg.device = args.device
    policy = make_policy(cfg=cfg, ds_meta=dataset.meta, rename_map={})
    preprocessor, _ = make_pre_post_processors(policy_cfg=cfg, dataset_stats=dataset.stats)
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg=SimpleNamespace(policy=cfg, optimizer=cfg.get_optimizer_preset(), scheduler=cfg.get_scheduler_preset(), steps=args.steps), policy=policy)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(policy, optimizer, dataloader, lr_scheduler)
    dl_iter = cycle(dataloader)
    acp_hook = build_acp_raw_batch_hook(SimpleNamespace(enable=True, indicator_field='complementary_info.acp_indicator', indicator_dropout_prob=0.0), args.seed)

    train_metrics = {
        'loss': AverageMeter('loss', ':.3f'),
        'grad_norm': AverageMeter('grdn', ':.3f'),
        'lr': AverageMeter('lr', ':0.1e'),
        'update_s': AverageMeter('updt_s', ':.3f'),
        'dataloading_s': AverageMeter('data_s', ':.3f'),
    }
    tracker = MetricsTracker(args.batch_size, dataset.num_frames, dataset.num_episodes, train_metrics, initial_step=0, accelerator=accelerator)

    policy.train()
    for step in range(args.steps):
        start = time.perf_counter()
        batch = next(dl_iter)
        batch = acp_hook(batch, step)
        batch = preprocessor(batch)
        tracker.dataloading_s = time.perf_counter() - start
        tracker, out = update_policy(tracker, policy, batch, optimizer, cfg.optimizer_grad_clip_norm, accelerator=accelerator, lr_scheduler=lr_scheduler, use_amp=False)
        if accelerator.is_main_process and step % 10 == 0:
            logging.info('step=%d loss=%.4f', step, out['loss'])

    if accelerator.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(args.output_dir)
        logging.info('saved to %s', args.output_dir)


if __name__ == '__main__':
    tyro.cli(main)
