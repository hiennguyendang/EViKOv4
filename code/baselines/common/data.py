"""Data pipelines for the baseline runners.

The default remains the legacy TorchIO pipeline used by the original CNN and
3DINO migration rows.  I-JEPA can select ``ijepa_r1`` to use the preprocessing
contract from the supplied 3d_mri_pretraining_zoo source.

MRI-only: đọc .npz key 'data' (D,H,W) -> (1,D,H,W). Nhãn KL 0..4 gộp theo `mode`.
Augment train nặng (affine/flip/noise/bias/blur/motion/gamma); val/test chỉ RescaleIntensity.
Split theo cột `subset` trong CSV.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import warnings

warnings.filterwarnings("ignore", module="torchio")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class CustomDataset(Dataset):
    """MRI .npz -> tensor (1,D,H,W). `mode` gộp nhãn KL grade."""

    def __init__(self, dataframe, data_root, transforms=None, mode="ordinal"):
        self.df = dataframe
        self.data_root = data_root
        self.transforms = transforms
        valid = ["ordinal", "diagnosis", "detection"]
        if mode not in valid:
            raise ValueError(f"Mode '{mode}' không hợp lệ. Chọn trong: {valid}")
        self.mode = mode

    def __getitem__(self, index):
        path_object = self.df.loc[index]["mri_path"]
        mri_file = os.path.join(self.data_root, path_object)
        mri_object = np.load(mri_file)["data"]
        mri_object = np.expand_dims(mri_object, 0)   # (1, D, H, W)
        if self.transforms is not None:
            mri_object = self.transforms(mri_object)
        # Both TorchIO and the source R1 pipeline may already return a
        # tensor. Avoid copying a full volume a second time.
        if isinstance(mri_object, torch.Tensor):
            mri_tensor = mri_object.float()
        else:
            mri_tensor = torch.as_tensor(mri_object, dtype=torch.float32)
        raw_label = int(self.df.loc[index]["kl_grade"])
        return mri_tensor, self._process_label(raw_label)

    def _process_label(self, label):
        if self.mode == "ordinal":
            return label                       # 0,1,2,3,4
        if self.mode == "diagnosis":
            return 0 if label == 0 else (1 if label <= 2 else 2)
        if self.mode == "detection":
            return 0 if label <= 1 else 1
        return label

    def __len__(self):
        return len(self.df)


def build_transforms():
    # Keep TorchIO lazy so R1 runs do not require the legacy dependency.
    import torchio as tio

    spatial_augment = [
        tio.RandomAffine(scales=(0.9, 1.1), degrees=15, translation=5, p=0.5),
        tio.RandomFlip(axes=(0,), flip_probability=0.5),
    ]
    intensity_augment = {
        tio.RandomNoise(std=(0, 0.1)): 0.2,
        tio.RandomBiasField(coefficients=0.5): 0.2,
        tio.RandomBlur(std=(0, 1.5)): 0.2,
        tio.RandomMotion(num_transforms=2): 0.2,
        tio.RandomGamma(log_gamma=(-0.3, 0.3)): 0.2,
    }
    train_t = tio.Compose([
        tio.Compose(spatial_augment, p=0.8),
        tio.OneOf(intensity_augment, p=0.8),
        tio.RescaleIntensity(out_min_max=(0, 1)),
    ])
    eval_t = tio.Compose([tio.RescaleIntensity(out_min_max=(0, 1))])
    return train_t, eval_t


def build_dataloaders(cfg):
    """Trả (train_loader, val_loader, test_loader) seed đúng để reproduce."""
    if cfg.data_pipeline == "ijepa_r1":
        from ijepa.data import build_transforms as build_ijepa_transforms
        train_t, eval_t = build_ijepa_transforms()
    elif cfg.data_pipeline == "legacy_torchio":
        train_t, eval_t = build_transforms()
    else:
        raise ValueError(f"unknown data pipeline: {cfg.data_pipeline}")
    def read_split(path, split, allow_all=False):
        frame = pd.read_csv(path)
        if "subset" in frame.columns:
            values = frame["subset"].astype(str).str.strip().str.lower()
            return frame[values == split].reset_index(drop=True)
        if allow_all:
            return frame.reset_index(drop=True)
        raise ValueError(f"CSV {path} has no subset column for split {split}")

    train_df = read_split(cfg.csv_path, "train", allow_all=True)
    val_df = (read_split(cfg.val_csv, "val", allow_all=True)
              if getattr(cfg, "val_csv", "") else read_split(cfg.csv_path, "val"))
    test_df = (read_split(cfg.test_csv, "test", allow_all=True)
               if getattr(cfg, "test_csv", "") else read_split(cfg.csv_path, "test"))

    train_ds = CustomDataset(train_df, cfg.data_root, train_t, cfg.mode)
    val_ds = CustomDataset(val_df, cfg.data_root, eval_t, cfg.mode)
    test_ds = CustomDataset(test_df, cfg.data_root, eval_t, cfg.mode)

    g = torch.Generator()
    g.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.train_bs, shuffle=True, num_workers=cfg.num_workers,
        pin_memory=True, worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.eval_bs, shuffle=False,
        num_workers=max(1, cfg.num_workers // 2), pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.eval_bs, shuffle=False,
        num_workers=max(1, cfg.num_workers // 2), pin_memory=True,
    )
    return train_loader, val_loader, test_loader
