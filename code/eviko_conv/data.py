"""Data cho EViKO-Conv (v4) — GIẢ ĐỊNH Y HỆT v3 (EviKo_V3.ipynb cell 7-9).

- .npz key 'data', shape (120,160,160); nạp -> expand_dims(0) -> (1,120,160,160).
- Đường dẫn: data_root + df['mri_path']; nhãn df['kl_grade'].
- CSV có cột: mri_path, kl_grade, subset ∈ {train,val,test}.
- 3 chế độ nhãn: ordinal (0-4) | diagnosis (0/1,2/3,4) | detection (0,1/2,3,4).
- Transform torchio giống hệt v3.
"""

import os
import numpy as np
import torch
import torchio as tio
from torch.utils.data import Dataset, DataLoader

# Đường dẫn mặc định có thể override bằng EVK_DATA_ROOT/EVK_CSV.
_DATA_DIR = os.environ.get("EVK_DATA_DIR", "/network-volume/data")
DEFAULT_DATA_ROOT = os.environ.get(
    "EVK_DATA_ROOT", f"{_DATA_DIR}/SAG_3D_DESS_v2_full/MRI_Numpy/"
)
DEFAULT_CSV = os.environ.get("EVK_CSV", f"{_DATA_DIR}/unified_xray_mri_label.csv")


class CustomDataset(Dataset):
    def __init__(self, dataframe, transforms=None, mode="ordinal", data_root=DEFAULT_DATA_ROOT):
        self.df = dataframe
        self.transforms = transforms
        self.data_root = data_root
        valid = ["ordinal", "diagnosis", "detection"]
        if mode not in valid:
            raise ValueError(f"mode '{mode}' không hợp lệ, chọn {valid}")
        self.mode = mode

    def __getitem__(self, index):
        mri_file = os.path.join(self.data_root, self.df.loc[index]["mri_path"])
        mri = np.load(mri_file)["data"]
        mri = np.expand_dims(mri, 0)              # (1,120,160,160)
        if self.transforms is not None:
            mri = self.transforms(mri)
        if isinstance(mri, torch.Tensor):
            mri = mri.float()
        else:
            mri = torch.as_tensor(mri, dtype=torch.float32)
        label = self._process_label(int(self.df.loc[index]["kl_grade"]))
        return mri, label

    def _process_label(self, label):
        if self.mode == "diagnosis":
            return 0 if label == 0 else (1 if label <= 2 else 2)
        if self.mode == "detection":
            return 0 if label <= 1 else 1
        return label  # ordinal

    def __len__(self):
        return len(self.df)


def build_transforms():
    """Trùng v3 cell 8."""
    spatial = [
        tio.RandomAffine(scales=(0.9, 1.1), degrees=15, translation=5, p=0.5),
        tio.RandomFlip(axes=(0,), flip_probability=0.5),
    ]
    intensity = {
        tio.RandomNoise(std=(0, 0.1)): 0.2,
        tio.RandomBiasField(coefficients=0.5): 0.2,
        tio.RandomBlur(std=(0, 1.5)): 0.2,
        tio.RandomMotion(num_transforms=2): 0.2,
        tio.RandomGamma(log_gamma=(-0.3, 0.3)): 0.2,
    }
    train_t = tio.Compose([
        tio.Compose(spatial, p=0.8),
        tio.OneOf(intensity, p=0.8),
        tio.RescaleIntensity(out_min_max=(0, 1)),
    ])
    eval_t = tio.Compose([tio.RescaleIntensity(out_min_max=(0, 1))])
    return train_t, eval_t


def _seed_worker(worker_id):
    import random
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def build_loaders(df, run_cfg):
    """df: DataFrame đã đọc từ CSV. Trả (train_loader, val_loader, test_loader, ds_dict)."""
    train_t, eval_t = build_transforms()
    kshot = getattr(run_cfg, "kshot", 0)
    parts = {}
    for name, tf in [("train", train_t), ("val", eval_t), ("test", eval_t)]:
        sub = df[df["subset"] == name].reset_index(drop=True)
        if name == "train" and kshot and kshot > 0:
            # A4 few-shot: lấy tối đa K mẫu/lớp (theo kl_grade), seed cố định để tái lập
            sub = (sub.groupby("kl_grade", group_keys=False)
                      .apply(lambda g: g.sample(n=min(kshot, len(g)), random_state=run_cfg.seed))
                      .reset_index(drop=True))
            print(f"[data] few-shot k={kshot}: train {len(sub)} mẫu ({sub['kl_grade'].value_counts().to_dict()})")
        parts[name] = CustomDataset(sub, transforms=tf, mode=run_cfg.mode, data_root=run_cfg.data_root)

    g = torch.Generator()
    g.manual_seed(run_cfg.seed)
    train_loader = DataLoader(
        parts["train"], batch_size=run_cfg.train_bs, shuffle=True,
        num_workers=run_cfg.num_workers, pin_memory=True,
        persistent_workers=run_cfg.num_workers > 0,
        worker_init_fn=_seed_worker, generator=g,
    )
    val_loader = DataLoader(
        parts["val"], batch_size=run_cfg.eval_bs, shuffle=False,
        num_workers=max(run_cfg.num_workers // 2, 2), pin_memory=True,
        persistent_workers=run_cfg.num_workers > 0,
    )
    test_loader = DataLoader(
        parts["test"], batch_size=run_cfg.eval_bs, shuffle=False,
        num_workers=max(run_cfg.num_workers // 2, 2), pin_memory=True,
    )
    return train_loader, val_loader, test_loader, parts
