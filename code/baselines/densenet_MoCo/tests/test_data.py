import numpy as np
import pandas as pd
import torch

from densenet_MoCo.src.data import (
    TwoViewMRIDataset,
    load_split_dataframe,
    load_train_dataframe,
)


class AddConstant:
    def __init__(self, value):
        self.value = value

    def __call__(self, array):
        return array.astype(np.float32) + self.value


def test_two_views_use_same_volume_but_separate_transforms(tmp_path):
    data_root = tmp_path / "MRI_Numpy"
    data_root.mkdir()
    np.savez_compressed(data_root / "sample.npz", data=np.ones((4, 5, 6), dtype=np.uint16))
    dataframe = pd.DataFrame({"mri_path": ["sample.npz"], "kl_grade": [2]})

    dataset = TwoViewMRIDataset(
        dataframe=dataframe,
        data_root=data_root,
        transform_q=AddConstant(1),
        transform_k=AddConstant(2),
    )
    view_q, view_k = dataset[0]

    assert view_q.shape == (1, 4, 5, 6)
    assert view_k.shape == (1, 4, 5, 6)
    assert torch.all(view_q == 2)
    assert torch.all(view_k == 3)


def test_two_views_can_use_local_target_shape(tmp_path):
    data_root = tmp_path / "MRI_Numpy"
    data_root.mkdir()
    np.savez_compressed(data_root / "sample.npz", data=np.ones((4, 8, 8), dtype=np.uint16))
    dataframe = pd.DataFrame({"mri_path": ["sample.npz"], "kl_grade": [0]})

    dataset = TwoViewMRIDataset(
        dataframe=dataframe,
        data_root=data_root,
        target_shape=(2, 4, 4),
    )
    view_q, view_k = dataset[0]

    assert view_q.shape == (1, 2, 4, 4)
    assert view_k.shape == (1, 2, 4, 4)


def test_train_csv_contract(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"id": [1], "side": ["LEFT"], "kl_grade": [1], "mri_path": ["a.npz"]}).to_csv(path, index=False)

    dataframe = load_train_dataframe(path)

    assert list(dataframe["mri_path"]) == ["a.npz"]


def test_unified_csv_filters_only_requested_split(tmp_path):
    path = tmp_path / "manifest.csv"
    pd.DataFrame({
        "mri_path": ["train.npz", "val.npz", "test.npz"],
        "subset": ["train", "validation", "test"],
        "kl_grade": [0, 1, 2],
    }).to_csv(path, index=False)

    train = load_split_dataframe(path, "train")
    val = load_split_dataframe(path, "val", require_label=True)

    assert list(train["mri_path"]) == ["train.npz"]
    assert list(val["mri_path"]) == ["val.npz"]
