import numpy as np
import pandas as pd

from densenet_MoCo.src.preflight import run_preflight


def test_preflight_validates_paths_and_split(tmp_path):
    root = tmp_path / "MRI_Numpy"
    root.mkdir()
    np.savez_compressed(root / "sample.npz", data=np.zeros((4, 5, 6), dtype=np.uint16))
    csv_path = tmp_path / "train.csv"
    pd.DataFrame({"mri_path": ["sample.npz"], "kl_grade": [0]}).to_csv(csv_path, index=False)

    report = run_preflight(
        manifest_csv=csv_path,
        data_root=root,
        stage="ssl",
        require_cuda=False,
    )

    assert report["splits"]["train"]["count"] == 1
    assert report["splits"]["train"]["sample_shape"] == [4, 5, 6]
