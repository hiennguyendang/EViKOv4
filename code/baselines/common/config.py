"""Config chung cho baseline. Path/hằng số mặc định KHỚP với run_solo.sh của server này.

Task `mode` quyết định số lớp:
  - ordinal   -> 5 lớp (KL 0..4)  ==> ĐÚNG bảng so sánh trong paper. MẶC ĐỊNH.
  - diagnosis -> 3 lớp (0 | 1,2 | 3,4)
  - detection -> 2 lớp (0,1 | 2,3,4)
Các notebook gốc để lung tung (diagnosis/detection) tuỳ lần chạy cuối; ở đây chuẩn hoá về
ordinal/5 để tái lập bảng, nhưng vẫn cho đổi qua --mode.
"""

from dataclasses import dataclass, field
import argparse
import os

# số lớp theo mode (đồng bộ với CustomDataset._process_label)
MODE_NUM_CLASSES = {"ordinal": 5, "diagnosis": 3, "detection": 2}

_DATA = os.environ.get("EVK_DATA_DIR", "/network-volume/data")
_PRE = os.environ.get("EVK_PRETRAINED_DIR", "/network-volume/pretrained")
_CSV = os.environ.get("EVK_CSV", f"{_DATA}/unified_xray_mri_label.csv")
_MRI_ROOT = os.environ.get("EVK_DATA_ROOT", f"{_DATA}/SAG_3D_DESS_v2_full/MRI_Numpy/")
_VITB = os.environ.get("EVK_VITB", f"{_PRE}/vit_base_patch16_224_in21k.pth")


@dataclass
class Config:
    # ---- dữ liệu ----
    csv_path: str = _CSV
    val_csv: str = ""
    test_csv: str = ""
    data_root: str = _MRI_ROOT
    # The historical migration rows use the notebook TorchIO pipeline.  The
    # supplied I-JEPA source has its own R1 input contract and opts into it.
    data_pipeline: str = "legacy_torchio"
    out_dir: str = "./output/baseline_run"
    # pretrained (chỉ ViT/PEFT dùng; CNN 3D train from scratch -> để None)
    pretrained_path: str = _VITB
    ssl_checkpoint: str = ""
    transfer_mode: str = "full"
    unfreeze_last_n: int = 1

    # ---- task ----
    mode: str = "ordinal"
    num_classes: int = 5          # tự set lại theo mode trong __post_init__

    # ---- train ----
    epochs: int = 30
    stop_after_epoch: int = 0      # 0=full; >0 stops early while keeping epochs=30 scheduler
    train_bs: int = 8
    grad_accum_steps: int = 1       # physical microbatches per optimizer update
    eval_bs: int = 4
    num_workers: int = 4
    lr: float = 1e-4
    max_lr: float = 3e-4
    pct_start: float = 0.2
    patience: int = 10
    min_epochs_before_early_stop: int = 25
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    focal_gamma: float = 1.2
    loss_type: str = "focal"       # focal | ce | ordinal_ce | focal_ordinal | coral | corn
    ordinal_weight: float = 1.0
    seed: int = 42
    early_stop_metric: str = "accuracy"   # 'accuracy' | 'kappa' | 'val_loss'
    resume: bool = False
    init_checkpoint: str = ""       # stage-2 init; weights only, no optimizer/scheduler resume
    freeze_adapters_for_prompt: bool = False
    # AMP: bfloat16 trên H100 (KHÔNG dùng float16 -> khỏi GradScaler, dải mũ như FP32).
    # Giảm ~1/2 VRAM activation. LƯU Ý: kết quả KHÁC FP32 -> phải bật/tắt ĐỒNG NHẤT mọi run.
    amp: bool = False

    # tham số riêng của model (mỗi folder tự nhét vào) — không ép kiểu
    model_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in MODE_NUM_CLASSES:
            raise ValueError(f"mode '{self.mode}' không hợp lệ {list(MODE_NUM_CLASSES)}")
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        self.num_classes = MODE_NUM_CLASSES[self.mode]


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Thêm mọi cờ chung. Mỗi model tự thêm cờ riêng của nó rồi build Config."""
    d = Config()
    parser.add_argument("--csv_path", default=d.csv_path)
    parser.add_argument("--val_csv", default=d.val_csv,
                        help="optional separate validation CSV; unified CSV remains the default")
    parser.add_argument("--test_csv", default=d.test_csv,
                        help="optional separate test CSV; unified CSV remains the default")
    parser.add_argument("--data_root", default=d.data_root)
    parser.add_argument(
        "--data_pipeline", choices=["legacy_torchio", "ijepa_r1"],
        default=d.data_pipeline,
        help="Input preprocessing contract; ijepa_r1 matches the supplied I-JEPA source.",
    )
    parser.add_argument("--out_dir", default=d.out_dir)
    parser.add_argument("--pretrained_path", default=d.pretrained_path)
    parser.add_argument("--ssl_checkpoint", default=d.ssl_checkpoint,
                        help="SSL encoder artifact for transfer baselines")
    parser.add_argument("--transfer_mode", choices=["frozen", "partial", "full"],
                        default=d.transfer_mode)
    parser.add_argument("--unfreeze_last_n", type=int, default=d.unfreeze_last_n,
                        help="partial transfer: number of final DenseNet blocks to unfreeze")
    parser.add_argument("--mode", default=d.mode, choices=list(MODE_NUM_CLASSES))
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--stop_after_epoch", type=int, default=d.stop_after_epoch,
                        help="stop after E while retaining the --epochs scheduler horizon")
    parser.add_argument("--train_bs", type=int, default=d.train_bs)
    parser.add_argument(
        "--grad_accum_steps", type=int, default=d.grad_accum_steps,
        help="physical microbatches per optimizer step; default 1 preserves prior behavior",
    )
    parser.add_argument("--eval_bs", type=int, default=d.eval_bs)
    parser.add_argument("--num_workers", type=int, default=d.num_workers)
    parser.add_argument("--lr", type=float, default=d.lr)
    parser.add_argument("--max_lr", type=float, default=d.max_lr)
    parser.add_argument("--pct_start", type=float, default=d.pct_start)
    parser.add_argument("--patience", type=int, default=d.patience)
    parser.add_argument(
        "--min_epochs_before_early_stop",
        type=int,
        default=d.min_epochs_before_early_stop,
        help="do not early-stop before this one-based epoch, even if patience is exhausted",
    )
    parser.add_argument("--grad_clip", type=float, default=d.grad_clip)
    parser.add_argument("--weight_decay", type=float, default=d.weight_decay)
    parser.add_argument("--focal_gamma", type=float, default=d.focal_gamma)
    parser.add_argument("--loss", dest="loss_type", default=d.loss_type,
                        choices=["focal", "ce", "ordinal_ce", "focal_ordinal", "coral", "corn"],
                        help=("training loss; ordinal_ce = CE + expected squared grade distance; "
                              "focal_ordinal = focal + --ordinal_weight * distance penalty"))
    parser.add_argument("--ordinal_weight", type=float, default=1.0,
                        help="weight of squared-distance penalty for focal_ordinal")
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--early_stop_metric", default=d.early_stop_metric,
                        choices=["accuracy", "kappa", "val_loss"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init_checkpoint", default="",
                        help="load overlapping model weights before a fresh optimizer is built")
    parser.add_argument("--freeze_adapters_for_prompt", action="store_true",
                        help="stage 2: train prompt+head only; requires --init_checkpoint")
    parser.add_argument("--amp", action="store_true",
                        help="bật mixed precision bfloat16 (H100). Kết quả khác FP32 -> dùng đồng nhất.")
    return parser


def config_from_args(args, **model_kwargs) -> Config:
    """Dựng Config từ Namespace argparse; model_kwargs = tham số riêng của model."""
    return Config(
        csv_path=args.csv_path, val_csv=getattr(args, "val_csv", ""),
        test_csv=getattr(args, "test_csv", ""), data_root=args.data_root, out_dir=args.out_dir,
        data_pipeline=args.data_pipeline,
        pretrained_path=args.pretrained_path, mode=args.mode,
        ssl_checkpoint=getattr(args, "ssl_checkpoint", ""),
        transfer_mode=getattr(args, "transfer_mode", "full"),
        unfreeze_last_n=getattr(args, "unfreeze_last_n", 1),
        epochs=args.epochs, stop_after_epoch=args.stop_after_epoch,
        train_bs=args.train_bs,
        grad_accum_steps=getattr(args, "grad_accum_steps", 1),
        eval_bs=args.eval_bs,
        num_workers=args.num_workers, lr=args.lr, max_lr=args.max_lr,
        pct_start=args.pct_start, patience=args.patience, grad_clip=args.grad_clip,
        min_epochs_before_early_stop=getattr(
            args, "min_epochs_before_early_stop", Config().min_epochs_before_early_stop
        ),
        weight_decay=args.weight_decay, focal_gamma=args.focal_gamma, seed=args.seed,
        loss_type=getattr(args, "loss_type", "focal"),
        ordinal_weight=getattr(args, "ordinal_weight", 1.0),
        early_stop_metric=args.early_stop_metric, resume=args.resume,
        init_checkpoint=args.init_checkpoint,
        freeze_adapters_for_prompt=args.freeze_adapters_for_prompt,
        amp=getattr(args, "amp", False),
        model_kwargs=model_kwargs,
    )
