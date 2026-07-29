# SPEC — convert 1 notebook -> 1 folder baseline

Bạn chuyển **PHẦN MODEL** của một notebook thành folder `baselines/<folder>/` dùng khung train chung.
KHÔNG copy lại data/engine/checkpoint/metric — đã có sẵn ở `baselines/common/`.

## Khung chung đã có (KHÔNG sửa) — `baselines/common/`
- `config.Config`: dataclass. Field quan trọng: `num_classes` (tự set theo `mode`), `pretrained_path`,
  `model_kwargs` (dict tham số riêng của model), + train hyperparams.
- `runner.run(build_model, cfg, model_name, measure_mem=False)`: chạy full train->eval->ghi test_metrics.json.
- Data: MRI-only `.npz` -> tensor `(B,1,D,H,W)` với D≈120,H=W≈160. Nhãn theo `cfg.num_classes`.
- GOTCHA: FocalLoss nhận **xác suất** — runner tự Softmax(logits). Model chỉ cần trả **logits** shape `(B, num_classes)`.

## Bạn phải tạo 3 file trong `baselines/<folder>/`
1. `src/model.py` — copy KIẾN TRÚC model **nguyên văn** từ notebook dump. Bắt buộc có:
   ```python
   def build_model(cfg):
       # dùng cfg.num_classes cho số lớp, cfg.pretrained_path cho weight ViT (nếu có),
       # cfg.model_kwargs.get(...) cho hyperparam riêng. Set requires_grad/freeze ĐÚNG như notebook.
       return model   # nn.Module, forward(x)-> logits (B, num_classes)
   ```
   - Bỏ mọi hằng số notebook (NUM_CLASSES/MODE/save_dir global). Thay `NUM_CLASSES` -> `cfg.num_classes`.
   - Thay path pretrained hard-code -> `cfg.pretrained_path`.
   - PEFT/ViT: copy luôn cả class ViT base (self-contained, đừng import chéo folder khác).
   - Giữ nguyên logic freeze (`freeze_vit`, `requires_grad=False`, unfreeze adapter/prompt...).
2. `train.py` — COPY y hệt `baselines/densenet/train.py`, đổi:
   - tên model trong `run(build_model, cfg, "<name>")`
   - thêm `p.add_argument` cho hyperparam riêng, truyền vào `config_from_args(args, key=val, ...)`.
3. `scripts/train.sh` — COPY `baselines/densenet/scripts/train.sh`, đổi module `-m <folder>.train` + OUT path.

## Tham chiếu sẵn (ĐỌC trước khi viết)
- CNN full-finetune mẫu: `baselines/densenet/src/model.py` + `train.py` + `scripts/train.sh`.
- ViT-B 3D base (dùng cho MỌI PEFT): `baselines/vit/src/model.py` — có sẵn class VisionTransformer,
  Attention, FeedForward, Transformer, `load_pretrain` (inflate in21k 2D->3D). PEFT copy cái này rồi chèn module.

## Notebook dump (chỉ đọc phần model, bỏ phần train/eval trùng)
Thư mục dump: `/tmp/claude-0/-network-volume-hieupt-data-evk/bd07acfc-3ccf-4342-b425-36c6a26121e7/scratchpad/nbdump/<nb>.py`
Phần MODEL nằm giữa marker `#%%----` sau CustomDataset/dataloader (~dòng 190) tới ngay trước `criterion = FocalLoss`
(chỗ `model = ...(...)` là cách notebook khởi tạo — dịch thành `build_model`).

## Smoke test BẮT BUỘC (CPU, ẩn GPU) — chạy và đảm bảo PASS
```bash
cd /network-volume/hieupt-data/evk/code/baselines
source /network-volume/hieupt-data/cvpt-venv/bin/activate
CUDA_VISIBLE_DEVICES="" python -c "
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'<folder>')
from common.config import Config
from src.model import build_model
import torch
# ViT/PEFT: giữ dim=768/depth=12 nhưng thu nhỏ không gian cho nhanh
cfg=Config(mode='ordinal', pretrained_path='/network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth',
           model_kwargs=dict(image_size=32, frames=24))  # CNN thì bỏ model_kwargs
m=build_model(cfg)
ntr=sum(p.numel() for p in m.parameters() if p.requires_grad)
x=torch.randn(2,1,24,32,32)   # CNN: dùng (2,1,64,64,64)
y=m(x); print('OUT',tuple(y.shape),'TRAINABLE',f'{ntr:,}')
assert y.shape==(2,cfg.num_classes)
print('SMOKE OK')
"
```
CNN (densenet/resnet/mobilenet/efficientnet): input `(2,1,64,64,64)`, không truyền model_kwargs image_size/frames.
ViT/PEFT: input `(2,1,24,32,32)` + `model_kwargs=dict(image_size=32,frames=24)` để `build_model` dựng ViT nhỏ.
=> `build_model` PHẢI đọc image_size/frames/dim/depth từ `cfg.model_kwargs` (có default = giá trị thật của notebook).

## Báo cáo trả về (ngắn)
- Đã tạo file nào, số trainable param in ra, SMOKE OK/không, và bất kỳ điểm nào bạn phải sửa khác notebook.
