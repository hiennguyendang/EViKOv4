# baselines/ — notebook baseline đã refactor thành src + scripts

Chuyển các notebook `code/*.ipynb` (mỗi cái 1 phương pháp) thành **folder có `src/` + `scripts/`**,
dùng chung một khung train/eval để tái lập **bảng so sánh trong paper** (KL grade, 5 lớp ordinal).

## Ý tưởng
Mọi notebook chỉ khác nhau ở **kiến trúc model**; toàn bộ data pipeline, vòng lặp train,
checkpoint/resume, metric (acc/QWK/MAE/off-by-one), eval đầy đủ là **giống hệt**. Nên:

- `common/` — khung dùng chung (KHÔNG lặp lại ở từng folder).
- `<model>/src/model.py` — kiến trúc của riêng model đó + `build_model(cfg)`.
- `<model>/train.py` + `<model>/scripts/train.sh` — entrypoint mỏng.

```
baselines/
  common/          config.py data.py metrics.py checkpoint.py engine.py viz.py runner.py
  densenet/  resnet18/  mobilenetv2/  efficientnet/  vit/     <- full fine-tune backbone
  vpt/  adaptformer/  evp/  ssf/  dvpt/  convpass/  lora/      <- PEFT trên ViT-B frozen
  swin/  denseswin2/  densetransformer/  eviko_v3/            <- biến thể transformer / v3 nhóm
```

## Chạy 1 model
```bash
cd /network-volume/hieupt-data/evk/code/baselines
source /network-volume/hieupt-data/cvpt-venv/bin/activate
bash densenet/scripts/train.sh                 # dùng OUT mặc định
bash vpt/scripts/train.sh /path/out --seed 42  # OUT tuỳ chọn + cờ thêm
# hoặc trực tiếp:
python -m densenet.train --out_dir ../../output/baselines/densenet --mode ordinal --epochs 30
```
Kết quả mỗi run: `<out_dir>/best.pt`, `last.pt` (resume), `training_log.txt`, `training_curves.png`,
`meta.json`, và `test_evaluation/test_metrics.json` (+ confusion, per-class csv).

## Chạy nhiều model

`run_all.sh` là launcher lịch sử đã được loại bỏ. Hãy gọi trực tiếp
`<model>/scripts/train.sh` cho từng model để command và output directory được
ghi rõ trong manifest của run.

## Task / số lớp
`--mode ordinal` (5 lớp KL 0..4, MẶC ĐỊNH, khớp bảng paper) | `diagnosis` (3) | `detection` (2).
Notebook gốc để lung tung (diagnosis/detection tuỳ lần chạy cuối) — ở đây chuẩn hoá về `ordinal`.

## Data / pretrained (mặc định trong common/config.py)
- CSV: `/network-volume/hieupt-data/data/unified_xray_mri_label.csv` (cột `mri_path`, `kl_grade`, `subset`)
- MRI npz: `/network-volume/hieupt-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/`
- ViT-B in21k: `/network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth`
Đổi bằng `--csv_path/--data_root/--pretrained_path` hoặc sửa `common/config.py`.

## GOTCHA giữ nguyên từ notebook
FocalLoss nhận **xác suất** → `runner` tự `Softmax(logits)` trước khi tính loss. Model chỉ trả logits.
