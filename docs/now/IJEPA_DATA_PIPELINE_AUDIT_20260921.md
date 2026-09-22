# I-JEPA downstream data-pipeline audit — 2026-09-21

## Kết luận

Pipeline I-JEPA trong queue migration cũ sai đáng kể so với source được cung
cấp tại `docs/3d_mri_pretraining_zoo`. Queue cũ dùng pipeline TorchIO chung:
`RescaleIntensity(0,1)` và affine/flip cộng thêm một trong noise, bias field,
blur, motion hoặc gamma. Source I-JEPA R1 dùng:

```text
train: ForegroundZScore -> RandomResizedCrop3D(scale 0.5..1.0) -> RandomFlip3D(axis -3)
eval:  ForegroundZScore
```

Đây là khác biệt về phân phối đầu vào của encoder đã pretrain, đủ nghiêm
trọng để không dùng kết quả I-JEPA cũ làm kết luận.

## Các phần đã kiểm tra

- `target_encoder` của checkpoint có 149 keys và load strict thành công.
- ViT hiện tại được so với `src.models.vision_transformer.vit_base` của source
  trên cùng checkpoint/input: cùng shape, pooled output lệch tối đa khoảng
  `1e-6` (full token output khoảng `1e-5`, do SDPA), không phải lỗi kiến trúc.
- Unified CSV hiện tại khớp toàn bộ các row `in_unified=True` trong các split
  của source; không đổi split hoặc nhãn.
- Bản copy transform mới được so với `src.transforms.make_transforms` trên
  cùng input và RNG: eval và train đều `max_diff=0`.

## Thay đổi

- Thêm `ijepa_r1` pipeline tại `code/baselines/ijepa/data.py`.
- `common.data` chọn pipeline theo `Config.data_pipeline`; các baseline cũ
  vẫn mặc định `legacy_torchio`.
- I-JEPA script ghi rõ `--data_pipeline ijepa_r1` và lưu giá trị này trong
  `meta.json`.
- Tránh copy lại tensor toàn volume trong `CustomDataset` khi transform đã
  trả về tensor.
- Artifact cũ được giữ nguyên tại
  `output/migration_20gb_20260917/`; re-audit chạy riêng tại
  `output/migration_20gb_20260917/ijepa_r1/`.

## Queue re-audit

Queue mới chạy lại từ `ijepa_linear_seed42`, sau đó round-robin các I-JEPA
variant/seed theo thứ tự đã chốt. Watcher và bảng riêng:

- `code/run_migration_ijepa_r1_reaudit.sh`
- `docs/now/HUNGPH_LIVE_RESULTS_20GB_IJEPA_R1.md`

Các giá trị migration còn lại giữ nguyên: physical train B8, eval B4, BF16,
train workers 4, eval workers 2, focal gamma 1.2, Adam/OneCycle, 30 epoch và
patience 10.
