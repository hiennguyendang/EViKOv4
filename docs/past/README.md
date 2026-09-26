# Now — tài liệu hiện hành

Đọc theo thứ tự:

1. [`PROJECT_STATE.md`](PROJECT_STATE.md) — trạng thái tổng thể, protocol và process hiện tại.
2. [`HUNGPH_LIVE_RESULTS.md`](HUNGPH_LIVE_RESULTS.md) — bảng kết quả tự động; CSV ở cùng thư mục.
3. [`DAVPT_3DINO_W24_SWEEP_AND_CHECKPOINT_ARTIFACTS.md`](DAVPT_3DINO_W24_SWEEP_AND_CHECKPOINT_ARTIFACTS.md)
   — kiến trúc, run plan và artifact của sweep đang chạy.
4. [`DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`](DAVPT_3DINO_W24_SELECTION_PROVENANCE.md) — provenance quyết
   định của sweep.
5. [`REPRODUCIBILITY_QUALIFICATION_PROTOCOL_20260820.md`](REPRODUCIBILITY_QUALIFICATION_PROTOCOL_20260820.md)
   — gate kiểm định tái lập trước mọi quyết định chọn model.

Tài liệu hỗ trợ còn giá trị:

- [`3DINO_DECISION4_ANALYSIS.md`](3DINO_DECISION4_ANALYSIS.md): phân tích anchor native-3DINO W24.
- [`DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md`](DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md): đối chiếu
  DA-VPT paper với code dự án.
- [`REPRODUCIBILITY_AND_DAVPT_BATCH.md`](REPRODUCIBILITY_AND_DAVPT_BATCH.md): repeatability trên cùng server
  và bản chất metric loss ở batch nhỏ.
- [`ORDINAL_LOSS_AND_BATCH_BALANCE_RESEARCH.md`](ORDINAL_LOSS_AND_BATCH_BALANCE_RESEARCH.md): research note
  về ordinal loss và batch composition.
- [`V3_TARGETED_ABLATION.md`](V3_TARGETED_ABLATION.md) và
  [`V3_V4_BRIDGE_ABLATION.md`](V3_V4_BRIDGE_ABLATION.md): evidence ablation dùng để diễn giải anchor.

Không đưa tài liệu từ `../past/` trở lại source hiện hành nếu chưa kiểm lại với command, artifact và source
đang chạy.

## 20GB migration note

See [`20GB_PROTOCOL_MIGRATION_DECISION_20260917.md`](20GB_PROTOCOL_MIGRATION_DECISION_20260917.md)
for the startup gate, rerun scope and multi-seed priorities.
