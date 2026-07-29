# EViKO v4.x — Hiện thực các nâng cấp Adapter (Tier-2/3 + VPT)

> Hiện thực TẤT CẢ mục còn tồn trong [EVIKO_ADAPTER_UPGRADES.md](EVIKO_ADAPTER_UPGRADES.md) (Tier-1 đã xong
> trước; đây là **Tier-2 M1–M5, Tier-3 A1–A4**) + bản **VPT** theo [EVIKO_V4_VPT_DESIGN.md](EVIKO_V4_VPT_DESIGN.md).
> **Tất cả OPT-IN, mặc định TẮT** → lõi dense (`config`/`adapters`/`dense` + **7 unit-test PASS**) và mọi run
> cũ KHÔNG đổi hành vi. Không fork code — mỗi "version" là 1 nhóm flag + module trong `eviko_conv/ext/`.
> Mốc: v3 SOTA acc 65.71%. Cập nhật kết quả ở [EVIKO_V4_LIVE_RESULTS.md](EVIKO_V4_LIVE_RESULTS.md).

## Bản đồ version → flag → file

| Ver | Ý tưởng (nguồn) | Flag `python -m eviko_conv.train …` | Module mới | Param |
|---|---|---|---|---|
| **v4.1** M1 ARC | share down/up mọi layer + coeff per-layer (đối chứng "share weight" vs DenseBus "fuse feature") | `--adapter_variant arc` | `ext/arc.py` | **↓ mạnh** (6.5K vs 38K/branch) |
| **v4.2** M4 LoRA-hybrid | LoRA rank-thấp trên Q/V của MHSA frozen, bổ trợ nhánh conv | `--use_lora [--lora_rank r --lora_targets q,v]` | `ext/lora.py` | +depth·2·r·dim |
| **v4.3** A1 Tri-plane | nhánh global 3 mặt trực giao (axial/coronal/sagittal) song song conv 3D | `--conv_extra triplane` | `ext/triplane.py` | +vừa |
| **v4.4** A2 Freq-gated | Multi-Frequency Gated Conv (3D DCT → gate theo tần số → iDCT) | `--conv_extra freqgate` | `ext/freqconv.py` | +vừa |
| **v4.5** VPT | Context-Aware Visual Prompting sinh từ bottleneck/DenseBus | `--use_vpt --vpt_ctx {densebus,local,both}` | `ext/vpt.py` | +~35–65K |
| M2 | Sparse/Inter-FI framing | (đã có) `--dense_mix concat` vs `weighted_sum` | — | ~0 |
| M3 | RepAdapter merge | (infer) `conv.reparameterize()` sẵn có; Linear-merge = backlog | — | 0 |
| **M5** Ensemble | trung bình xác suất nhiều run khác inductive bias | `python -m eviko_conv.ext.ensemble --runs …` | `ext/ensemble.py` | 0 (post-hoc) |
| **A3** 1-bit quantize | quantize adapter → 1-bit, đo mất mát | `python -m eviko_conv.ext.quantize --out_dir … --bits 1` | `ext/quantize.py` | 0 (post-hoc) |
| **A4** Few-shot | K mẫu/lớp cho train (đánh trục "validation mỏng") | `--kshot K` | `data.py` | 0 |

> **A4/A2/A1/M4/M1** map thẳng thành cột "Δcode" trong EVIKO_ADAPTER_UPGRADES.md.

## Chi tiết cơ chế (tóm tắt)

- **v4.1 ARC** (`ext/arc.py::ArcDenseBranch`): 1 bộ `down/conv/attn/up` DÙNG CHUNG mọi layer; mỗi layer chỉ
  học `scale(dp)+shift(dp)` để re-compose bottleneck. `up` zero-init → identity@init. Không dùng DenseBus.
  Interface trùng `DenseBranch` (`.layer/.get_weight_matrix/.reparameterize`). **Story:** param-efficiency +
  "cross-layer *tham số*" vs DenseBus "cross-layer *feature*".
- **v4.2 LoRA** (`ext/lora.py`): `inject_lora_attention` thay `blk.attn.qkv` bằng `LoRAQKV` (qkv frozen + A/B
  rank-thấp trên slice q/v; B zero-init → identity@init). Inject SAU freeze → A/B trainable. Hybrid 2 inductive
  bias (conv + attention-LoRA).
- **v4.3 Tri-plane** (`ext/triplane.py`): pool volume theo D/H/W → 3 mặt 2D → Conv2d → broadcast lại → fuse.
  Bắt ngữ cảnh dài trên MRI anisotropic mà conv local bỏ lỡ. Cộng vào conv trước attn trong `ExtConvAdapter`.
- **v4.4 Freq-gated** (`ext/freqconv.py`): DCT-II tách được theo trục → gate SE theo tần số (sigmoid) → iDCT →
  1×1×1 conv. Tách low-freq (cấu trúc xương) vs high-freq (gai xương/biên) — khớp dấu hiệu KL.
- **v4.5 VPT** (`ext/vpt.py` + hook trong `model.forward`): mỗi layer sinh `M` prompt-token từ context
  (`densebus`=`dense_in` / `local`=bottleneck / `both`), tiêm vào `blk.attn([P;xn])`, bỏ prompt sau đó
  (VPT-deep). `--vpt_static` đóng băng `W_gen` → prompt tĩnh (ablation cô lập phần context-aware). `P_base`+
  `W_gen` zero-init → prompt≈0@init (nhiễu ~0.5% do M token loãng attention; test lõi vẫn xanh vì VPT off mặc định).

## Ràng buộc kỹ thuật đã giữ
- Lõi `config.py`/`adapters.py`/`dense.py` **chỉ THÊM field** (`adapter_variant`,`conv_extra`) — không đổi math.
  7 test `test_dense` PASS. ARC/Ext dùng subclass/interface-parity, KHÔNG sửa lõi.
- Threading: `factory.py`→`model.py`(hook)→`train.py`(CLI+meta)→`viz.py`(rebuild). Resume-safe (mọi module
  nằm trong `state_dict`; `--resume`/`last.pt` hoạt động).
- Identity@init giữ cho mọi biến thể trừ VPT (up zero-init / LoRA-B zero-init).

## Chạy — `run_v4x.sh` (ma trận đầy đủ)
```bash
cd evk/code
MODE=smoke bash run_v4x.sh vpt          # kiểm pipeline nhanh (1 epoch + kshot 2) cho nhóm vpt
bash run_v4x.sh                          # TẤT CẢ nhóm training (arc lora triplane freqgate vpt fewshot combo)
bash run_v4x.sh vpt lora                 # chỉ vài nhóm
bash run_v4x.sh post                     # M5 ensemble + A3 quantize (sau khi đã có best.pt)
MAX=2 bash run_v4x.sh                     # số luồng song song
```
Resume-safe (skip nếu có `test_metrics.json`, mỗi run tự `--resume`). Backbone vit_3dino, bs=4, 30 epoch.
Cuối in bảng SUMMARY đối chiếu 65.71%. Danh sách run: xem trong `run_v4x.sh` (mỗi nhóm 2–8 ablation).

## Ma trận ablation (điểm nhấn để đọc)
- **VPT:** `vpt_static` vs `vpt_local/densebus` = **giá trị của context-aware** so prompt tĩnh; `densebus`
  vs `local` = DenseBus có cho context tốt hơn không (củng cố đóng góp bus).
- **ARC:** `arc` vs `s2_dense_3dino` (full) = share-weight có mất mát không, đổi lại param ↓ mạnh.
- **LoRA:** `lora_only` vs `dense`(conv) vs `dense+lora`(hybrid) = 2 inductive bias cộng hưởng?
- **conv_extra:** `triplane`/`freqgate` vs `full` = nhánh global/tần số có thêm QWK trên MRI anisotropic?
- **few-shot:** k=1/5/10, full vs linear-probe = đường cong data-efficiency (đánh trục reject "validation mỏng").
- **combo/ensemble/quantize:** đẩy số + story efficiency.

*(Cập nhật kết quả thật vào EVIKO_V4_LIVE_RESULTS.md §3–4 khi các run DONE.)*
