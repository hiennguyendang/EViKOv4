# ENV — môi trường & tái lập (reproducibility)

## Môi trường hiện tại (đo trực tiếp từ `mri_venv`, 2026-07-27)
| thành phần | giá trị |
|---|---|
| OS | Linux (kernel 5.15) |
| Python | 3.10.12 |
| PyTorch | 2.3.1+cu121 |
| CUDA (torch build) | 12.1 |
| cuDNN | 8.9.2 (8902) |
| GPU | NVIDIA H100 80GB HBM3, **MIG 3g.40gb** |
| NVIDIA driver | 550.54.15 |
| NumPy / TorchIO / scikit-learn | 1.26.4 / 0.21.0 / 1.7.2 |
| venv | `/network-volume/hungph-data/mri_venv` |
| CPU quota | 8 (`cpu.max=800000/100000`; `nproc=128` là host view) |

Các server 20GB/40GB đều dùng kiến trúc Hopper, nên MIG size tự nó không phải lời giải thích
đầu tiên cho lệch Accuracy. Tuy vậy, không được suy từ đó rằng hai run chắc chắn giống số học:
execution concurrency, kernel nondeterminism, environment và input stream vẫn phải được audit.

## Dựng lại môi trường
```bash
python3.10 -m venv myenv && source myenv/bin/activate
pip install --upgrade pip
# torch phải cài từ index cu121 (không có trên PyPI mặc định):
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 torchaudio==2.3.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```
- `requirements.txt` — bộ pin tối thiểu ĐỦ để chạy `baselines/` (chỉ các gói code thật sự import:
  torch, torchio, einops, focal-loss-torch, numpy, pandas, scipy, scikit-learn, Pillow, matplotlib, seaborn, tqdm).
  Lưu ý: notebook gốc có `import timm`/`pywt` nhưng code đã trích KHÔNG dùng → không cần.
- `requirements-lock.txt` là snapshot cũ và hiện **không khớp** `pip freeze` của `mri_venv`
  (SHA256 khác). Không được dùng nó để tuyên bố tái lập bit-level; cần xuất lock mới kèm run manifest.

## Checklist reproducibility tối thiểu
1. **Cùng env** — dựng từ `requirements(-lock).txt` ở trên (torch/cuDNN/numpy cùng version).
2. **Cùng seed** — `--seed 42` (mặc định). `seed_everything` set py/np/torch/cuda + `cudnn.deterministic=True`, `benchmark=False`.
3. **Cùng num_workers** — augment torchio phụ thuộc RNG mỗi worker (`base_seed + worker_id`); đổi NW → đổi ảnh augment → đổi kết quả. Giữ `--num_workers 8` (hoặc giá trị cố định) trên MỌI máy.
4. **Cùng batch size** — giữ `--train_bs 8` mọi nơi. Đổi bs đổi thống kê BatchNorm (CNN) + nhiễu gradient → lệch thật.
5. **Cùng precision** — protocol hiện tại dùng **BF16 AMP** cho mọi run trong bảng hungph.
6. **Cùng execution condition** — ghi rõ solo/dual, CPU quota, companion workload và resume hay continuous.
7. **Cùng source/data/pretrain hash** — tên folder hoặc lời xác nhận “đã copy” không đủ.
8. **Cùng deterministic flags** — cuDNN flags hiện đã set, nhưng strict deterministic algorithms và
   `CUBLAS_WORKSPACE_CONFIG` chưa bật; xem audit chi tiết bên dưới.

Không được hứa “kết quả gần như khít” chỉ từ checklist cấu hình. Phải so hash/batch/trajectory thực tế
và sau đó xác nhận kết luận qua nhiều seed.

## Ghi chú
- Môi trường đang chạy thực tế là NumPy 1.26.4 + PyTorch 2.3.1+cu121, không phải NumPy 2.2.6.
- Muốn kết quả tuyệt đối tất định hơn nữa có thể thêm `torch.use_deterministic_algorithms(True)` vào
  `common/engine.py::seed_everything`, nhưng vài op sẽ báo lỗi/không có kernel → hiện KHÔNG bật để tránh vỡ.
- Audit đầy đủ và thiết kế DA-VPT batch/memory: `docs/now/REPRODUCIBILITY_AND_DAVPT_BATCH.md`.
