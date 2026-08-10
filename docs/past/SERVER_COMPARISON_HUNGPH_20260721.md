# Server comparison record: hungph vs server 20 (hieupt)

**Ngày ghi:** 2026-07-21  
**Mục đích:** giữ lại toàn bộ trạng thái của hungph và các giả thuyết về chênh lệch kết quả, để đối chiếu khi có lại quyền vào server 20. Nếu không lấy lại được server 20 trong 8 ngày, các run kiểm soát trên hungph vẫn đủ để hoàn tất phần thực nghiệm; việc đối chiếu server 20 khi đó chỉ còn là điều tra nguyên nhân.

## 1. Kết luận tạm thời

Protocol, seed và các đường dẫn chạy hiện tại đã được cố định, nhưng chưa có bằng chứng rằng hai server giống nhau **từng byte** về data, source và môi trường. Hơn nữa, protocol hiện tại không đảm bảo tái lập bit-for-bit: code chỉ bật `cudnn.deterministic=True`/`benchmark=False`, chưa bật `torch.use_deterministic_algorithms(True)` và chưa đặt `CUBLAS_WORKSPACE_CONFIG`.

Giả thuyết ưu tiên hiện tại:

1. CUDA/kernel không hoàn toàn deterministic; khác MIG slice và chạy đồng thời có thể làm sai khác nhỏ.
2. DenseNet có BatchNorm và full fine-tune, nên khuếch đại sai khác nhỏ thành validation curve khác đáng kể.
3. Data/source của server 20 chưa được xác minh bằng hash; “đã copy source” và “cùng tên/số file” chưa đủ.
4. `num_workers` là một nguồn thay đổi dữ liệu augmentation: đổi NW 4→8 trước đây đã làm test accuracy lệch 2.87%.
5. Có một số bất nhất giữa tài liệu cũ và trạng thái thật; cần ghi nhận, không được coi tài liệu cũ là fingerprint của run.

Bằng chứng hiện có không giống lỗi protocol lớn: VPT `raw+ML` ba epoch đầu trên hai server gần như khớp, còn DenseNet trên chính server 20 cũng đã có validation dao động mạnh giữa các epoch.

## 2. Hungph hiện tại — fingerprint đã đo

### Máy và tài nguyên

| mục | giá trị |
|---|---|
| hostname | `nb-411e9d76-247f-4d2a-a57a-d5e6a7cffa2a-65b79b95fb-sjgt6` |
| GPU vật lý | NVIDIA H100 80GB HBM3 |
| MIG theo `nvidia-smi -L` | `3g.40gb`, 60 SM theo bảng NVML |
| PyTorch device string | `NVIDIA H100 80GB HBM3 MIG 4g.40gb` (tên này lệch với `nvidia-smi`, cần ghi nhận) |
| VRAM PyTorch | 42,278,584,320 bytes (~39.375 GiB) |
| CPU cgroup | `cpu.max=800000 100000` → quota 8 CPU; `nproc` nhìn thấy 128 là view của host |
| CUDA build | 12.1 |
| cuDNN | 8.9.2 (`8902`) |

### Python và package

Venv chính: `/network-volume/hungph-data/mri_venv`, Python 3.10.12.

| package | phiên bản trong venv chính |
|---|---:|
| torch | 2.3.1+cu121 |
| torchvision | 0.18.1+cu121 |
| torchaudio | 2.3.1+cu121 |
| numpy | 1.26.4 |
| torchio | 0.21.0 |
| pandas | 2.3.3 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| einops | 0.8.1 |
| Pillow | 12.0.0 |
| matplotlib | 3.10.8 |
| seaborn | 0.13.2 |
| tqdm | 4.67.2 |

Run đối chiếu đang chạy bằng overlay:
`/network-volume/hungph-data/evk_runtime/protocol_site` trong `PYTHONPATH`, với `numpy==2.2.6` và `tqdm==4.67.1`, để khớp các pin chính trong requirements/protocol. Các package training chính khác vẫn lấy từ `mri_venv`. Vì vậy khi báo cáo run phải ghi rõ “overlay protocol_site”, không chỉ ghi tên venv.

### Data và checkpoint

| mục | đường dẫn / fingerprint hungph |
|---|---|
| CSV | `/network-volume/hungph-data/data/unified_xray_mri_label.csv` |
| CSV SHA256 | `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a` |
| MRI NPZ root | `/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/` |
| số NPZ | 9,444 |
| 3DINO checkpoint | `/network-volume/hungph-data/pretrained/3dino_vit_weights.pth` |
| checkpoint SHA256 | `b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695` |

Chưa có hash tương ứng từ server 20. Đặc biệt cần hash manifest tất cả NPZ theo đường dẫn tương đối + SHA256 nội dung; chỉ so số file hoặc CSV filename là chưa đủ.

### Source

Workspace này **không phải git checkout** (`git rev-parse HEAD` thất bại), nên hiện không có commit ID để đối chiếu. Source fingerprint tạm thời tại ngày ghi được tạo bằng:

```bash
find code -type f \( -name '*.py' -o -name '*.md' -o -name '*.sh' \
  -o -name '*.json' -o -name '*.yaml' -o -name '*.yml' \) -print0 \
  | sort -z | xargs -0 sha256sum | sha256sum
```

Kết quả: `63c10e1ec3e0ec8f39f1c1b0542b6a7fe26c7facfa0c2bf8126fe6d741716c94` trên 115 file. Đây là fingerprint của cả file Markdown/script/config; khi đối chiếu nên tạo thêm fingerprint chỉ `.py` và lưu danh sách từng file để thấy file nào khác.

## 3. Run đối chiếu đang/đã chạy trên hungph

Root output:
`output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/`

### DenseNet

Log/output: `baselines/densenet/`.

```text
python -m densenet.train \
  --csv_path /network-volume/hungph-data/data/unified_xray_mri_label.csv \
  --data_root /network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/ \
  --out_dir output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/baselines/densenet \
  --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 \
  --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 --grad_clip 1 \
  --weight_decay 0 --focal_gamma 1.2 --seed 42 \
  --early_stop_metric accuracy --amp
```

### EViKO v4 `v4x_vpt_raw_ml`

Root output: `eviko_v4/v4x_vpt_raw_ml/`.

Protocol flags: batch thật 8, `grad_accum=1`, BF16 AMP, `num_workers=8`, seed 42, 30 epochs, Adam `lr=1e-4`, OneCycle `max_lr=3e-4`, `pct_start=.2`, focal gamma 1.2, `weight_decay=0`, early stop theo accuracy, `--use_vpt --vpt_mode raw --use_ml --ml_beta .05 --ml_lambda .05`.

Hai job được khởi chạy song song vì slice hiện tại là 40GB; tổng VRAM quan sát được khoảng 25GB và không OOM. Tuy nhiên việc chạy song song không phải run kiểm soát deterministic; cần có các run tuần tự sau đó.

### Snapshot kết quả để giữ mốc

Snapshot lúc ghi nhận: DenseNet hungph đã tới epoch 11 (`val acc=61.96%`, `QWK=0.7352`); VPT đang chạy nên chưa chốt epoch cuối. Các epoch đầu đã thấy trước đó:

| run | hungph | log server 20/hieupt | nhận xét |
|---|---|---|---|
| DenseNet E1 | train acc 41.54%, val acc 38.53%, QWK .3940 | train 40.98%, val 31.78%, QWK .3125 | đã lệch ngay từ E1 nhưng train khá gần |
| DenseNet E6 | val acc 59.14%, QWK .7172 | val 59.63%, QWK .7173 | gần như khớp |
| DenseNet E7 | val acc 45.52%, QWK .4917 | val 34.85%, QWK .3404 | cả hai đều sụt mạnh, cho thấy validation vốn dao động |
| DenseNet E9 | val acc 61.72%, QWK .7486 | val 61.10%, QWK .7400 | lại gần nhau |
| VPT E1–E3 | train loss/acc gần như trùng | gần như trùng | không giống lỗi data/source lớn |
| VPT E4–E5 | hungph hơn khoảng +4.91/+2.34 điểm val acc | — | vẫn cần repeat tuần tự |

Các con số này là mốc chẩn đoán, không phải kết quả cuối cùng của protocol.

## 4. Protocol: cái gì đã khớp, cái gì cần cẩn thận

Đã dùng theo protocol chính: batch 8 thật, BF16 AMP, NW 8, seed 42, 30 epoch/patience 10, Adam/OneCycle, focal gamma 1.2, early-stop accuracy, ML không dùng accumulation.

Nhưng `code/PROTOCOL.md` có các giả định cũ cần đánh dấu:

- File ghi máy là MIG `2g.20gb`, quota 4 CPU; hungph hiện đo được `3g.40gb`, quota 8 CPU.
- File nói “mọi MIG cùng H100 không gây lệch số học”; đây là giả định vận hành, không phải bằng chứng bitwise reproducibility.
- File khuyên không chạy hai run trên một slice; run hiện tại chạy song song vì hungph là slice 40GB. Khi làm thí nghiệm tái lập, phải có một nhánh chạy một job mỗi lần.
- `code/baselines/ENV.md` còn mô tả venv/path của hieupt và có chỗ nói baseline FP32, trong khi protocol hiện hành của run này là BF16. Không dùng ENV.md cũ làm bằng chứng rằng server 20 đã chạy đúng environment hiện tại.
- Baseline và `eviko_conv` đều seed Python/NumPy/Torch/CUDA và đặt cuDNN deterministic, nhưng chưa ép tất cả CUDA op deterministic.
- `eviko_conv/data.py` dùng `persistent_workers` khi NW>0; baseline loader không dùng persistent workers. Đây là khác biệt code path cần giữ nguyên khi so sánh đúng cùng model, không được trộn log giữa hai codebase.

## 5. Các điểm nghi ngờ và cách kiểm chứng

### A. Data khác byte

Chưa thể loại trừ vì không có quyền server 20. Khi có quyền, chạy cùng một script tạo:

```bash
sha256sum /path/unified_xray_mri_label.csv /path/3dino_vit_weights.pth
find /path/MRI_Numpy -type f -name '*.npz' -printf '%P\n' | sort > npz.list
sha256sum npz.list
sha256sum $(cat npz.list) | sha256sum
```

Nếu mount path khác, dùng đường dẫn tuyệt đối và lưu cả `find ... -printf '%P %s\n'` để phát hiện khác size.

### B. Source không cùng snapshot

Server 20 có thể đã chạy source trước một lần copy hoặc source dirty. Khi lấy lại quyền, lưu:

```bash
find code -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > source_py.sha256
find code -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum
find code -type f -name '*.md' -o -name '*.sh' -o -name '*.json' | sort
```

Đối chiếu từng file khác, nhất là `baselines/common/{data,engine}.py`, `densenet/train.py`, `eviko_conv/{data,engine,train}.py`, `ext/vpt.py`, và các launcher.

### C. CUDA không deterministic hoàn toàn

Kiểm tra bằng một smoke test nhỏ, input cố định, `num_workers=0`, cùng seed. Sau đó thử riêng:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

và trong Python (chỉ cho diagnostic):

```python
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

Nếu SDPA phải ép math backend, ghi riêng vì có thể tốn VRAM/không còn tương ứng run production.

### D. CPU/worker/augmentation

Giữ `NW=8` tuyệt đối khi so protocol. Làm thêm một test `NW=0`, không augmentation, để xem chênh lệch còn không. Nếu `NW=0` khớp mà `NW=8` lệch, nghi phạm là worker lifecycle/RNG (`persistent_workers`, thứ tự prefetch, TorchIO random state).

### E. Độ nhạy của mô hình

DenseNet có BatchNorm/full fine-tune nên một sai khác nhỏ ở batch đầu có thể lan rộng; VPT LayerNorm/frozen backbone ít nhạy hơn. Do đó cần so cả **train loss/accuracy epoch 1**, không chỉ best validation.

## 6. Kế hoạch 8 ngày trên hungph

Mục tiêu là có đủ kết quả mà không phụ thuộc server 20:

1. Để DenseNet và `vpt_raw_ml` hiện tại hoàn tất, lưu log, `meta.json`, checkpoint và lệnh launch.
2. Chạy lại từng run một cách tuần tự trên hungph, cùng seed/config, không chạy hai master đồng thời. Đây là phép đo repeatability trong cùng environment.
3. Chạy smoke test 1–3 epoch cho các nhánh chẩn đoán: `NW=0` vs `NW=8`; một job vs hai job; nếu thời gian cho phép deterministic CUDA flags.
4. Chạy các biến thể thực nghiệm chính theo `PROTOCOL.md`, mỗi biến thể một thư mục output riêng, không resume nhầm output cũ.
5. Lập bảng tổng hợp theo run: command, source fingerprint, env versions, data hashes, hardware, epoch metrics, best accuracy/QWK, runtime, OOM/NaN.
6. Khi có quyền server 20, chỉ cần chạy fingerprint + smoke test + một run ngắn; không cần chờ chạy lại toàn bộ nếu các repeat trên hungph đã giải thích được độ dao động.

Queue đã triển khai trên hungph: `code/run_hungph_parallel.sh`. Để có snapshot so sánh trước cuối ngày 27, queue hiện chạy **priority-first**: hoàn tất baseline lõi còn thiếu, hai control ImageNet-v4, rồi 17 v4 quan trọng (mốc full, ordinal/adapter ablation, VPT raw/context, regularization và LoRA). 35 v4 còn lại và 5 baseline phụ đã được đánh dấu deferred, không chiếm slot trong đợt này; sẽ chạy sau khi có lại server 20. Hai control ImageNet dùng ViT-B/ImageNet checkpoint, `dense_mode=full`, lần lượt `dense_mix=weighted_sum` và `dense_mix=concat`. DenseNet hiện tại được tính là baseline đầu tiên; `v4x_vpt_raw_ml` đã chạy xong riêng nên không chạy trùng. Output ImageNet là `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/imagenet_v4/`; output 3DINO-v4 là `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/parallel_v4/`.

Tiêu chí kết luận khi không có server 20: nếu hai lần chạy tuần tự trên hungph đã lệch ở mức tương tự log hieupt, nguyên nhân được xác định là nondeterminism/độ nhạy training chứ không cần quy cho server. Nếu hungph lặp lại gần như khít nhưng vẫn khác log server 20, lúc đó hash data/source/env và MIG profile là bắt buộc.

## 7. Checklist đối chiếu server 20 sau này

- [ ] hostname, GPU/MIG profile, SM, VRAM, `nvidia-smi -L`
- [ ] `cpu.max`, số worker thực tế, có job khác đang chiếm GPU không
- [ ] Python executable và `pip freeze`
- [ ] torch/torchvision/torchaudio/CUDA/cuDNN/NumPy/TorchIO versions
- [ ] CSV SHA256
- [ ] NPZ manifest + content hash
- [ ] pretrained SHA256
- [ ] source `.py` manifest/hash và dirty/uncommitted state
- [ ] exact command line và environment variables (`PYTHONPATH`, `CUBLAS_WORKSPACE_CONFIG`, TF32 flags)
- [ ] `num_workers`, batch thật, AMP/BF16, seed, scheduler, early-stop metric
- [ ] có chạy song song hay không
- [ ] first-batch checksum/logits/loss smoke test
