# Controlled bridge: DenseTransformer/EViKO-v3 → EViKO-v4

Ngày chốt: 2026-07-24. Server: `hungph`. Protocol: `code/PROTOCOL.md`.

## Mục tiêu

Các kết quả cũ đổi đồng thời backbone, dense bus, bottleneck, convolution,
activation, dropout và patch inflation. Vì vậy chúng không thể quy chênh lệch
cho 3DINO hay cho một thành phần v4 cụ thể.

Bridge này giữ nguyên ViT-B/ImageNet-21k, data split, augmentation, optimizer,
Focal loss, batch thật 8, BF16, NW8 và seed 42. Điểm xuất phát B0 là
`baselines/densetransformer`, sau đó mỗi stage tích lũy đúng một thay đổi.

## Các stage

| Stage | Thay đổi duy nhất so với stage trước | Cấu hình sau thay đổi |
|---|---|---|
| B0 | Mốc đã chạy | center-weighted + RGB sum; all-token concat; two-stage down; single Conv3D; legacy activation; post-dropout bus; dropout 0.3 |
| B1 | Đổi vị trí lấy bus | bus lấy bottleneck trước dropout |
| B2 | Đổi activation placement | QuickGELU sau down; bỏ activation bao quanh Conv3D |
| B3 | Đổi convolution | tổng ba Conv3D kernel 3, dilation 1/2/3 |
| B4 | Loại CLS khỏi dense history | bus chỉ mang 1000 patch tokens |
| B5 | Đổi bottleneck projection | một Linear trực tiếp về `dp=16` |
| B6 | Đổi dense mixing | learned weighted sum, softmax trên mọi layer trước |
| B7 | Đổi regularization | adapter dropout 0.3 → 0.1 |
| B8 | Đổi patch inflation | center-weighted/RGB-sum → uniform-depth/RGB-mean như v4 ViT-B loader |

Output:

`output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/bridge_v3_to_v4/`

Scheduler:

`code/run_v3_v4_bridge.sh`

Kết quả tự động được nhập vào:

- `docs/now/HUNGPH_LIVE_RESULTS.md`
- `docs/now/HUNGPH_LIVE_RESULTS.csv`

## Cách đọc

Với metric \(m\), đóng góp quan sát của stage \(k\):

\[
\Delta_k = m(B_k)-m(B_{k-1})
\]

Đây là đường ablation tích lũy nên \(\Delta_k\) là tác dụng có điều kiện trên
các thay đổi trước đó, không phải main effect độc lập trong một full-factorial
design. B8 được dùng để kiểm tra độ khớp với control `v4_vitb_full_weighted_sum`;
nếu còn chênh đáng kể thì vẫn còn khác biệt implementation/trainer cần truy tiếp.

Các VPT run chưa hoàn tất được pause để dành hai GPU slot cho bridge. Artifact
dở dang được giữ nguyên, không dùng làm kết quả hoàn tất.
