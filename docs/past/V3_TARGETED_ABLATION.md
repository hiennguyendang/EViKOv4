# Targeted ablation trên DenseTransformer/EViKO-v3 tốt nhất

Ngày tạo: 2026-07-25. Server: `hungph`. Protocol: `code/PROTOCOL.md`.

## Mốc cố định

Tất cả run bắt đầu từ đúng cấu hình DenseTransformer B0 đã cho kết quả tốt nhất:

- ViT-B/ImageNet-21k, inflate `center_weighted`, RGB reduction `sum`;
- pre-adapter `conv_channel`, post-adapter `conv_spatial`;
- dense concat trên toàn bộ token, window 12;
- two-stage down-projection, single Conv3D, legacy activation;
- bus sau dropout, adapter dropout 0.3;
- frozen ViT, chỉ học adapter/prompt/head;
- batch thật 8, BF16, NW8, seed 42, 30 epoch.

Không tích lũy các thay đổi B1–B8 của bridge v3→v4.

## Mười ba run

| Run | Thay đổi so với DenseTransformer B0 |
|---|---|
| `v3_ordinal` | Focal → `CE + E[(k-y)^2]` |
| `v3_davpt` | raw VPT-Deep + semantic ML |
| `v3_prebus_noshare` | context prompt từ pre-adapter bus, private up-projection |
| `v3_ordinal_davpt` | ordinal loss + DA-VPT |
| `v3_ordinal_prebus_noshare` | ordinal loss + prebus noshare |
| `v3_prebus_noshare_ml` | prebus noshare + semantic ML trên `P_base` |
| `v3_ordinal_prebus_noshare_ml` | ordinal loss + prebus noshare + semantic ML |
| `v3_control_focal` | control focal không prompt trên source hiện tại; kiểm tra regression so với B0 |
| `v3_ce_control` | CE-only control để tách ảnh hưởng của việc bỏ focal |
| `v3_focal_ord01` | focal + \(0.1\) × squared-distance ordinal penalty |
| `v3_focal_ord025` | focal + \(0.25\) × squared-distance ordinal penalty |
| `v3_3dino_focal` | DenseTransformer-style dense concat với backbone 3DINO, focal |
| `v3_3dino_ordinal` | cùng run trên nhưng dùng ordinal-CE |

> Hai run `v3_3dino_*` dùng harness backbone-agnostic hiện có (`eviko_conv`) với
> dense full/concat để thay backbone 3DINO. Chúng là controlled backbone runs
> cùng protocol, nhưng không byte-identical với `baselines/densetransformer`
> (v3 gốc hard-code ViT-B/768 và 12 block; 3DINO là 1024/24 + LayerScale).

Scheduler: `code/run_v3_targeted_ablation.sh`.

Output:

`output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_targeted_ablation/`

Kết quả được tự động nhập vào `docs/now/HUNGPH_LIVE_RESULTS.md` và `.csv`.

## Quy ước DA-VPT và ML

- `M=5`, `C=5`, phù hợp nhánh limited-class của DA-VPT. Vì `M=C`, k-means
  class representations có nghiệm một class/prompt; cập nhật semantic centroid
  vẫn được thực hiện nhưng không tạo phép nén class như trường hợp `M<C`.
- Class representations là trung bình final `[CLS]` được gom bằng ground-truth.
  Có một pre-pass trước train và cập nhật lại sau mỗi epoch.
- Metric guidance chỉ đặt tại block cuối, theo cấu hình thường tốt nhất trong
  Figure 4a của DA-VPT; `beta=lambda=0.05`.
- `prebus_noshare` lấy context từ output pre-adapter cùng block. Với dense-concat
  B0, output này đã phụ thuộc toàn bộ dense history trước đó. Prompt được chèn
  vào MHSA của block đó rồi bị bỏ sau MHSA.
- Với `_ml`, proxy của prebus là `P_base` tĩnh theo layer; phần patient-conditioned
  delta không được dùng làm class identity.

Các run này là ablation trên kiến trúc DenseTransformer của nhóm, không phải
reproduction độc lập của toàn bộ pipeline/benchmark trong bài DA-VPT.
