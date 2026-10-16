# Tóm tắt phiên làm việc EViKO — 2026-10-10

Tài liệu này gom các yêu cầu, quyết định, lượt chạy và thay đổi code đã trao
đổi trong phiên chat hiện tại. Nó ghi lại trạng thái quan sát được tại thời
điểm cập nhật; manifest, lệnh chạy, log và artifact của từng run vẫn là nguồn
đối chiếu cuối cùng.

## 1. Mục tiêu nghiên cứu và quy ước

EViKO phân loại một MRI gối 3D DESS thành năm mức KL `0–4`. Trong phiên này,
người dùng tập trung vào các nhóm:

- full fine-tune ViT-L pretrained ImageNet;
- PEFT trên native 3DINO ViT-L/24;
- ResNet18 pretrained bằng MoCo rồi linear/partial/full transfer;
- các phép lai giữa DA-VPT B2 và PEFT;
- so sánh DenseBus concat/weighted-sum;
- chuyển ImageNet ViT-L/16 từ 2D sang input 3D.

Các quy tắc đã thống nhất:

- các run dùng `mode r1` / `data_pipeline=ijepa_r1`;
- cùng nhóm nhiều seed giữ cùng worker profile; các nhóm khác worker vẫn có thể
  cùng xuất hiện trong bảng kết quả;
- kết quả mới cập nhật trong
  `docs/now/HUNGPH_LIVE_RESULTS_20GB.md`;
- queue dài chạy tách khỏi SSH và tự tiếp tục theo thứ tự;
- ưu tiên checkpoint được chọn bằng validation; test dùng để đánh giá sau khi
  chọn checkpoint;
- không xóa checkpoint hoặc output cũ vì người dùng tự quyết định phần lưu trữ.

## 2. Data, pretrained và server được ghi nhận

Các lệnh queue 80GB trong workspace dùng các đường dẫn sau:

- CSV R1: `/network-volume/hungph/data/unified_xray_mri_label.csv`
- MRI root: `/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy`
- native 3DINO: `pretrained/3dino_vit_weights.pth`
- ImageNet ViT-L/16: `pretrained/vit_large_patch16_224_orig_in21k.bin`
- output hiện tại: `output/server_80gb_20261008/`

CSV R1 được xác nhận theo split `5,698 train / 815 validation / 1,636 test`,
tổng cộng **8,149** volume. Đây là nguồn trả lời cho câu hỏi trong phiên về
Canonical 8.149 hay 9.444; lệnh run và manifest của queue là chỗ cần dùng khi
đối chiếu một run cụ thể.

Server là H100 80GB, chạy dưới giới hạn CPU cgroup khoảng 8 CPU. Native 3DINO
dùng SDPA. Lệnh queue đang chạy mặc định lấy `python3`; lần kiểm tra trong
workspace cho thấy `/usr/bin/python3`, PyTorch `2.4.0a0+3bcc3cddb5.nv24.07`,
CUDA `12.5`, GPU H100 khả dụng. Script cho phép đặt interpreter khác qua
`EVK_80GB_PYTHON`. Vì quy tắc provenance ưu tiên command và manifest thực tế,
cần xem `command.txt` và `run_manifest.json` của từng run nếu runtime khác.

Protocol supervised R1 trong queue dùng physical batch 8, evaluation batch 4,
BF16, 30 epoch horizon, patience 10, focal gamma 1.2, Adam `lr=1e-4`, OneCycle
max LR `3e-4`, clip 1, validation Accuracy để early stop/selection. Queue hậu
PEFT cấu hình 8 train workers và 4 eval workers. MoCo pretrain dùng 100 epoch,
seed 42; downstream transfer tái sử dụng encoder checkpoint từ run MoCo đó.

## 3. Diễn tiến yêu cầu và quyết định

1. Người dùng yêu cầu đọc toàn bộ Markdown trong `docs/now/`, đặc biệt các file
   `80GB_`, rồi liệt kê điều cần kiểm tra trên server: đường dẫn data ở folder
   cha, pretrained, thư viện, CPU/VRAM, protocol và thứ tự chạy.
2. Người dùng chọn chạy protocol test trước, hỏi số worker phù hợp, yêu cầu bổ
   sung FFT cho ViT-L/3DINO nếu thiếu, và ghi kết quả vào file live results.
   Sau đó yêu cầu chạy 10 run FFT và để queue tự thực thi nền.
3. Người dùng chuyển sang full fine-tune ViT-L ImageNet với năm seed, chạy tách
   SSH; sau đó yêu cầu PEFT chạy tiếp và tìm cách song song. Các trao đổi sau
   chốt rằng PEFT native 3DINO gồm đủ method, không bỏ SSF/ConvPass, mode R1,
   seed 42–46.
4. Trong lúc queue PEFT được điều chỉnh, người dùng nhiều lần hỏi log đứng yên,
   run nào đang chạy và chọn cách chạy trio/pair. Yêu cầu vận hành cuối cùng là
   queue tự chạy tách SSH, đủ seed, và cập nhật cùng live results file.
5. Người dùng hỏi data là Canonical 8.149 hay 9.444; split trong CSV R1 được
   ghi nhận là 8.149 volume.
6. Người dùng hỏi về ResNet MoCo trong workspace. Code audit xác nhận có
   ResNet18 3D MoCo v2, artifact `encoder_q_only.pt` và wrapper transfer cho
   frozen/partial/full.
7. Người dùng yêu cầu nối sau queue native PEFT một chuỗi: MoCo pretrain 100
   epoch; linear probe; partial fine-tune; full fine-tune năm seed; hybrid
   ConvPass+DA-VPT B2 năm seed; DenseBus weighted-sum năm seed; DenseBus concat
   năm seed; tiếp theo là nhóm ImageNet ViT-L/16 gồm DenseBus concat/weighted,
   bảy PEFT, winner+B2, no-adapter+B2 và linear probe, tất cả seed 42.
8. Code audit thấy các launcher PEFT ImageNet ViT-L còn thiếu dimension CLI;
   ConvPass còn hardcode embedding 768. Đã thêm dimension `D=1024`, depth 24,
   heads 16, MLP 4096, và dùng dimension thực cho ConvPass. ViT-L PEFT standalone
   vẫn giữ stem inflation lịch sử riêng; DenseTransformer controls dùng
   center-weighted inflation. Queue đặt preflight ViT-L trước khối ViT-L.
9. Vì ConvPass+DA-VPT B2 chưa có CLI trực tiếp, đã tạo trainer/model riêng bên
   ngoài source tree native PEFT để không đổi hash của queue upstream.
10. Người dùng vừa yêu cầu thử thêm PEFT còn lại nếu ghép hợp lý với DA-VPT B2,
    seed 42. Code audit phân loại LoRA Q/V, AdaptFormer, EVP-FFT và SSF là các
    nhánh feature-transform có thể ghép với 5 deep prompts của B2. VPT và DVPT
    bị loại khỏi hybrid queue vì cả hai đều thêm prompt-token mechanism thứ hai
    bên cạnh DA-VPT prompts; cách ghép này tạo prompt interaction/attribution
    không rõ. ConvPass đã có hybrid riêng.

## 4. Queue native 3DINO PEFT đang chạy

Queue upstream là `code/run_80gb_native_peft_35.sh`, process PID **215879**,
detached với parent PID 1. Nó chạy đủ bảy method native 3DINO qua năm seed:
VPT, LoRA, AdaptFormer, DVPT, EVP-FFT, SSF và ConvPass.

Log:

`output/server_80gb_20261008/queue_control/native_3dino_peft_35_20261010_attempt10.log`

Trong lần kiểm tra phiên này, log kết thúc ở kết quả test ConvPass (accuracy
67.18%, QWK 0.8118), nhưng process upstream vẫn còn sống và success marker
`All native 3DINO PEFT groups reached queue completion.` chưa được xác nhận.
Live table lúc chụp còn một số seed cuối ở trạng thái pending; log, process và
artifact có thể đi trước bảng. Queue sau chỉ được chạy khi process này thoát,
success marker có mặt và audit đủ 35 bộ artifact pass.

Kiểm tra source manifest của run upstream hiện có cho thấy toàn bộ 35 source
hash khớp và inventory Python trong `code/baselines/densetransformer_3dino/`
không đổi. Hybrid code mới nằm dưới `code/post_peft/`, ngoài cây source đó.

## 5. Queue nghiên cứu sau PEFT — hiện có 39 run

Queue được sắp theo thứ tự sau, chạy tuần tự để không chồng trainer trên GPU:

| Nhóm | Số run | Seed |
|---|---:|---|
| ResNet18 MoCo v2 pretrain 100 epoch | 1 | 42 |
| ResNet18 MoCo linear probe | 1 | 42 |
| ResNet18 MoCo partial fine-tune (layer4 + head) | 1 | 42 |
| ResNet18 MoCo full fine-tune | 5 | 42–46 |
| Native 3DINO ConvPass + DA-VPT B2 | 5 | 42–46 |
| Native 3DINO LoRA + DA-VPT B2 | 1 | 42 |
| Native 3DINO AdaptFormer + DA-VPT B2 | 1 | 42 |
| Native 3DINO EVP-FFT + DA-VPT B2 | 1 | 42 |
| Native 3DINO SSF + DA-VPT B2 | 1 | 42 |
| Native 3DINO DenseBus weighted sum | 5 | 42–46 |
| Native 3DINO DenseBus concat | 5 | 42–46 |
| ViT-L/16 to 3D: DenseBus concat / weighted sum | 2 | 42 |
| ViT-L/16 to 3D: AdaptFormer, ConvPass, DVPT, EVP-FFT, LoRA, SSF, VPT | 7 | 42 |
| ViT-L/16 to 3D: weighted-sum winner + DA-VPT B2 | 1 | 42 |
| ViT-L/16 to 3D: no adapter + DA-VPT B2 | 1 | 42 |
| ViT-L/16 to 3D: linear probe | 1 | 42 |
| **Tổng** | **39** | |

Artifact root: `output/server_80gb_20261008/post_peft_queue/`. Queue cập nhật
file live results sau mỗi run. Mỗi run có command, manifest hash data/source/
pretrained, log và artifact audit; queue dừng ở run lỗi đầu tiên và không ghi
đè folder incomplete.

Controller hiện hành: `code/run_post_peft_research_queue_39.sh`. Tại 17:25 UTC,
PID **267398** đang detached, state `WAITING_FOR_CURRENT_PEFT`, task `0/39`.
State/log/PID
nằm dưới `output/server_80gb_20261008/queue_control/post_peft_r1_20261010/`
và `output/server_80gb_20261008/queue_control/post_peft_r1_20261010.log`.
Controller được detach khỏi SSH và giữ đợi upstream marker. Khi có thay đổi về
thành phần queue, cần dừng/restart controller đang chờ bằng PID/process group
chính xác; không tác động PID 215879.

Thiết kế chi tiết và run prefixes: `docs/now/POST_PEFT_RESEARCH_QUEUE_20261010.md`.

## 6. Các thay đổi code trong workspace

- `code/run_post_peft_research_queue_39.sh`: controller hậu PEFT, 39 run, chờ
  upstream success và artifact audit.
- `code/post_peft/convpass_davpt_b2.py` và
  `code/post_peft/train_convpass_davpt_b2.py`: ConvPass native + DA-VPT B2.
- `code/post_peft/davpt_b2_peft_hybrids.py` và
  `code/post_peft/train_davpt_b2_peft_hybrids.py`: hybrid B2 cho LoRA,
  AdaptFormer, EVP-FFT và SSF.
- `code/create_post_peft_run_manifest.py`: manifest run có hash code/data/
  pretrained, môi trường và protocol.
- `code/update_post_peft_live_results.py`: cập nhật bảng summary/detail vào
  `docs/now/HUNGPH_LIVE_RESULTS_20GB.md`.
- Launcher ViT-L PEFT standalone đã nhận dimension CLI; ConvPass projection
  không còn cố định ở 768.

## 7. Kiểm tra đã làm và việc còn chờ

Đã kiểm tra cú pháp shell, `py_compile`, `--help` cho các launcher PEFT ViT-L,
import CLI cho hybrid trainers, đường dẫn input/checkpoint, render thử live
results và hash source upstream. Bốn hybrid mới cũng đã qua forward/backward
smoke với backbone giả kích thước nhỏ trên CPU (output shape, finite logits,
DA-VPT cache và gradient). Trước khi có hybrid bổ sung, controller hậu
PEFT đã ở trạng thái chờ; khi mở rộng lên 39 run, controller cũ được dừng khi
vẫn đang chờ, rồi khởi động lại dưới PID 267398; không có trainer nào của queue
hậu PEFT chạy.

Chưa chạy GPU forward smoke cho hybrid mới vì GPU đang thuộc queue upstream.
ViT-L queue có preflight load/backward/memory trước các run ViT-L. Hybrid seed42
đầu tiên là runtime admission cho các triển khai mới; queue dừng nếu model hoặc
artifact contract không đạt.

Khi đọc kết quả, kiểm tra `run_manifest.json`, `command.txt`, `meta.json`, log,
checkpoint được chọn và artifact test. Không chọn cấu hình/checkpoint cuối cùng
bằng test-oracle. Dữ liệu là một bệnh nhân một nhãn; lặp label trên patch token
không thay thế class diversity trong physical batch.
