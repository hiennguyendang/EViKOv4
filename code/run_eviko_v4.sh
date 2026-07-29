#!/usr/bin/env bash
# =============================================================================
# EViKO v4 — toàn bộ biến thể, chạy theo PROTOCOL.md (đọc file đó trước khi sửa số).
#
#   train_bs=8  ·  grad_accum=1  ·  AMP bfloat16  ·  NW=8  ·  seed 42  ·  30 epoch
#
# GIỐNG HỆT PROTOCOL BASELINE — không còn khác biệt nào.
#
# Trước đây phải dùng train_bs=4 × grad_accum=2 vì 3dino OOM ở bs=8. Nguyên nhân thật
# là Attention tự nhân ma trận (B, heads, N, N): với N≈1001, heads=16, depth=24 thì riêng
# nó đã ~12GB ở bs=4. Đổi sang F.scaled_dot_product_attention (tương đương toán học,
# đã kiểm chứng sai khác 1e-16 ở float64) thì VRAM tụt 2.4 lần:
#     bs=4: 11.90GB -> 4.89GB      bs=8: OOM -> 8.03GB  (đo kèm cả L_ML)
#
# VÌ SAO PHẢI LÀ BATCH THẬT, KHÔNG PHẢI ACCUMULATION: các run có --use_ml dùng
# proxy_anchor_loss, trong đó tổng nằm BÊN TRONG log và hệ số chuẩn hoá phụ thuộc
# những lớp CÓ MẶT trong batch. Nó KHÔNG tách được theo micro-batch — đo được lệch
# 19% ở loss và cosine gradient chỉ 0.918. Với lệch lớp nặng (KL_4 ~3%), micro-batch 4
# mẫu gần như không bao giờ chứa KL_4 nên proxy lớp đó không học được.
# (Con số "tương đương 2.98e-08" chỉ đúng cho run KHÔNG có --use_ml.)
#
# Dùng:  bash run_eviko_v4.sh [OUT_ROOT] [-- tên_run...]
#   bash run_eviko_v4.sh                              # chạy theo thứ tự ưu tiên
#   bash run_eviko_v4.sh /path/out -- v4x_vpt_raw_ml  # chỉ chạy 1 run
#   setsid bash run_eviko_v4.sh > ../output/v4.master.log 2>&1 < /dev/null &
#
# LƯU Ý: chỉ chạy MỘT master. Nhiều master sót từ lần trước đã từng gây 2 run song song.
# =============================================================================
set -u
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
cd "$(dirname "$0")"

WS="/network-volume/hieupt-data"
DINO="$WS/pretrained/3dino_vit_weights.pth"
VITB="$WS/pretrained/vit_base_patch16_224_in21k.pth"
CSV="$WS/data/unified_xray_mri_label.csv"
DR="$WS/data/SAG_3D_DESS_v2_full/MRI_Numpy/"

OUT_ROOT="${1:-$WS/evk/output/eviko_v4}"
shift 2>/dev/null || true
[[ "${1:-}" == "--" ]] && shift
ONLY=("$@")

# ---- PROTOCOL (PROTOCOL.md §1) ----
EPOCHS=30; TRAIN_BS=8; ACCUM=1; NW=8; SEED=42; METRIC=accuracy   # batch THẬT = 8, khớp baseline

# ---- Thứ tự ưu tiên: lõi -> VPT/DA-VPT -> ablation -> quét rộng ----
# ---- THỨ TỰ ƯU TIÊN (lý do ghi kèm; mọi run cũ đều chạy lại vì protocol đã đổi) ----
declare -a NAMES=(
  # [1] MỐC NỀN — không có 2 cái này thì mọi so sánh phía sau vô nghĩa
  s2_dense_3dino_s42        # cấu hình đã đạt 0.6687 trước đây
  s2_dense_vitb             # mốc ViT-B để đua param

  # [2] CÂU HỎI TREO — concat (v3) vs weighted_sum (v4). Nghi vấn weighted_sum có hại.
  s3_mix_concat

  # [3] HƯỚNG CHÍNH: VPT / DA-VPT + tách đóng góp prompt vs L_ML vs adapter
  v4x_vpt_densebus  v4x_vpt_raw  v4x_vpt_raw_ml
  v4x_vpt_raw_only  v4x_vpt_raw_only_ml

  # [4] DenseBus ablation + giảm param (đua param với v3 1.2M)
  s3b_factorized  s3_mode_adjacent  s3_Winit_adj

  # [5] VPT context variants
  v4x_vpt_local  v4x_vpt_both  v4x_vpt_static

  # [6] Regularization (rẻ, dễ ăn điểm)
  s4_wd05  s4_wd05_drop1  s4_drop3

  # [7] Adapter variants
  v4x_arc  v4x_arc_scale  s3b_scale_learn  s3b_inln  s3b_deep_half

  # [8] LoRA
  v4x_lora_qv_r4  v4x_lora_qv_r8  v4x_lora_qkv_r4  v4x_lora_only

  # [9] conv_extra
  v4x_triplane  v4x_freqgate

  # [10] ORDINAL — chỉ ablation, KHÔNG đưa vào baseline (PROTOCOL.md §6).
  #      Lệch lớp nặng (KL4 chỉ ~3%) nên cần theo dõi kỹ, không dùng làm mặc định.
  s3b_ordinal  s5_corn_3dino  v4x_triplane_ord  v4x_freqgate_ord  s3b_combo

  # [11] VPT hyperparam sweep
  v4x_vpt_mean  v4x_vpt_noshare  v4x_vpt_M2  v4x_vpt_M10

  # [12] Combo — chỉ đáng chạy sau khi biết thành phần nào thắng
  v4x_combo_vpt_lora  v4x_combo_vpt_triplane  v4x_combo_all

  # [13] Seed variance — chạy khi đã chốt cấu hình tốt nhất, để báo mean±std
  s2_dense_3dino_s43  s2_dense_3dino_s44
  v4x_vpt_densebus_s43  v4x_vpt_densebus_s44

  # [14] Few-shot
  v4x_fewshot_full_k1  v4x_fewshot_full_k5  v4x_fewshot_full_k10
  v4x_fewshot_lp_k1    v4x_fewshot_lp_k5    v4x_fewshot_lp_k10

  # [15] PARAM LỚN — chạy cuối, cân nhắc bỏ hẳn nếu đang đua param
  v4x_arc_dp32  s3_dp24  s3_dp32  s3b_multikernel
)

declare -A FLAGS=(
  [s2_dense_3dino_s42]="--seed 42"
  [s2_dense_vitb]=""
  [s3_mix_concat]="--dense_mix concat"
  [s3_mode_adjacent]="--dense_mode adjacent"
  [s3_Winit_adj]="--dense_W_init favor_adjacent"
  [s3b_factorized]="--conv_factorized"
  [v4x_vpt_densebus]="--use_vpt --vpt_ctx densebus"
  [v4x_vpt_raw]="--use_vpt --vpt_mode raw"
  [v4x_vpt_raw_ml]="--use_vpt --vpt_mode raw --use_ml --ml_beta 0.05 --ml_lambda 0.05"
  [v4x_vpt_raw_only]="--no_adapter --use_vpt --vpt_mode raw"
  [v4x_vpt_raw_only_ml]="--no_adapter --use_vpt --vpt_mode raw --use_ml --ml_beta 0.05 --ml_lambda 0.05"
  [v4x_vpt_local]="--use_vpt --vpt_ctx local"
  [v4x_vpt_both]="--use_vpt --vpt_ctx both"
  [v4x_vpt_static]="--use_vpt --vpt_ctx local --vpt_static"
  [s4_wd05]="--weight_decay 0.05"
  [s4_wd05_drop1]="--weight_decay 0.05 --head_dropout 0.1"
  [s4_drop3]="--head_dropout 0.3"
  [s3b_ordinal]="--loss ordinal_ce"
  [s5_corn_3dino]="--head corn --loss corn"
  [v4x_arc]="--adapter_variant arc"
  [v4x_arc_scale]="--adapter_variant arc --adapter_scale_learn"
  [v4x_arc_dp32]="--adapter_variant arc --dp 32"
  [s3b_scale_learn]="--adapter_scale_learn"
  [s3b_inln]="--adapter_in_ln"
  [s3b_deep_half]="--adapter_layers deep_half"
  [s3b_combo]="--adapter_scale_learn --adapter_in_ln --loss ordinal_ce"
  [v4x_lora_qv_r4]="--use_lora --lora_rank 4"
  [v4x_lora_qv_r8]="--use_lora --lora_rank 8"
  [v4x_lora_qkv_r4]="--use_lora --lora_targets q,k,v"
  [v4x_lora_only]="--no_adapter --use_lora --lora_rank 8"
  [v4x_triplane]="--conv_extra triplane"
  [v4x_triplane_ord]="--conv_extra triplane --loss ordinal_ce"
  [v4x_freqgate]="--conv_extra freqgate"
  [v4x_freqgate_ord]="--conv_extra freqgate --loss ordinal_ce"
  [v4x_vpt_mean]="--use_vpt --vpt_ctx densebus --vpt_pool mean"
  [v4x_vpt_noshare]="--use_vpt --vpt_ctx densebus --no_vpt_share_up"
  [v4x_vpt_M2]="--use_vpt --vpt_ctx densebus --vpt_len 2"
  [v4x_vpt_M10]="--use_vpt --vpt_ctx densebus --vpt_len 10"
  [v4x_combo_vpt_lora]="--use_vpt --vpt_ctx densebus --use_lora"
  [v4x_combo_vpt_triplane]="--use_vpt --vpt_ctx densebus --conv_extra triplane"
  [v4x_combo_all]="--use_vpt --vpt_ctx densebus --use_lora --conv_extra triplane --loss ordinal_ce"
  [s2_dense_3dino_s43]="--seed 43"
  [s2_dense_3dino_s44]="--seed 44"
  [v4x_vpt_densebus_s43]="--use_vpt --vpt_ctx densebus --seed 43"
  [v4x_vpt_densebus_s44]="--use_vpt --vpt_ctx densebus --seed 44"
  [v4x_fewshot_full_k1]="--kshot 1"
  [v4x_fewshot_full_k5]="--kshot 5"
  [v4x_fewshot_full_k10]="--kshot 10"
  [v4x_fewshot_lp_k1]="--no_adapter --kshot 1"
  [v4x_fewshot_lp_k5]="--no_adapter --kshot 5"
  [v4x_fewshot_lp_k10]="--no_adapter --kshot 10"
  [s3_dp24]="--dp 24"
  [s3_dp32]="--dp 32"
  [s3b_multikernel]="--conv_mode multikernel"
)

[[ ${#ONLY[@]} -gt 0 ]] && NAMES=("${ONLY[@]}")
mkdir -p "$OUT_ROOT"
echo "########## EViKO v4 — ${#NAMES[@]} run | bs=$TRAIN_BS (thật) AMP NW=$NW seed=$SEED ##########"

for name in "${NAMES[@]}"; do
  out="$OUT_ROOT/$name"
  if [[ -f "$out/test_metrics.json" ]]; then
    echo "[$(date +%H:%M:%S)] SKIP  $name (đã xong)"; continue
  fi
  while pgrep -f -- "--out_dir $out " >/dev/null 2>&1; do
    echo "[$(date +%H:%M:%S)] WAIT  $name (đang chạy ở tiến trình khác)"; sleep 60
  done
  # backbone: mặc định 3dino; run có hậu tố _vitb thì dùng ViT-B
  bb="vit_3dino"; ck="$DINO"
  case "$name" in *_vitb) bb="vit_base"; ck="$VITB" ;; esac
  echo "[$(date +%H:%M:%S)] START $name  (bb=$bb ${FLAGS[$name]})"
  python -m eviko_conv.train --backbone "$bb" --pretrained_path "$ck" \
      --csv_path "$CSV" --data_root "$DR" --out_dir "$out" --resume \
      --epochs "$EPOCHS" --train_bs "$TRAIN_BS" --grad_accum "$ACCUM" \
      --num_workers "$NW" --seed "$SEED" --early_stop_metric "$METRIC" \
      --amp \
      ${FLAGS[$name]} \
    > "$OUT_ROOT/$name.log" 2>&1 \
    && python -m eviko_conv.viz --out_dir "$out" --csv_path "$CSV" --data_root "$DR" \
         >> "$OUT_ROOT/$name.log" 2>&1 \
    && echo "[$(date +%H:%M:%S)] DONE  $name" \
    || echo "[$(date +%H:%M:%S)] FAIL  $name  (xem $OUT_ROOT/$name.log; NVML assert = OOM)"
done

echo ""; echo "########## SUMMARY (mốc SOTA acc = 65.71%) ##########"
python - "$OUT_ROOT" <<'PY'
import os, json, sys
root = sys.argv[1]; rows = []
for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
    p = os.path.join(root, d, "test_metrics.json")
    if not os.path.isfile(p): continue
    j = json.load(open(p)); t = j.get("test", {})
    ba = j.get("test_best_acc", {}); bk = j.get("test_best_kappa", {})
    pgm = (j.get("peak_vram") or {}).get("reserved_gb")
    rows.append((d, t.get("accuracy"), t.get("kappa"), ba.get("accuracy"), bk.get("kappa"),
                 j.get("trainable"), pgm))
w = max([len(r[0]) for r in rows] + [8]) if rows else 8
num = lambda x, f: (format(x, f) if isinstance(x, (int, float)) else "   -  ")
print(f"{'run'.ljust(w)}   acc%    QWK     bestAcc%  bestQWK    params      PGM")
for d, a, k, ba, bk, tr, pgm in rows:
    star = " <<" if isinstance(ba, float) and ba * 100 >= 65.71 else ""
    aa = num(a * 100, "6.2f") if isinstance(a, float) else "   -  "
    bb = num(ba * 100, "7.2f") if isinstance(ba, float) else "   -   "
    print(f"{d.ljust(w)}  {aa}  {num(k,'7.4f')}  {bb}  {num(bk,'7.4f')}  "
          f"{num(tr,'>10,')}  {num(pgm,'5.2f')}GB{star}")
PY
