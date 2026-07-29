#!/usr/bin/env bash
# =============================================================================
# EViKO v4 — launcher SERVER PHỤ (H100 nhỏ). Chạy 1 run/lượt (MAX mặc định 1).
# Thứ tự: s3_mode_adjacent -> s3_mix_concat -> v4x_vpt_densebus -> phần còn lại theo run_ranked.
# KHÔNG sửa run_ranked.sh (venv/paths của server chính). Venv = cvpt-venv (mri_venv thiếu ở đây).
# Resume-safe: skip nếu có test_metrics.json; mỗi run tự --resume. 2-best checkpoint (acc + kappa).
#
# Dùng:  bash run_solo.sh [MAX]
#   Detached (sống sót khi mất SSH):
#     setsid bash run_solo.sh 1 > ../output/solo.master.log 2>&1 < /dev/null &
# =============================================================================
set -u
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
# venv: ưu tiên mri_venv (server chính) nếu có, else cvpt-venv (server phụ này).
source /network-volume/hungph-data/mri_venv/bin/activate 2>/dev/null \
  || source /network-volume/hieupt-data/cvpt-venv/bin/activate

WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$(cd "$WORKSPACE/../data" && pwd)"
PRETRAINED="$(cd "$WORKSPACE/../pretrained" && pwd)"
DINO="$PRETRAINED/3dino_vit_weights.pth"
VITB="$PRETRAINED/vit_base_patch16_224_in21k.pth"
CSV="$DATA/unified_xray_mri_label.csv"
DR="$DATA/SAG_3D_DESS_v2_full/MRI_Numpy/"
ROOT="$WORKSPACE/output/eviko_v4_runs"; LOG="$ROOT/logs"; mkdir -p "$LOG"
EPOCHS=30; BS=4; NW=16; MAX="${1:-1}"   # NW=16 khớp server chính (run.sh Stage 2) để reproduce đúng
cd "$(dirname "$0")"

run_one(){
  local name="$1"; shift
  local out="$ROOT/$name"
  # backbone override per-run (mặc định vit_3dino/DINO/bs4). vit_base -> bs8.
  local bb="vit_3dino" ck="$DINO" bs="$BS"
  case "$name" in
    s2_dense_vitb|*_vitb) bb="vit_base"; ck="$VITB"; bs=8 ;;
  esac
  if [[ -f "$out/test_metrics.json" ]]; then echo "[$(date +%H:%M:%S)] SKIP  $name"; return; fi
  # KHÓA chống double-run: nếu đã có python chạy out_dir này (từ launcher trước) -> chờ xong.
  while pgrep -f -- "--out_dir $out " >/dev/null 2>&1; do
    echo "[$(date +%H:%M:%S)] WAIT  $name (đang chạy từ launcher trước)"; sleep 60; done
  if [[ -f "$out/test_metrics.json" ]]; then echo "[$(date +%H:%M:%S)] SKIP  $name"; return; fi
  echo "[$(date +%H:%M:%S)] START $name  (bb=$bb bs=$bs $*)"
  ( python -m eviko_conv.train --backbone "$bb" --pretrained_path "$ck" \
        --csv_path "$CSV" --data_root "$DR" --out_dir "$out" --resume \
        --epochs "$EPOCHS" --train_bs "$bs" --num_workers "$NW" --early_stop_metric kappa "$@" \
      && python -m eviko_conv.viz --out_dir "$out" --csv_path "$CSV" --data_root "$DR" \
      && echo "[$(date +%H:%M:%S)] DONE  $name" || echo "[$(date +%H:%M:%S)] FAIL  $name" ) \
    > "$LOG/$name.log" 2>&1
}

# ---- THỨ TỰ: 2 run lõi bạn chỉ định -> VPT (ưu tiên #1) -> phần còn lại theo run_ranked ----
declare -a NAMES=(
  # bạn chỉ định chạy trước (adjacent: khóa sẽ chờ run đang chạy dở xong rồi SKIP)
  s3_mode_adjacent
  s2_dense_vitb      # <-- mốc param ViT-B (đua param, so v3 1.2M) — chạy ngay sau run hiện tại
  s3_mix_concat
  # VPT (quan trọng nhất)
  v4x_vpt_densebus
  # 2 run GIẢM param — đặt ngay sau VPT theo yêu cầu
  s3b_factorized
  # REPRODUCE seed 42 (khớp server chính: NW=16, bs4, seed42) — so 0.6687, coi có "ăn hên" không.
  s2_dense_3dino_s42
  # DA-VPT full (raw VPT + L_ML) + dense adapter — NGAY SAU run hiện tại, CÙNG seed 42 + NW 16
  v4x_vpt_raw_ml
  s2_dense_3dino_s42_nw32
  # REPRODUCE v4x_vpt_raw_ml — CÙNG SETTING Y HỆT (seed42, NW16, bs4) để test tái lập trên cùng máy.
  v4x_vpt_raw_ml_rep
  # phần DA-VPT còn lại (tách đóng góp prompt / L_ML / adapter)
  v4x_vpt_raw  v4x_vpt_raw_only  v4x_vpt_raw_only_ml
  v4x_arc
  # --- phần còn lại theo thứ tự PROMISE của run_ranked (đã bỏ 3 cái trên) ---
  # TIER S
  s3b_ordinal  v4x_vpt_static  s4_wd05  s4_wd05_drop1
  # TIER A
  v4x_lora_qv_r4  v4x_lora_only  v4x_vpt_local  v4x_vpt_both  s5_corn_3dino  s3b_combo
  # TIER B
  v4x_triplane_ord  v4x_freqgate_ord  s4_drop3  v4x_lora_qv_r8  v4x_lora_qkv_r4
  v4x_arc_scale  v4x_arc_dp32  v4x_triplane  v4x_freqgate
  v4x_fewshot_full_k1  v4x_fewshot_full_k5  v4x_fewshot_full_k10
  v4x_fewshot_lp_k1  v4x_fewshot_lp_k5  v4x_fewshot_lp_k10
  # TIER C  (đã BỎ param quá lớn: s3_dp24 4.7M, s3_dp32 7.2M, s3b_multikernel 7.7M)
  s3b_scale_learn  s3b_inln  s3_Winit_adj
  s3b_deep_half
  v4x_vpt_mean  v4x_vpt_noshare  v4x_vpt_M2  v4x_vpt_M10
  v4x_combo_vpt_lora  v4x_combo_vpt_triplane  v4x_combo_all
)
declare -A FLAGS=(
  [s3_mode_adjacent]="--dense_mode adjacent"
  [s2_dense_vitb]=""
  [s3_mix_concat]="--dense_mix concat"
  [v4x_vpt_densebus]="--use_vpt --vpt_ctx densebus"
  [s2_dense_3dino_s42]="--seed 42"
  [s2_dense_3dino_s42_nw32]="--seed 42 --num_workers 32"
  [v4x_vpt_raw]="--use_vpt --vpt_mode raw"
  [v4x_vpt_raw_ml]="--use_vpt --vpt_mode raw --use_ml --ml_beta 0.05 --ml_lambda 0.05 --seed 42"
  [v4x_vpt_raw_ml_rep]="--use_vpt --vpt_mode raw --use_ml --ml_beta 0.05 --ml_lambda 0.05 --seed 42"
  [v4x_vpt_raw_only]="--no_adapter --use_vpt --vpt_mode raw --seed 42"
  [v4x_vpt_raw_only_ml]="--no_adapter --use_vpt --vpt_mode raw --use_ml --ml_beta 0.05 --ml_lambda 0.05 --seed 42"
  [s2_dense_3dino_s43]="--seed 43"
  [s2_dense_3dino_s44]="--seed 44"
  [v4x_vpt_densebus_s43]="--use_vpt --vpt_ctx densebus --seed 43"
  [v4x_vpt_densebus_s44]="--use_vpt --vpt_ctx densebus --seed 44"
  [s3b_ordinal]="--loss ordinal_ce"
  [v4x_vpt_static]="--use_vpt --vpt_ctx local --vpt_static"
  [s4_wd05]="--weight_decay 0.05"
  [s4_wd05_drop1]="--weight_decay 0.05 --head_dropout 0.1"
  [v4x_lora_qv_r4]="--use_lora --lora_rank 4"
  [v4x_lora_only]="--no_adapter --use_lora --lora_rank 8"
  [v4x_vpt_local]="--use_vpt --vpt_ctx local"
  [v4x_vpt_both]="--use_vpt --vpt_ctx both"
  [s5_corn_3dino]="--head corn --loss corn"
  [v4x_arc]="--adapter_variant arc"
  [s3b_combo]="--adapter_scale_learn --adapter_in_ln --loss ordinal_ce"
  [v4x_triplane_ord]="--conv_extra triplane --loss ordinal_ce"
  [v4x_freqgate_ord]="--conv_extra freqgate --loss ordinal_ce"
  [s4_drop3]="--head_dropout 0.3"
  [v4x_lora_qv_r8]="--use_lora --lora_rank 8"
  [v4x_lora_qkv_r4]="--use_lora --lora_targets q,k,v"
  [v4x_arc_scale]="--adapter_variant arc --adapter_scale_learn"
  [v4x_arc_dp32]="--adapter_variant arc --dp 32"
  [v4x_triplane]="--conv_extra triplane"
  [v4x_freqgate]="--conv_extra freqgate"
  [v4x_fewshot_full_k1]="--kshot 1"
  [v4x_fewshot_full_k5]="--kshot 5"
  [v4x_fewshot_full_k10]="--kshot 10"
  [v4x_fewshot_lp_k1]="--no_adapter --kshot 1"
  [v4x_fewshot_lp_k5]="--no_adapter --kshot 5"
  [v4x_fewshot_lp_k10]="--no_adapter --kshot 10"
  [s3b_scale_learn]="--adapter_scale_learn"
  [s3b_inln]="--adapter_in_ln"
  [s3_dp24]="--dp 24"
  [s3_dp32]="--dp 32"
  [s3_Winit_adj]="--dense_W_init favor_adjacent"
  [s3b_multikernel]="--conv_mode multikernel"
  [s3b_factorized]="--conv_factorized"
  [s3b_deep_half]="--adapter_layers deep_half"
  [v4x_vpt_mean]="--use_vpt --vpt_ctx densebus --vpt_pool mean"
  [v4x_vpt_noshare]="--use_vpt --vpt_ctx densebus --no_vpt_share_up"
  [v4x_vpt_M2]="--use_vpt --vpt_ctx densebus --vpt_len 2"
  [v4x_vpt_M10]="--use_vpt --vpt_ctx densebus --vpt_len 10"
  [v4x_combo_vpt_lora]="--use_vpt --vpt_ctx densebus --use_lora"
  [v4x_combo_vpt_triplane]="--use_vpt --vpt_ctx densebus --conv_extra triplane"
  [v4x_combo_all]="--use_vpt --vpt_ctx densebus --use_lora --conv_extra triplane --loss ordinal_ce"
)

echo "########## SOLO — ${#NAMES[@]} run, MAX=$MAX luồng ##########"
for name in "${NAMES[@]}"; do
  while (( $(jobs -rp | wc -l) >= MAX )); do wait -n; done
  run_one "$name" ${FLAGS[$name]} &
done
wait
echo "########## SOLO — HOÀN TẤT ##########"

echo ""; echo "########## SUMMARY (mốc SOTA acc=65.71%) ##########"
python - "$ROOT" <<'PY'
import os, json, sys
root=sys.argv[1]; rows=[]
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d,"test_metrics.json")
    if not os.path.isfile(p): continue
    j=json.load(open(p)); t=j.get("test",{}); ba=j.get("test_best_acc",{}); bk=j.get("test_best_kappa",{})
    rows.append((d,t.get("accuracy"),t.get("kappa"),ba.get("accuracy"),bk.get("kappa")))
w=max([len(r[0]) for r in rows]+[8]) if rows else 8
f=lambda x,p=3:(f"{x:.{p}f}" if isinstance(x,(int,float)) else "  -  ")
print(f"{'run'.ljust(w)}  acc      QWK      bestAcc  bestKap")
for d,a,k,ba,bk in rows:
    star=" <" if (isinstance(a,float) and a*100>=65.71) else ""
    print(f"{d.ljust(w)}  {f(a)}  {f(k,4)}  {f(ba)}  {f(bk,4)}{star}")
PY
