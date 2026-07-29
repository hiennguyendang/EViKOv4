#!/usr/bin/env bash
# =============================================================================
# EViKO v4 — LAUNCHER HỢP NHẤT, chạy 44 run còn lại theo THỨ TỰ PROMISE.
# Xem docs/EVIKO_V4_ALL_TESTS.md (bảng xếp hạng). Resume-safe, engine 2-best, checkpoint nhỏ.
#
# Dùng:  bash run_ranked.sh [MAX]     (MAX = số luồng 3DINO song song, mặc định 2)
#   Detached (sống sót restart):
#     setsid bash run_ranked.sh 2 > ../output/ranked.master.log 2>&1 < /dev/null &
#
# Mỗi run = baseline mặc định (full / weighted_sum / dp16) + flags riêng (default train.py = baseline).
# Skip nếu đã có test_metrics.json. Cuối in SUMMARY.
# =============================================================================
set -u
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
source /network-volume/hungph-data/mri_venv/bin/activate 2>/dev/null || true

WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$(cd "$WORKSPACE/../data" && pwd)"
PRETRAINED="$(cd "$WORKSPACE/../pretrained" && pwd)"
DINO="$PRETRAINED/3dino_vit_weights.pth"
CSV="$DATA/unified_xray_mri_label.csv"
DR="$DATA/SAG_3D_DESS_v2_full/MRI_Numpy/"
ROOT="$WORKSPACE/output/eviko_v4_runs"; LOG="$ROOT/logs"; mkdir -p "$LOG"
EPOCHS=30; BS=4; NW=12; MAX="${1:-2}"
cd "$(dirname "$0")"

run_one(){
  local name="$1"; shift
  local out="$ROOT/$name"
  if [[ -f "$out/test_metrics.json" ]]; then echo "[$(date +%H:%M:%S)] SKIP  $name"; return; fi
  echo "[$(date +%H:%M:%S)] START $name  ($*)"
  ( python -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" \
        --csv_path "$CSV" --data_root "$DR" --out_dir "$out" --resume \
        --epochs "$EPOCHS" --train_bs "$BS" --num_workers "$NW" --early_stop_metric kappa "$@" \
      && python -m eviko_conv.viz --out_dir "$out" --csv_path "$CSV" --data_root "$DR" \
      && echo "[$(date +%H:%M:%S)] DONE  $name" || echo "[$(date +%H:%M:%S)] FAIL  $name" ) \
    > "$LOG/$name.log" 2>&1
}

# ---- thứ tự PROMISE (trên = cao nhất) ----
declare -a NAMES=(
  # TIER S
  s3b_ordinal  v4x_vpt_densebus  v4x_vpt_static  s4_wd05  s4_wd05_drop1  s3_mode_adjacent
  # TIER A
  v4x_lora_qv_r4  v4x_lora_only  v4x_vpt_local  v4x_vpt_both  s5_corn_3dino  v4x_arc  s3b_combo
  # TIER B
  v4x_triplane_ord  v4x_freqgate_ord  s4_drop3  v4x_lora_qv_r8  v4x_lora_qkv_r4
  v4x_arc_scale  v4x_arc_dp32  v4x_triplane  v4x_freqgate
  v4x_fewshot_full_k1  v4x_fewshot_full_k5  v4x_fewshot_full_k10
  v4x_fewshot_lp_k1  v4x_fewshot_lp_k5  v4x_fewshot_lp_k10
  # TIER C
  s3b_scale_learn  s3b_inln  s3_mix_concat  s3_dp24  s3_dp32  s3_Winit_adj
  s3b_multikernel  s3b_factorized  s3b_deep_half
  v4x_vpt_mean  v4x_vpt_noshare  v4x_vpt_M2  v4x_vpt_M10
  v4x_combo_vpt_lora  v4x_combo_vpt_triplane  v4x_combo_all
)
declare -A FLAGS=(
  [s3b_ordinal]="--loss ordinal_ce"
  [v4x_vpt_densebus]="--use_vpt --vpt_ctx densebus"
  [v4x_vpt_static]="--use_vpt --vpt_ctx local --vpt_static"
  [s4_wd05]="--weight_decay 0.05"
  [s4_wd05_drop1]="--weight_decay 0.05 --head_dropout 0.1"
  [s3_mode_adjacent]="--dense_mode adjacent"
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
  [s3_mix_concat]="--dense_mix concat"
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

echo "########## RANKED — ${#NAMES[@]} run, MAX=$MAX luồng ##########"
for name in "${NAMES[@]}"; do
  while (( $(jobs -rp | wc -l) >= MAX )); do wait -n; done
  run_one "$name" ${FLAGS[$name]} &
done
wait
echo "########## RANKED — HOÀN TẤT ##########"

echo ""; echo "########## SUMMARY (mốc v3=65.71%; sàn 3DINO-LP QWK 0.6647) ##########"
python - "$ROOT" <<'PY'
import os, json, sys
root=sys.argv[1]; rows=[]
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d,"test_metrics.json")
    if not os.path.isfile(p): continue
    j=json.load(open(p)); t=j.get("test",{}); ba=j.get("test_best_acc",{}); bk=j.get("test_best_kappa",{})
    rows.append((d,t.get("accuracy"),t.get("kappa"),ba.get("accuracy"),bk.get("kappa")))
w=max([len(r[0]) for r in rows]+[8])
f=lambda x,p=3:(f"{x:.{p}f}" if isinstance(x,(int,float)) else "  -  ")
print(f"{'run'.ljust(w)}  acc      QWK      bestAcc  bestKap")
for d,a,k,ba,bk in rows:
    star=" <" if (isinstance(a,float) and a*100>=65.71) else ""
    print(f"{d.ljust(w)}  {f(a)}  {f(k,4)}  {f(ba)}  {f(bk,4)}{star}")
PY
