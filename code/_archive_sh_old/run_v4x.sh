#!/usr/bin/env bash
# =============================================================================
# EViKO v4.x — MA TRẬN ABLATION ĐẦY ĐỦ cho các nâng cấp mới (Tier-2/3 + VPT).
# Chạy từ `code/`:   bash run_v4x.sh [group...]      (không tham số = TẤT CẢ nhóm training)
#   nhóm: arc lora triplane freqgate vpt fewshot combo   | post = ensemble+quantize (sau khi có run)
#   MODE=smoke bash run_v4x.sh vpt   -> mỗi run 1 epoch + kshot 2 (kiểm pipeline nhanh, không phải kết quả)
#   MAX=2 (số luồng song song). Resume-safe: skip nếu có test_metrics.json; mỗi run tự --resume.
# Backbone mặc định = vit_3dino (ViT-L). Mỗi run = baseline `full` + đúng 1 thay đổi (trừ combo).
# =============================================================================
set -u

# ---------- ĐƯỜNG DẪN (runtime-relative, giống run.sh) ----------
WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$(cd "$WORKSPACE/../data" && pwd)"
PRETRAINED="$(cd "$WORKSPACE/../pretrained" && pwd)"
DINO_CKPT="$PRETRAINED/3dino_vit_weights.pth"
CSV="$DATA/unified_xray_mri_label.csv"
DATA_ROOT="$DATA/SAG_3D_DESS_v2_full/MRI_Numpy/"
ROOT="$WORKSPACE/output/eviko_v4_runs"
LOGDIR="$ROOT/logs"; mkdir -p "$LOGDIR"
# ---------------------------------------------------------------

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False

MODE="${MODE:-full}"
MAX="${MAX:-2}"
BB="vit_3dino"; BS=4; NW=12
if [[ "$MODE" == "smoke" ]]; then EPOCHS=1; SMOKE_FLAGS="--kshot 2"; else EPOCHS=30; SMOKE_FLAGS=""; fi
ES="--early_stop_metric kappa"
GROUPS="${*:-arc lora triplane freqgate vpt fewshot combo}"
has(){ echo " $GROUPS " | grep -q " $1 "; }

# run_one <name> <extra flags...>   (backbone vit_3dino, full baseline trừ khi flag đổi)
run_one(){
  local name="$1"; shift
  local out="$ROOT/$name"
  if [[ -f "$out/test_metrics.json" ]]; then echo "[$(date +%H:%M:%S)] SKIP  $name"; return; fi
  echo "[$(date +%H:%M:%S)] START $name  ($*)"
  ( python -m eviko_conv.train --backbone "$BB" --pretrained_path "$DINO_CKPT" \
        --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" --resume \
        --epochs "$EPOCHS" --train_bs "$BS" --num_workers "$NW" $ES $SMOKE_FLAGS "$@" \
      && python -m eviko_conv.viz --out_dir "$out" --csv_path "$CSV" --data_root "$DATA_ROOT" \
      && echo "[$(date +%H:%M:%S)] DONE  $name" || echo "[$(date +%H:%M:%S)] FAIL  $name" ) \
    > "$LOGDIR/$name.log" 2>&1
}
gate(){ while (( $(jobs -rp | wc -l) >= MAX )); do wait -n; done; }
q(){ gate; run_one "$@" & }   # queue 1 run tôn trọng MAX luồng

BASE="--dense_mode full --dense_mix weighted_sum --dp 16"   # baseline "full" của mọi ablation

echo "########## EViKO v4.x ablations | MODE=$MODE MAX=$MAX groups='$GROUPS' ##########"

# ===== v4.1 — ARC (M1: share down/up + coeff per-layer) =====
if has arc; then
  q v4x_arc            $BASE --adapter_variant arc
  q v4x_arc_scale      $BASE --adapter_variant arc --adapter_scale_learn
  q v4x_arc_dp32       --dense_mode full --dp 32 --adapter_variant arc
fi

# ===== v4.2 — LoRA hybrid (M4: LoRA Q/V trên MHSA frozen) =====
if has lora; then
  q v4x_lora_qv_r4     $BASE --use_lora --lora_rank 4              # hybrid conv+LoRA
  q v4x_lora_qv_r8     $BASE --use_lora --lora_rank 8
  q v4x_lora_qkv_r4    $BASE --use_lora --lora_targets q,k,v
  q v4x_lora_only      --no_adapter --use_lora --lora_rank 8       # LoRA thuần (không conv-adapter)
fi

# ===== v4.3 — Tri-plane global path (A1) =====
if has triplane; then
  q v4x_triplane       $BASE --conv_extra triplane
  q v4x_triplane_ord   $BASE --conv_extra triplane --loss ordinal_ce
fi

# ===== v4.4 — Frequency-gated conv (A2) =====
if has freqgate; then
  q v4x_freqgate       $BASE --conv_extra freqgate
  q v4x_freqgate_ord   $BASE --conv_extra freqgate --loss ordinal_ce
fi

# ===== v4.5 — Context-Aware VPT (theo EVIKO_V4_VPT_DESIGN.md) =====
if has vpt; then
  q v4x_vpt_densebus   $BASE --use_vpt --vpt_ctx densebus          # ⭐ story chính
  q v4x_vpt_local      $BASE --use_vpt --vpt_ctx local
  q v4x_vpt_both       $BASE --use_vpt --vpt_ctx both
  q v4x_vpt_static     $BASE --use_vpt --vpt_ctx local --vpt_static  # cô lập context-aware vs prompt tĩnh
  q v4x_vpt_mean       $BASE --use_vpt --vpt_ctx densebus --vpt_pool mean
  q v4x_vpt_noshare    $BASE --use_vpt --vpt_ctx densebus --no_vpt_share_up
  q v4x_vpt_M2         $BASE --use_vpt --vpt_ctx densebus --vpt_len 2
  q v4x_vpt_M10        $BASE --use_vpt --vpt_ctx densebus --vpt_len 10
fi

# ===== A4 — Few-shot protocol (validation armor) =====
if has fewshot; then
  for K in 1 5 10; do
    q v4x_fewshot_full_k$K  $BASE --kshot $K
    q v4x_fewshot_lp_k$K    --no_adapter --kshot $K       # sàn linear-probe few-shot
  done
fi

# ===== Combos (đa nâng cấp) =====
if has combo; then
  q v4x_combo_vpt_lora     $BASE --use_vpt --vpt_ctx densebus --use_lora
  q v4x_combo_vpt_triplane $BASE --use_vpt --vpt_ctx densebus --conv_extra triplane
  q v4x_combo_all          $BASE --use_vpt --vpt_ctx densebus --use_lora --conv_extra triplane --loss ordinal_ce
fi

wait
echo "########## TRAINING XONG ##########"

# ===== POST-HOC (M5 ensemble + A3 quantize) — chạy sau khi có best.pt =====
if has post; then
  echo "##### M5 ENSEMBLE #####"
  ENS=""; for r in s2_dense_3dino v4x_lora_qv_r8 v4x_vpt_densebus v4x_triplane; do
    [[ -f "$ROOT/$r/best.pt" ]] && ENS="$ENS $ROOT/$r"; done
  [[ -n "$ENS" ]] && python -m eviko_conv.ext.ensemble --runs $ENS \
      --csv_path "$CSV" --data_root "$DATA_ROOT" --out "$ROOT/ensemble_v4x.json" || echo "(chưa đủ run để ensemble)"
  echo "##### A3 QUANTIZE (1-bit & 2-bit) trên full baseline #####"
  for b in 1 2; do
    [[ -f "$ROOT/s2_dense_3dino/best.pt" ]] && python -m eviko_conv.ext.quantize \
      --out_dir "$ROOT/s2_dense_3dino" --bits $b --csv_path "$CSV" --data_root "$DATA_ROOT" || echo "(chưa có s2_dense_3dino)"
  done
fi

# ===== BẢNG TỔNG (tái dùng khối SUMMARY của run.sh) =====
echo ""; echo "########## SUMMARY v4.x (mốc SOTA nội bộ = acc 65.71%) ##########"
python - "$ROOT" <<'PY'
import os, json, sys
root = sys.argv[1]; rows=[]
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d,"test_metrics.json")
    if not os.path.isfile(p): continue
    j=json.load(open(p)); t=j.get("test",{})
    rows.append((d, t.get("accuracy"), t.get("kappa"), t.get("mae"), t.get("off_by_one")))
w=max([len(r[0]) for r in rows]+[8]) if rows else 8
print(f"{'run'.ljust(w)}  acc      QWK      MAE    off1")
for d,acc,qwk,mae,off1 in rows:
    f=lambda x,p=3:(f"{x:.{p}f}" if isinstance(x,(int,float)) else "  -  ")
    star=" <" if (isinstance(acc,float) and acc*100>=65.71) else ""
    print(f"{d.ljust(w)}  {f(acc)}  {f(qwk,4)}  {f(mae)}  {f(off1)}{star}")
PY
echo "Xong. Artifact/json trong: $ROOT/<run>/"
