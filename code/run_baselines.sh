#!/usr/bin/env bash
# =============================================================================
# BASELINE — chạy theo PROTOCOL.md (xem file đó trước khi sửa bất kỳ số nào).
#
#   effective batch = 8 · AMP bfloat16 · NW=8 · seed 42 · 30 epoch
#   early_stop = accuracy · 5 lớp KL (--mode ordinal)
#
# Ưu tiên: 3 baseline CỔNG KIỂM CHỨNG chạy trước (densenet121, resnet18, mobilenetv2).
# Nếu 3 cái này ra ≈65.7 / 65.2 / 65.6 thì harness đúng, các số v4 sau đó mới đáng tin.
#
# Dùng:  bash run_baselines.sh [OUT_ROOT] [-- chỉ_chạy_model...]
#   bash run_baselines.sh                          # 3 baseline lõi rồi tới phần còn lại
#   bash run_baselines.sh /path/out -- densenet    # chỉ chạy densenet
#   setsid bash run_baselines.sh > ../output/baselines.master.log 2>&1 < /dev/null &
# =============================================================================
set -u
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
cd "$(dirname "$0")/baselines"

OUT_ROOT="${1:-/network-volume/hieupt-data/evk/output/baselines}"
shift 2>/dev/null || true
[[ "${1:-}" == "--" ]] && shift
ONLY=("$@")

# ---- PROTOCOL (khớp PROTOCOL.md §1) ----
EPOCHS=30; TRAIN_BS=8; EVAL_BS=4; NW=8; SEED=42; METRIC=accuracy; MODE=ordinal

# ---- THỨ TỰ: theo ĐIỂM CÔNG BỐ giảm dần (nguồn: bảng slide GSOFT; acc% trong ngoặc) ----
# 3 cái đầu đồng thời là CỔNG KIỂM CHỨNG harness — nếu chúng không ra gần số công bố
# thì mọi số v4 phía sau đều không đáng tin.
MODELS=(
  densenet            # 66.35  <-- cổng kiểm chứng
  resnet18            # 66.01  <-- cổng kiểm chứng
  mobilenetv2         # 65.40  <-- cổng kiểm chứng
  densetransformer    # 65.10  (Ours New — của nhóm)
  convpass            # 64.85
  eviko_v3            # 63.63  (Ours Old — của nhóm)
  ssf                 # 63.14
  swin                # 62.29
  vit                 # 61.74
  lora                # 60.33
  dvpt                # 60.02
  efficientnet        # 59.78
  evp                 # 59.23
  adaptformer         # 58.13
  vpt                 # 54.89
  denseswin2          # (chưa công bố — biến thể của nhóm, chạy cuối)
)
[[ ${#ONLY[@]} -gt 0 ]] && MODELS=("${ONLY[@]}")

mkdir -p "$OUT_ROOT"
echo "########## BASELINES — ${#MODELS[@]} model | effective_bs=$((TRAIN_BS)) AMP NW=$NW seed=$SEED ##########"

for m in "${MODELS[@]}"; do
  out="$OUT_ROOT/$m"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]]; then
    echo "[$(date +%H:%M:%S)] SKIP  $m (đã xong)"; continue
  fi
  # chống chạy chồng: nếu đã có process cho out_dir này -> đợi
  while pgrep -f -- "--out_dir $out " >/dev/null 2>&1; do
    echo "[$(date +%H:%M:%S)] WAIT  $m (đang chạy ở tiến trình khác)"; sleep 60
  done
  echo "[$(date +%H:%M:%S)] START $m"
  python -m "$m.train" \
      --out_dir "$out" --mode "$MODE" \
      --epochs "$EPOCHS" --train_bs "$TRAIN_BS" --eval_bs "$EVAL_BS" \
      --num_workers "$NW" --seed "$SEED" --early_stop_metric "$METRIC" \
      --amp \
    > "$OUT_ROOT/$m.log" 2>&1 \
    && echo "[$(date +%H:%M:%S)] DONE  $m" \
    || echo "[$(date +%H:%M:%S)] FAIL  $m  (xem $OUT_ROOT/$m.log; NVML assert = OOM -> giảm batch)"
done

echo ""; echo "########## SUMMARY (mốc paper: densenet 65.75 · resnet18 65.16 · mobilenet 65.56) ##########"
python - "$OUT_ROOT" <<'PY'
import os, json, sys
root = sys.argv[1]; rows = []
for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
    p = os.path.join(root, d, "test_evaluation", "test_metrics.json")
    mp = os.path.join(root, d, "meta.json")
    if not os.path.isfile(p): continue
    j = json.load(open(p)); m = json.load(open(mp)) if os.path.isfile(mp) else {}
    pv = (m.get("peak_vram") or {}).get("reserved_gb")
    rows.append((d, j.get("accuracy"), j.get("kappa"), m.get("trainable_params"), pv))
w = max([len(r[0]) for r in rows] + [8]) if rows else 8
num = lambda x, fmt, dash="   -   ": (format(x, fmt) if isinstance(x, (int, float)) else dash)
print(f"{'model'.ljust(w)}   acc%     QWK       params      VRAM")
for d, a, k, n, pv in rows:
    acc = num(a * 100, "6.2f") if isinstance(a, float) else "   -  "
    print(f"{d.ljust(w)}  {acc}  {num(k,'7.4f')}  {num(n,'>11,')}  {num(pv,'6.2f')}GB")
PY
