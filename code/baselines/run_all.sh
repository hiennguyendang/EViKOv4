#!/usr/bin/env bash
# Chạy TẤT CẢ baseline tuần tự (1 run/lượt — server nhỏ). Resume-safe: đã có test_metrics.json -> skip.
# Dùng:  bash run_all.sh [OUT_ROOT]
set -u
cd "$(dirname "$0")"
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT_ROOT="${1:-/network-volume/hieupt-data/evk/output/baselines}"

# thứ tự: backbone full-FT -> PEFT -> biến thể nhóm
MODELS=(
  densenet resnet18 mobilenetv2 efficientnet vit
  vpt adaptformer evp ssf dvpt convpass lora
  swin denseswin2 densetransformer eviko_v3
)

for m in "${MODELS[@]}"; do
  out="$OUT_ROOT/$m"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]]; then
    echo "[$(date +%H:%M:%S)] SKIP  $m (đã xong)"; continue
  fi
  echo "[$(date +%H:%M:%S)] START $m -> $out"
  bash "$m/scripts/train.sh" "$out" || echo "[$(date +%H:%M:%S)] FAIL  $m"
done

echo ""; echo "######## SUMMARY ########"
python - "$OUT_ROOT" <<'PY'
import os, json, sys
root = sys.argv[1]; rows = []
for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
    p = os.path.join(root, d, "test_evaluation", "test_metrics.json")
    mp = os.path.join(root, d, "meta.json")
    if not os.path.isfile(p): continue
    j = json.load(open(p)); m = json.load(open(mp)) if os.path.isfile(mp) else {}
    rows.append((d, j.get("accuracy"), j.get("kappa"), m.get("trainable_params")))
w = max([len(r[0]) for r in rows] + [8]) if rows else 8
print(f"{'model'.ljust(w)}  acc%    QWK     params")
for d, a, k, n in rows:
    a = f"{a*100:.2f}" if isinstance(a, (int, float)) else "  -  "
    k = f"{k:.4f}" if isinstance(k, (int, float)) else "  -  "
    n = f"{n:,}" if isinstance(n, int) else "  -  "
    print(f"{d.ljust(w)}  {a}  {k}  {n}")
PY
