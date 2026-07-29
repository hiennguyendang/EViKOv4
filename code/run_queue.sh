#!/usr/bin/env bash
# =============================================================================
# HÀNG ĐỢI — ưu tiên lấy được phép so sánh baseline vs v4 TRƯỚC KHI mất server.
#
# Lý do tồn tại file này: run_baselines.sh chạy tuần tự hết 16 model, không có chỗ
# xen kẽ. Thời gian trên server có hạn nên phải lấy số quan trọng nhất trước.
#
# Thứ tự:
#   0. đợi run resnet18 đang chạy kết thúc (không giết nó)
#   1. v4x_vpt_raw_ml   -> biến thể v4 mạnh nhất; ghép với densenet+resnet18 đã xong
#                          là đủ một phép so sánh có nghĩa  => IN BẢNG ngay sau bước này
#   2. mobilenetv2      -> baseline lõi thứ ba
#   3. eviko_v3         -> "Ours (Old)" của tiền bối, model y nguyên notebook
#   4. baseline còn lại -> run_baselines.sh tự SKIP cái đã xong
#
# Mọi run: bs=8 THẬT, AMP bf16, NW=8, seed 42, 30 epoch, early_stop=accuracy (PROTOCOL.md §1).
#
# CHỈ chạy 1 tiến trình này. Dùng:
#   setsid bash run_queue.sh <PID_ĐANG_CHẠY> > ../output/queue.master.log 2>&1 < /dev/null &
# =============================================================================
set -u
cd "$(dirname "$0")"
OUT_BASE="/network-volume/hieupt-data/evk/output/baselines"
OUT_V4="/network-volume/hieupt-data/evk/output/eviko_v4"
WAIT_PID="${1:-}"

say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

bang() {
  say "=== BẢNG SO SÁNH (cùng protocol: bs=8 thật, AMP, NW=8, seed 42) ==="
  python - "$OUT_BASE" "$OUT_V4" <<'PY'
import os, json, sys
base, v4 = sys.argv[1], sys.argv[2]
rows = []
for grp, m in (("baseline", "densenet"), ("baseline", "resnet18"),
               ("baseline", "mobilenetv2"), ("ours-old", "eviko_v3")):
    p = os.path.join(base, m, "test_evaluation", "test_metrics.json")
    if os.path.isfile(p):
        j = json.load(open(p)); ba = j.get("test_best_acc") or j
        rows.append((grp, m, ba.get("accuracy"), ba.get("kappa")))
for name in ("v4x_vpt_raw_ml",):
    p = os.path.join(v4, name, "test_metrics.json")
    if os.path.isfile(p):
        j = json.load(open(p)); ba = j.get("test_best_acc") or j.get("test", {})
        rows.append(("ours-v4", name, ba.get("accuracy"), ba.get("kappa")))
if not rows:
    print("  (chưa có kết quả nào)"); raise SystemExit
w = max(len(r[1]) for r in rows)
print(f"  {'nhóm':9} {'run'.ljust(w)}   acc%     QWK")
for g, n, a, k in sorted(rows, key=lambda r: -(r[2] or 0)):
    f = lambda x, m=1: f"{x*m:6.2f}" if isinstance(x, float) else "   -  "
    print(f"  {g:9} {n.ljust(w)}  {f(a,100)}  {f(k)}")
print("\n  CHỈ so trong bảng này (cùng protocol). KHÔNG so với số trong paper —")
print("  paper chạy harness khác, so chéo là táo với cam.")
PY
}

# CẢNH BÁO: KHÔNG dùng `kill -0` để đợi. Process bị mồ côi (do ta kill tiến trình cha
# để chen hàng) sẽ thành ZOMBIE khi xong, và `kill -0` TRẢ VỀ THÀNH CÔNG trên zombie
# vì entry PID vẫn còn — container này PID 1 không reap. Đã từng kẹt 1.5 giờ vì lỗi đó.
# Phải đọc state trong /proc và coi Z (zombie) là ĐÃ XONG.
still_alive() {
  local p="$1" st
  [[ -r "/proc/$p/stat" ]] || return 1
  st=$(awk '{print $3}' "/proc/$p/stat" 2>/dev/null) || return 1
  [[ -n "$st" && "$st" != "Z" ]]
}

if [[ -n "$WAIT_PID" ]] && still_alive "$WAIT_PID"; then
  say "đợi PID $WAIT_PID kết thúc..."
  while still_alive "$WAIT_PID"; do sleep 60; done
  say "PID $WAIT_PID đã xong."
else
  say "PID '${WAIT_PID:-none}' không còn chạy (hoặc là zombie) -> đi tiếp ngay."
fi

# v4 chạy TRƯỚC vì đây là số cần nhất. Nếu SDPA có regression thì nó lộ ngay ở epoch 1
# (~12 phút), nên không cần smoke test riêng — bản thân run này đã là smoke test.
say "=== [1/4] v4x_vpt_raw_ml — v4 mạnh nhất, bs=8 thật ==="
bash run_eviko_v4.sh "$OUT_V4" -- v4x_vpt_raw_ml
bang

say "=== [2/4] mobilenetv2 ==="
bash run_baselines.sh "$OUT_BASE" -- mobilenetv2
bang

say "=== [3/4] eviko_v3 'Ours (Old)' ==="
bash run_baselines.sh "$OUT_BASE" -- eviko_v3
bang

say "=== [4/4] các baseline còn lại ==="
bash run_baselines.sh "$OUT_BASE"
bang

say "HẾT HÀNG ĐỢI."
