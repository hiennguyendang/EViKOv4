#!/usr/bin/env bash
# Watcher: nếu s3_mode_adjacent xong ~E10 mà best val acc (E1..E8) < 65% -> kill + ghi
# test_metrics.json marker để run_solo SKIP và chạy tiếp s2_dense_vitb. Tự thoát sau khi quyết định.
set -u
OUT=/network-volume/hieupt-data/evk/output/eviko_v4_runs/s3_mode_adjacent
LOG=/network-volume/hieupt-data/evk/output/eviko_v4_runs/logs/s3_mode_adjacent.log
WLOG=/network-volume/hieupt-data/evk/output/eviko_v4_runs/logs/_watch_adjacent.log
THRESH=65.0
echo "[watch $(date +%H:%M:%S)] start, ngưỡng ${THRESH}% @E10" >> "$WLOG"
while true; do
  last=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -oE '^\[E[0-9]+\]' | tail -1 | tr -dc '0-9')
  if [ -n "${last:-}" ] && [ "$last" -ge 10 ]; then
    best=$(tr '\r' '\n' < "$LOG" | grep -oE 'val loss [0-9.]+ acc [0-9.]+%' | grep -oE '[0-9.]+%' | tr -d '%' | sort -g | tail -1)
    [ -z "${best:-}" ] && { sleep 30; continue; }
    if awk "BEGIN{exit !($best < $THRESH)}"; then
      pkill -f 'eviko_conv[.]train.*s3_mode_adjacent'
      sleep 3
      bestk=$(tr '\r' '\n' < "$LOG" | grep -oE 'best_kappa=[0-9.]+' | grep -oE '[0-9.]+' | sort -g | tail -1)
      python3 - "$OUT" "$best" "${bestk:-0}" <<'PY'
import json,sys
out,acc,k=sys.argv[1],float(sys.argv[2]),float(sys.argv[3])
json.dump({"note":"stopped_early_by_user @E10 (val acc chua >65%)","stopped_early":True,
           "metrics_are":"val_best_KHONG_phai_test","best_epoch":10,
           "test":{"accuracy":acc/100.0,"kappa":k,"mae":None,"off_by_one":None}},
          open(out+"/test_metrics.json","w"),indent=2)
PY
      echo "[watch $(date +%H:%M:%S)] STOP: best val acc=${best}% < ${THRESH}% -> killed + skip-marker" >> "$WLOG"
    else
      echo "[watch $(date +%H:%M:%S)] KEEP: best val acc=${best}% >= ${THRESH}% -> de chay tiep" >> "$WLOG"
    fi
    break
  fi
  sleep 60
done
echo "[watch $(date +%H:%M:%S)] done" >> "$WLOG"
