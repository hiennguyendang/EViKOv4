#!/usr/bin/env bash
# PAUSE s2_dense_3dino_s42 sau khi xong epoch 11: kill run + kill master (để không tự chạy tiếp),
# GIỮ last.pt (E11) để --resume sau. KHÔNG ghi test_metrics -> run vẫn resumable, KHÔNG bị skip.
# Chờ user bảo chạy lại thì relaunch master (sẽ --resume s2 từ E12 -> xong -> nw32 -> arc).
set -u
LOG=/network-volume/hieupt-data/evk/output/eviko_v4_runs/logs/s2_dense_3dino_s42.log
WLOG=/network-volume/hieupt-data/evk/output/eviko_v4_runs/logs/_watch_s2s42.log
STOP_AT=11
MATCH='/s2_dense_3dino_s42 '     # dấu cách cuối -> KHÔNG khớp _nw32
echo "[watch $(date +%H:%M:%S)] canh s2_dense_3dino_s42, PAUSE sau E$STOP_AT" >> "$WLOG"

s2_running(){ for p in $(pgrep -f 'eviko_conv\.train'); do
  c=$(tr '\0' ' ' </proc/$p/cmdline 2>/dev/null); case "$c" in *"$MATCH"*) return 0;; esac; done; return 1; }

while true; do
  if s2_running; then
    last=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -oE '^\[E[0-9]+\]' | tail -1 | tr -dc '0-9')
    if [ -n "${last:-}" ] && [ "$last" -ge "$STOP_AT" ]; then
      sleep 15   # để last.pt(E$last) ghi xong
      # 1) kill master (chặn nó restart run / chạy tiếp nw32)
      for p in $(pgrep -f 'run_solo\.sh'); do
        c=$(tr '\0' ' ' </proc/$p/cmdline 2>/dev/null)
        case "$c" in "bash run_solo.sh"*) kill "$p" 2>/dev/null;; esac; done
      sleep 2
      # 2) kill chính run s2_dense_3dino_s42 (giữ last.pt)
      for p in $(pgrep -f 'eviko_conv\.train'); do
        c=$(tr '\0' ' ' </proc/$p/cmdline 2>/dev/null)
        case "$c" in *"$MATCH"*) kill "$p" 2>/dev/null;; esac; done
      echo "[watch $(date +%H:%M:%S)] PAUSED: s2_dense_3dino_s42 xong E$last -> killed run+master. Chờ user." >> "$WLOG"
      break
    fi
  fi
  sleep 30
done
