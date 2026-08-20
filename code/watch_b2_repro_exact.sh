#!/usr/bin/env bash
# Stops the detached B2->true_mix reproduction chain on the first formatted
# epoch-metric difference from the original B2 run.
set -euo pipefail

old_log="/network-volume/hungph-data/evk/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/runs/B2_c050/training_log.txt"
new_log="/network-volume/hungph-data/evk/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/repro_current_env_e10/b2_davpt_e10/training.stdout.log"
audit_log="/network-volume/hungph-data/evk/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/repro_current_env_e10/b2_exact_watch.log"
process_group="102864"

mkdir -p "$(dirname "$audit_log")"
printf '[%s] watch armed; exact formatted epoch comparison; pgid=%s\n' "$(date -u +%FT%TZ)" "$process_group" >> "$audit_log"

for epoch in $(seq 1 10); do
  while :; do
    old_line=$(rg "\\[E${epoch}\\] train " "$old_log" | tail -n 1 | sed -E 's/^.* - (\[E[0-9]+\] train .*)$/\1/')
    new_line=$(tr '\r' '\n' < "$new_log" | rg "^\[E${epoch}\\] train " | tail -n 1 || true)
    if [[ -n "$new_line" ]]; then
      if [[ "$new_line" != "$old_line" ]]; then
        {
          printf '[%s] MISMATCH E%s; terminating full reproduction group %s\n' "$(date -u +%FT%TZ)" "$epoch" "$process_group"
          printf 'old: %s\nnew: %s\n' "$old_line" "$new_line"
        } | tee -a "$audit_log"
        kill -TERM -- "-$process_group" 2>/dev/null || true
        exit 1
      fi
      printf '[%s] MATCH E%s: %s\n' "$(date -u +%FT%TZ)" "$epoch" "$new_line" | tee -a "$audit_log"
      break
    fi
    if ! kill -0 "$process_group" 2>/dev/null; then
      printf '[%s] STOPPED before E%s was emitted\n' "$(date -u +%FT%TZ)" "$epoch" >> "$audit_log"
      exit 2
    fi
    sleep 5
  done
done

printf '[%s] PASS exact E1-E10; B2 chain remains eligible to continue\n' "$(date -u +%FT%TZ)" | tee -a "$audit_log"
