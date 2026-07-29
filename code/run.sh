#!/usr/bin/env bash
# =============================================================================
# EViKO v4 — chạy tuần tự toàn bộ test plan (xem ../EVIKO_V4_TESTPLAN.md)
# Chạy từ thư mục `code/`:   bash run.sh   [STAGE...]
#   vd:  bash run.sh 1 2 3      # chỉ Stage 1,2,3
#        bash run.sh            # tất cả
# Mỗi run -> out_dir riêng, tự SKIP nếu đã có test_metrics.json (resume-safe).
# KHÔNG train lại cái đã xong. Cuối cùng in bảng tổng + gọi viz mỗi run.
# =============================================================================
set -u

# ---------- CHỈNH ĐƯỜNG DẪN Ở ĐÂY ----------
# Đường dẫn tính từ VỊ TRÍ run.sh lúc runtime (bền vững, không hardcode tuyệt đối).
#   run.sh nằm trong evk/  ->  WORKSPACE = thư mục cha của evk/  = evk (chứa code/ + docs/)
#   data/ và pretrained/ là ANH EM của WORKSPACE (../data, ../pretrained).
WORKSPACE="$(cd "$(dirname "$0")/.." && pwd)"        # thư mục cha của code/ (= evk workspace)
DATA="$(cd "$WORKSPACE/../data" && pwd)"             # data là anh em của workspace
PRETRAINED="$(cd "$WORKSPACE/../pretrained" && pwd)" # pretrained là anh em của workspace

DINO_CKPT="$PRETRAINED/3dino_vit_weights.pth"                 # 3DINO (gated HF) — HIỆN CHƯA CÓ trên server
VITB_CKPT="$PRETRAINED/vit_base_patch16_224_in21k.pth"       # ViT-B ImageNet ✓ có
VITL_CKPT="$PRETRAINED/vit_large_patch16_224_in21k.pth"      # ViT-L — CHƯA CÓ (chỉ Stage 6)
CSV="$DATA/unified_xray_mri_label.csv"                        # nhãn (mri_path,kl_grade,subset) ✓
DATA_ROOT="$DATA/SAG_3D_DESS_v2_full/MRI_Numpy/"             # thư mục .npz ✓ (9444 file)
ROOT="$WORKSPACE/output/eviko_v4_runs"                       # kết quả -> trong workspace (KHÔNG ghi vào data)
EPOCHS=30
NW=16
# ------------------------------------------

# ---------- ENV WORKAROUND SERVER (bắt buộc, xem memory eviko-v4-spine) ----------
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
# numpy<2 phải cài sẵn trong env.

STAGES="${*:-0 1 2 3 4 5 6}"
mkdir -p "$ROOT"
ES="--early_stop_metric kappa"          # chọn checkpoint theo QWK

has(){ echo " $STAGES " | grep -q " $1 "; }

# bs theo backbone (ViT-L / 3DINO-L nặng -> 4; base -> 8)
bs_for(){ case "$1" in vit_large|vit_3dino) echo 4;; *) echo 8;; esac; }
ckpt_for(){ case "$1" in
  vit_3dino) echo "$DINO_CKPT";; vit_large) echo "$VITL_CKPT";; *) echo "$VITB_CKPT";; esac; }

# run_one <out_name> <backbone> <extra-flags...>
run_one(){
  local name="$1" bb="$2"; shift 2
  local out="$ROOT/$name"
  local bs; bs=$(bs_for "$bb"); local ck; ck=$(ckpt_for "$bb")
  if [[ -f "$out/test_metrics.json" ]]; then
    echo "==[SKIP]== $name (đã có test_metrics.json)"; return
  fi
  echo "==[RUN ]== $name  (backbone=$bb bs=$bs)"
  python -m eviko_conv.train --backbone "$bb" --pretrained_path "$ck" \
      --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" \
      --epochs "$EPOCHS" --train_bs "$bs" --num_workers "$NW" $ES "$@" \
    || { echo "!! FAIL $name"; return; }
  python -m eviko_conv.viz --out_dir "$out" --csv_path "$CSV" --data_root "$DATA_ROOT" \
    || echo "!! viz FAIL $name"
}

# ===================== STAGE 0: sanity =====================
if has 0; then
  echo "########## STAGE 0 — sanity ##########"
  python -m eviko_conv.tests.test_dense || echo "!! test_dense FAIL"
fi

# ===================== STAGE 1: linear-probe baseline (⭐) =====================
if has 1; then
  echo "########## STAGE 1 — linear probe (sàn encoder) ##########"
  run_one "s1_lp_3dino_cls"  vit_3dino --no_adapter --pool cls
  run_one "s1_lp_3dino_mean" vit_3dino --no_adapter --pool mean
  run_one "s1_lp_vitb_cls"   vit_base  --no_adapter --pool cls
fi

# ===================== STAGE 2: tái lập v4 (mốc so) =====================
if has 2; then
  echo "########## STAGE 2 — v4 full (QWK-select) ##########"
  run_one "s2_dense_3dino" vit_3dino --dense_mode full --dense_mix weighted_sum --dp 16
  run_one "s2_dense_vitb"  vit_base  --dense_mode full --dense_mix weighted_sum --dp 16
fi

# ===================== STAGE 3: ablation cấu trúc DenseBus (⭐) =====================
if has 3; then
  echo "########## STAGE 3 — ablation DenseBus (3DINO) ##########"
  run_one "s3_mode_none"     vit_3dino --dense_mode none
  run_one "s3_mode_adjacent" vit_3dino --dense_mode adjacent
  # full = s2_dense_3dino (khỏi chạy lại)
  run_one "s3_mix_concat"    vit_3dino --dense_mode full --dense_mix concat
  run_one "s3_dp24"          vit_3dino --dense_mode full --dp 24
  run_one "s3_dp32"          vit_3dino --dense_mode full --dp 32
  run_one "s3_Winit_adj"     vit_3dino --dense_mode full --dense_W_init favor_adjacent

  # ----- TIER-1 UPGRADES (research ConvPass/Mona/Med-Adapter) — mỗi cái = baseline full + 1 nâng cấp -----
  run_one "s3b_scale_learn"  vit_3dino --dense_mode full --adapter_scale_learn          # E1 scaling s
  run_one "s3b_inln"         vit_3dino --dense_mode full --adapter_in_ln                # E2 Mona LN input
  run_one "s3b_ordinal"      vit_3dino --dense_mode full --loss ordinal_ce              # E3 ordinal loss
  run_one "s3b_multikernel"  vit_3dino --dense_mode full --conv_mode multikernel        # E4 kernel 3/5/7
  run_one "s3b_factorized"   vit_3dino --dense_mode full --conv_factorized              # E5 factorized conv
  run_one "s3b_deep_half"    vit_3dino --dense_mode full --adapter_layers deep_half     # E6 placement
  # combo 3 quick-win rẻ (E1+E2+E3):
  run_one "s3b_combo"        vit_3dino --dense_mode full --adapter_scale_learn --adapter_in_ln --loss ordinal_ce
fi

# ===================== STAGE 4: chống overfit =====================
if has 4; then
  echo "########## STAGE 4 — regularization ##########"
  run_one "s4_wd05"        vit_3dino --dense_mode full --weight_decay 0.05
  run_one "s4_wd05_drop1"  vit_3dino --dense_mode full --weight_decay 0.05 --head_dropout 0.1
  run_one "s4_drop3"       vit_3dino --dense_mode full --head_dropout 0.3
fi

# ===================== STAGE 5: CORN ordinal =====================
if has 5; then
  echo "########## STAGE 5 — CORN head/loss ##########"
  run_one "s5_corn_3dino" vit_3dino --dense_mode full --head corn --loss corn
fi

# ===================== STAGE 6: backbone-agnostic =====================
if has 6; then
  echo "########## STAGE 6 — ≥3 backbone (linear-probe vs +DenseBus) ##########"
  run_one "s6_lp_vitl"    vit_large --no_adapter
  run_one "s6_dense_vitl" vit_large --dense_mode full
  # 3DINO & ViT-B đã có từ Stage 1/2
fi

# ===================== BẢNG TỔNG =====================
echo ""; echo "########## SUMMARY (mốc SOTA nội bộ = acc 65.71%) ##########"
python - "$ROOT" <<'PY'
import os, json, sys
root = sys.argv[1]
rows = []
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d, "test_metrics.json")
    if not os.path.isfile(p): continue
    j = json.load(open(p))
    t = j.get("test", {})
    rows.append((d, j.get("backbone","?"), j.get("use_adapter",True),
                 t.get("accuracy"), t.get("kappa"), t.get("mae"), t.get("off_by_one"), j.get("ece")))
w = max([len(r[0]) for r in rows] + [8])
print(f"{'run'.ljust(w)}  backbone     adap  acc      QWK      MAE    off1   ECE")
for r in rows:
    d,bb,ad,acc,qwk,mae,off1,ece = r
    f=lambda x,p=3: (f"{x:.{p}f}" if isinstance(x,(int,float)) else "  -  ")
    star = " <" if (isinstance(acc,float) and acc*100>=65.71) else ""
    print(f"{d.ljust(w)}  {bb.ljust(10)}  {'LP' if not ad else 'DB'}    "
          f"{f(acc)}  {f(qwk,4)}  {f(mae)}  {f(off1)}  {f(ece) if ece else '  -  '}{star}")
print("\nĐọc Δ = (DB) − (LP) cùng backbone. Δ lớn & mode none<adjacent<full = contribution vững.")
PY
echo "Xong. Artifact hình/ά json nằm trong: $ROOT/<run>/"
