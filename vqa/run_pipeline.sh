#!/usr/bin/env bash
# Extract CLEVRER slots for every method and split, then roll out each method's SlotFormer.
# Output: $OUT_DIR/<method>/{train,validation}[_rollout].pkl
#
# Usage (from the repository root): bash vqa/run_pipeline.sh [OUT_DIR] [METHOD ...]
#   OUT_DIR defaults to ./slots; METHODS default to all methods below.
#   Existing output files are skipped, so the script can be rerun (e.g. once a SlotFormer is trained).
#   A method whose SlotFormer checkpoint does not exist yet is extracted but not rolled out.
#   Extra arguments for vqa/extract_slots.py can be passed via $EXTRACT_ARGS.
#   Checkpoint paths below can be overridden with SLOT_CKPT_<METHOD> / SF_CKPT_<METHOD>.
#   W&B logging: set WANDB_LOGGING=online (default: disabled).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="${1:-./slots}"
shift || true
SPLITS=(validation train)

# Sets SLOT_CFG, SLOT_CKPT (slot model) and SF_CFG, SF_CKPT (SlotFormer) for a method.
set_method() {
  case "$1" in
    unislot)
      SLOT_CFG=configs/unislot/clevrer.yml
      SLOT_CKPT=${SLOT_CKPT_UNISLOT:-checkpoints/unislot_clevrer.pth}
      SF_CFG=configs/slotformer/unislot/clevrer.yml
      SF_CKPT=${SF_CKPT_UNISLOT:-checkpoints/slotformer_unislot_clevrer.pth} ;;
    slotcontrast)
      SLOT_CFG=configs/baselines/slotcontrast/clevrer.yml
      SLOT_CKPT=${SLOT_CKPT_SLOTCONTRAST:-checkpoints/slotcontrast_clevrer.pth}
      SF_CFG=configs/slotformer/slotcontrast/clevrer.yml
      SF_CKPT=${SF_CKPT_SLOTCONTRAST:-checkpoints/slotformer_slotcontrast_clevrer.pth} ;;
    videosaur)
      SLOT_CFG=configs/baselines/videosaur/clevrer.yml
      SLOT_CKPT=${SLOT_CKPT_VIDEOSAUR:-checkpoints/videosaur_clevrer.pth}
      SF_CFG=configs/slotformer/videosaur/clevrer.yml
      SF_CKPT=${SF_CKPT_VIDEOSAUR:-checkpoints/slotformer_videosaur_clevrer.pth} ;;
    *)
      echo "Unknown method: $1" >&2
      exit 1 ;;
  esac
}

if [ $# -gt 0 ]; then
  METHODS=("$@")
else
  METHODS=(unislot slotcontrast videosaur)
fi

for method in "${METHODS[@]}"; do
  echo "=== ${method} ==="
  set_method "${method}"
  if [ ! -f "${SLOT_CKPT}" ]; then
    echo "Skipping ${method}: slot-model checkpoint ${SLOT_CKPT} not found"
    continue
  fi
  for split in "${SPLITS[@]}"; do
    slots="${OUT_DIR}/${method}/${split}.pkl"
    if [ -f "${slots}" ]; then
      echo "Exists: ${slots}"
    else
      python -m vqa.extract_slots "${SLOT_CFG}" "${SLOT_CKPT}" \
        --split "${split}" --out "${slots}" --method "${method}" --wandb "${WANDB_LOGGING:-disabled}" ${EXTRACT_ARGS:-}
    fi

    rollout="${OUT_DIR}/${method}/${split}_rollout.pkl"
    if [ -f "${rollout}" ]; then
      echo "Exists: ${rollout}"
    elif [ -f "${SF_CKPT}" ]; then
      python -m vqa.rollout_slots "${SF_CFG}" "${SF_CKPT}" \
        --slots "${slots}" --out "${rollout}" --wandb "${WANDB_LOGGING:-disabled}"
    else
      echo "No SlotFormer checkpoint ${SF_CKPT} yet: rollout skipped for ${method}/${split}"
    fi
  done
done
