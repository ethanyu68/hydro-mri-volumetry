#!/usr/bin/env bash
# Makes the trainer visible to nnU-Net by linking it into nnunetv2/training/nnUNetTrainer/variants/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="$(python -c 'import nnunetv2, os; print(os.path.join(os.path.dirname(nnunetv2.__file__), "training", "nnUNetTrainer", "variants"))')"
ln -sf "$HERE/nnunet_trainer/nnUNetTrainerDenseNet.py" "$DST/nnUNetTrainerDenseNet.py"
echo "linked nnUNetTrainerDenseNet.py into $DST"
