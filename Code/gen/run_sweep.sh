#!/usr/bin/env bash
# Short hyperparameter sweep (run on the VM from ~/work/Fixathon, inside tmux):
#   bash Code/gen/run_sweep.sh
# Each run: masked loss (TF_MASKED_LOSS=1), 6 epochs from the pretrained checkpoint, final weights saved as epoch_6.
# Then a fixed-seed eval (Code/gen/eval_loss.py) -> ../runs/sweep_eval.jsonl
set -uo pipefail
cd "$HOME/work/Fixathon"
mkdir -p Code/gen/sweep ../runs
for LR in 2e-5 5e-5 1e-4; do
  NAME="m_lr${LR}"
  CFG="Code/gen/sweep/${NAME}.yaml"
  sed -e "s|output_dir: .*|output_dir: \"../runs/sw_${NAME}\"|" \
      -e "s|learning_rate: .*|learning_rate: ${LR}|" \
      -e "s|num_train_epochs: .*|num_train_epochs: 6|" \
      -e "s|num_warmup_steps: .*|num_warmup_steps: 50|" Code/gen/finetune.yaml > "$CFG"
  echo "=== $NAME $(date +%H:%M)"
  TF_MASKED_LOSS=1 bash Code/gen/run_finetune.sh "$CFG" --save_every 6 > "../runs/sw_${NAME}.log" 2>&1
  echo "train exit $? $(date +%H:%M)"
  grep -o "Epoch: [0-9]*, Loss Train: [0-9.]*, Val: [0-9.]*" "../runs/sw_${NAME}.log"
  source "$HOME/work/venv/bin/activate"
  python Code/gen/eval_loss.py --ckpts "../runs/sw_${NAME}/epoch_6" --out ../runs/sweep_eval.jsonl 2>/dev/null | grep "^{"
  rm -f "../runs/sw_${NAME}/best/optimizer.bin" "../runs/sw_${NAME}/epoch_6/optimizer.bin"   # free disk
done
echo "SWEEP_DONE $(date +%H:%M)"
