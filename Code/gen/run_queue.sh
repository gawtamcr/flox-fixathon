#!/usr/bin/env bash
# Overnight queue (VM, inside tmux), runs after run_sweep.sh:
#   1. pick the sweep LR with the lowest fixed-seed val_masked
#   2. run C: masked loss + composed clips (train_mix.json), 8 epochs at that LR
#   3. control-grid probe (generate -> BioLingual -> controllability -> summary) for the sweep winner and run C
# Results: ../runs/sweep_eval.jsonl (loss), ../runs/ctrl_summary.jsonl (control metrics), ../runs/queue.log
set -uo pipefail
cd "$HOME/work/Fixathon"
source "$HOME/work/venv/bin/activate"
log() { echo "[$(date +%H:%M)] $*"; }

until grep -q SWEEP_DONE ../runs/sweep.log 2>/dev/null; do sleep 30; done
BEST=$(python - <<'EOF'
import json
rows = [json.loads(l) for l in open("../runs/sweep_eval.jsonl") if "sw_m_lr" in l]
best = min(rows, key=lambda r: r["val_masked"])
print(best["ckpt"].split("sw_m_lr")[1].split("/")[0])
EOF
)
log "sweep winner lr=$BEST"

probe() {  # $1 = accelerate state dir, $2 = label
  local ck="../ckpt/$2" out="../out/ctrl_$2"
  python Code/gen/export_ckpt.py "$1" ../ckpt/tangoflux_base "$ck" > /dev/null 2>&1 || { log "export failed $2"; return; }
  python Code/gen/generate.py --prompts Code/gen/prompts_ctrl_score.csv --model "$ck" --tag "$2" --seeds 0 1 2 3 --out "$out" > "$out.log" 2>&1
  python Code/eval/biolingual.py --dir "$out" --out "$out/biolingual.csv" --emb "$out/emb.npz" >> "$out.log" 2>&1
  python Code/eval/controllability.py --gen "$out" --label "$2" --fig "$out/ctrl_$2.png" >> "$out.log" 2>&1
  python Code/eval/summarize_ctrl.py --gen "$out" --label "$2" --out ../runs/ctrl_summary.jsonl
}

# run C: masked loss + composed clips
NAME="C_mix_lr${BEST}"
CFG="Code/gen/sweep/${NAME}.yaml"
sed -e "s|output_dir: .*|output_dir: \"../runs/${NAME}\"|" \
    -e "s|train_file: .*|train_file: \"Dataset/processed/tf_data/train_mix.json\"|" \
    -e "s|learning_rate: .*|learning_rate: ${BEST}|" \
    -e "s|num_train_epochs: .*|num_train_epochs: 8|" \
    -e "s|num_warmup_steps: .*|num_warmup_steps: 50|" Code/gen/finetune.yaml > "$CFG"
log "start $NAME"
TF_MASKED_LOSS=1 bash Code/gen/run_finetune.sh "$CFG" --save_every 8 > "../runs/${NAME}.log" 2>&1
log "train exit $? ($NAME)"
python Code/gen/eval_loss.py --ckpts "../runs/${NAME}/epoch_8" --out ../runs/sweep_eval.jsonl 2>/dev/null | grep "^{"
rm -f "../runs/${NAME}/best/optimizer.bin" "../runs/${NAME}/epoch_8/optimizer.bin"

log "probe sweep winner"
probe "../runs/sw_m_lr${BEST}/epoch_6" "sw_lr${BEST}"
log "probe $NAME"
probe "../runs/${NAME}/epoch_8" "C_lr${BEST}"
log "QUEUE_DONE"
