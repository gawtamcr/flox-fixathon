#!/usr/bin/env bash
# Bird scalability test on the VM (inside tmux): add 3 airport / bird-strike species to the pipeline
# end to end and fine-tune ONE 6-species model from our final mammal model (ft1 epoch 10).
#   bash Code/gen/run_birds.sh            # after the inat_fetch loop wrote FETCH_DONE to ../runs/birds_fetch.log
# Stage timestamps -> ../runs/birds_stages.log (wall-clock cost of adding a taxon)
# Metrics -> ../runs/ctrl_summary_birds.jsonl, ../runs/birds_eval_loss.jsonl
set -uo pipefail
cd "$HOME/work/Fixathon"
source "$HOME/work/venv/bin/activate"
export TF_VAE="$HOME/work/ckpt/tangoflux_base/vae.safetensors" WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=../runs/birds_stages.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a $L; }
BIRDS=("canada goose" "jackdaw" "hooded crow")
CB=Dataset/processed/clips_birds
TB=Dataset/processed/tf_data_birds

grid() {  # $1 model dir  $2 prompts csv  $3 tag  $4 labelset
  local out="../out/ctrl_$3"
  python Code/gen/generate.py --prompts "$2" --model "$1" --tag "$3" --seeds 0 1 2 3 --out "$out" > "$out.log" 2>&1
  python Code/eval/biolingual.py --dir "$out" --out "$out/biolingual.csv" --emb "$out/emb.npz" --labelset "$4" >> "$out.log" 2>&1
  python Code/eval/controllability.py --gen "$out" --label "$3" --fig "$out/ctrl_$3.png" >> "$out.log" 2>&1
  python Code/eval/summarize_ctrl.py --gen "$out" --label "$3" --out ../runs/ctrl_summary_birds.jsonl
}

until grep -q FETCH_DONE ../runs/birds_fetch.log 2>/dev/null; do sleep 20; done
log "stage 0 fetch done"

python Code/data/build_clips.py cut --species "${BIRDS[@]}" --out $CB > ../runs/birds_data.log 2>&1
log "stage 1 cut done"
python Code/eval/biolingual.py --dir $CB --out $CB/biolingual_raw.csv --labelset all >> ../runs/birds_data.log 2>&1
log "stage 2 biolingual done"
python Code/data/build_clips.py captions --clips $CB --scores $CB/biolingual_raw.csv --out $TB \
  --min-target-p 0.10 --max-bird-p 1.0 --location-prefix $CB >> ../runs/birds_data.log 2>&1
python - <<'EOF' >> ../runs/birds_data.log 2>&1
import json, random
rng = random.Random(0)
for split in ("train", "val"):
    m = json.load(open(f"Dataset/processed/tf_data/{split}.json"))
    b = json.load(open(f"Dataset/processed/tf_data_birds/{split}.json"))
    mix = m + b
    rng.shuffle(mix)
    json.dump(mix, open(f"Dataset/processed/tf_data/{split}_6sp.json", "w"))
    print(f"{split}_6sp.json: {len(m)} mammal + {len(b)} bird entries")
EOF
python Code/eval/make_bird_prompts.py --captions $TB/clips_captioned.csv --out Code/gen >> ../runs/birds_data.log 2>&1
log "stage 3 captions + merge + prompts done"

# baselines while training runs: off-the-shelf TangoFlux (natural prompts, its best shot) and our mammal model
( grid ../ckpt/tangoflux_base Code/gen/prompts_ctrl_birds_natural.csv birds_zs all
  grid ../ckpt/ft1_e10 Code/gen/prompts_ctrl_birds.csv birds_e10 all
  log "baseline grids done" ) &
BG=$!

CFG=Code/gen/sweep/birds6.yaml
mkdir -p Code/gen/sweep
sed -e 's|output_dir: .*|output_dir: "../runs/birds6"|' \
    -e 's|train_file: .*|train_file: "Dataset/processed/tf_data/train_6sp.json"|' \
    -e 's|val_file: .*|val_file: "Dataset/processed/tf_data/val_6sp.json"|' \
    -e 's|test_file: .*|test_file: "Dataset/processed/tf_data/val_6sp.json"|' \
    -e 's|learning_rate: .*|learning_rate: 2e-5|' \
    -e 's|num_train_epochs: .*|num_train_epochs: 6|' \
    -e 's|num_warmup_steps: .*|num_warmup_steps: 50|' Code/gen/finetune.yaml > $CFG
log "stage 4 fine-tune start"
bash Code/gen/run_finetune.sh $CFG --save_every 3 \
  --load_from_checkpoint "$HOME/work/ckpt/ft1_e10/tangoflux.safetensors" > ../runs/birds6.log 2>&1
log "stage 4 fine-tune exit $?"

E=6; [ -d ../runs/birds6/epoch_6 ] || E=3
python Code/gen/export_ckpt.py ../runs/birds6/epoch_$E ../ckpt/tangoflux_base ../ckpt/birds6 > ../runs/birds_export.log 2>&1 \
  || { log "export failed"; exit 1; }
rm -f ../runs/birds6/*/optimizer.bin
log "stage 5 export epoch_$E done"
grid ../ckpt/birds6 Code/gen/prompts_ctrl_birds.csv birds6 all
log "stage 6a bird grid done"
grid ../ckpt/birds6 Code/gen/prompts_ctrl_score.csv birds6_mammals default
python Code/gen/eval_loss.py --ckpts ../ckpt/birds6 --out ../runs/birds_eval_loss.jsonl > /dev/null 2>&1
log "stage 6b forgetting check done"
wait $BG
log "BIRDS_DONE"
