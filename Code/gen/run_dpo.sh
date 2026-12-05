#!/usr/bin/env bash
# Preference tuning (DPO) of the final model with a bioacoustic reward. Run on a GPU VM (inside tmux):
#   bash ~/work/Fixathon/Code/gen/run_dpo.sh
# Needs: bootstrap_vm.sh + patch_tangoflux.py done, ~/work/ckpt/ft1_e10 (export dir), Dataset/processed/{clips,tf_data}.
set -uo pipefail
cd "$HOME/work/Fixathon"
source "$HOME/work/venv/bin/activate"
export TF_VAE="$HOME/work/ckpt/tangoflux_base/vae.safetensors" WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=../ckpt/ft1_e10
log() { echo "[$(date +%H:%M)] $*"; }

log "generate candidates (200 prompts x 4 seeds)"
python Code/gen/generate.py --prompts Code/gen/prompts_dpo.csv --model $CK --tag dpo --seeds 0 1 2 3 --out ../out/dpo_gen > ../out/dpo_gen.log 2>&1
python Code/eval/biolingual.py --dir ../out/dpo_gen --out ../out/dpo_gen/biolingual.csv >> ../out/dpo_gen.log 2>&1
python Code/eval/controllability.py --gen ../out/dpo_gen --label dpo_gen >> ../out/dpo_gen.log 2>&1
python Code/gen/make_dpo_pairs.py pairs --gen ../out/dpo_gen --out Dataset/processed/tf_data/dpo_train.json

CFG=Code/gen/sweep/dpo.yaml
mkdir -p Code/gen/sweep
sed -e 's|train_file: .*|train_file: "Dataset/processed/tf_data/dpo_train.json"|' \
    -e 's|output_dir: .*|output_dir: "../runs/dpo"|' -e 's|learning_rate: .*|learning_rate: 1e-5|' \
    -e 's|num_train_epochs: .*|num_train_epochs: 5|' -e 's|num_warmup_steps: .*|num_warmup_steps: 10|' \
    -e 's|per_device_batch_size: .*|per_device_batch_size: 4|' Code/gen/finetune.yaml > $CFG
log "DPO training"
accelerate launch --config_file Code/gen/accelerate_1gpu.yaml "$HOME/work/TangoFlux/tangoflux/train_dpo.py" \
  --config $CFG --checkpointing_steps epoch --seed 0 --load_from_checkpoint $CK/tangoflux.safetensors > ../runs/dpo.log 2>&1
log "train exit $?"

for E in 2 5; do
  python Code/gen/export_ckpt.py ../runs/dpo/epoch_$E ../ckpt/tangoflux_base ../ckpt/dpo_e$E > /dev/null 2>&1 || { log "export e$E failed"; continue; }
  OUT=../out/ctrl_dpo_e$E
  python Code/gen/generate.py --prompts Code/gen/prompts_ctrl_score.csv --model ../ckpt/dpo_e$E --tag dpo_e$E --seeds 0 1 2 3 --out $OUT > $OUT.log 2>&1
  python Code/eval/biolingual.py --dir $OUT --out $OUT/biolingual.csv --emb $OUT/emb.npz >> $OUT.log 2>&1
  python Code/eval/controllability.py --gen $OUT --label dpo_e$E --fig $OUT/ctrl_dpo_e$E.png >> $OUT.log 2>&1
  python Code/eval/summarize_ctrl.py --gen $OUT --label dpo_e$E --out ../runs/ctrl_summary_dpo.jsonl
  rm -f ../runs/dpo/epoch_$E/optimizer.bin
done
log "DPO_DONE"
