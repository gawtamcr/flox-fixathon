#!/usr/bin/env bash
# Final stage on the VM (inside tmux), for a chosen exported checkpoint:
#   bash Code/gen/run_final.sh <ckpt_name under ~/work/ckpt> <label>
# 1. CFG sweep (3.0 / 7.0; 4.5 exists from the probe) on the control grid -> ../runs/ctrl_summary.jsonl
# 2. pick the CFG with the best roe count within±1 (ties: species), generate pack_v1 (roe deer + wolf, 6 seeds)
# 3. regenerate a seeded zero-shot pack (pack_v0s) for listening-test comparison clips
set -uo pipefail
cd "$HOME/work/Fixathon"
source "$HOME/work/venv/bin/activate"
CK="../ckpt/$1"; L="$2"
log() { echo "[$(date +%H:%M)] $*"; }
grid() {  # $1 cfg  $2 out-label
  local out="../out/ctrl_$2"
  python Code/gen/generate.py --prompts Code/gen/prompts_ctrl_score.csv --model "$CK" --tag "$2" --seeds 0 1 2 3 --cfg "$1" --out "$out" > "$out.log" 2>&1
  python Code/eval/biolingual.py --dir "$out" --out "$out/biolingual.csv" --emb "$out/emb.npz" >> "$out.log" 2>&1
  python Code/eval/controllability.py --gen "$out" --label "$2" --fig "$out/ctrl_$2.png" >> "$out.log" 2>&1
  python Code/eval/summarize_ctrl.py --gen "$out" --label "$2" --out ../runs/ctrl_summary.jsonl
}
log "CFG sweep on $L"
grid 3.0 "${L}_cfg3"
grid 7.0 "${L}_cfg7"
CFG=$(python - "$L" <<'EOF'
import json, sys
L = sys.argv[1]
rows = {r["label"]: r for r in map(json.loads, open("../runs/ctrl_summary.jsonl"))}
cands = {"4.5": rows.get(L), "3.0": rows.get(f"{L}_cfg3"), "7.0": rows.get(f"{L}_cfg7")}
cands = {k: v for k, v in cands.items() if v}
best = max(cands, key=lambda k: (cands[k].get("roe_count_within1", 0) + cands[k].get("roe_species", 0), cands[k].get("roe_species", 0)))
print(best)
EOF
)
log "best cfg=$CFG"
for p in Code/gen/prompts_v1_deer.csv Code/gen/prompts_v1_wolf.csv; do
  python Code/gen/generate.py --prompts "$p" --model "$CK" --tag v1 --seeds 0 1 2 3 4 5 --cfg "$CFG" --out ../out/pack_v1 >> ../out/pack_v1.log 2>&1
done
python Code/eval/biolingual.py --dir ../out/pack_v1 --out ../out/pack_v1/biolingual.csv --emb ../out/pack_v1/emb.npz >> ../out/pack_v1.log 2>&1
python Code/eval/controllability.py --gen ../out/pack_v1 --label pack_v1 >> ../out/pack_v1.log 2>&1
echo "{\"final_ckpt\": \"$1\", \"label\": \"$L\", \"cfg\": $CFG}" > ../out/pack_v1/final_choice.json
log "pack_v1 done"
python Code/gen/generate.py --prompts Code/gen/prompts_v0.csv --tag v0s --seeds 0 1 2 3 --out ../out/pack_v0s > ../out/pack_v0s.log 2>&1
python Code/eval/biolingual.py --dir ../out/pack_v0s --out ../out/pack_v0s/biolingual.csv --emb ../out/pack_v0s/emb.npz >> ../out/pack_v0s.log 2>&1
log "FINAL_DONE"
