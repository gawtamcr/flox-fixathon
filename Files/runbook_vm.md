# Runbook: Nebius VM → zero-shot pack → fine-tune → results

Run Mac commands from the repo root: `cd ~/Desktop/Hackathon/Fixathon`.
Run VM commands after `ssh`-ing in.
Replace `<IP>` with the VM's public IP.

**Cost:** about $4.50/h while the VM is running. **Stop it whenever nothing is running on it** (step 10).

## 1. Create the VM (Nebius web console, ~5 min)
1. Open the Nebius console and check that the team credits show under **Billing**.
2. Go to **Create resource → Virtual machine**.
3. Set these fields:

| Field | Value |
|---|---|
| Region / project | `eu-north1` (where H100s are) |
| Platform | **NVIDIA H100** (`gpu-h100-sxm`) |
| Preset | **1 GPU · 16 vCPU · 200 GB RAM** (`1gpu-16vcpu-200gb`) |
| Boot disk image | **Ubuntu 22.04 with NVIDIA GPU drivers / CUDA**, from the image list. Not plain Ubuntu, which has no drivers. |
| Boot disk size | **200 GiB** (SSD) |
| Public IP | **Auto assign static IP** |
| Username | `fixathon` |
| SSH key | paste the contents of `~/.ssh/id_nebius_fixathon.pub` (one line, starts with `ssh-ed25519`) |

4. Click **Create** and wait until the status is **Running**.
5. Copy the **public IP**.

Teammates on other laptops can't use this key. To give them access, add their own public key to `~/.ssh/authorized_keys` on the VM after step 2.

## 2. Test the connection (Mac)
```bash
ssh -i ~/.ssh/id_nebius_fixathon fixathon@<IP> nvidia-smi
```
- Type `yes` at the host-key question.
- You should see **H100 80GB**.
- If you get `nvidia-smi: command not found`, the image has no GPU drivers. Recreate the VM with the GPU image.

## 3. Upload code + training clips (Mac, ~5–15 min on event WiFi)
```bash
VM=<IP> bash Code/remote/sync.sh push
```
This copies `Code/`, the training JSON, and the 1,220 training clips (618 MB) to `~/work/Fixathon` on the VM.

## 4. Install everything on the VM (~10–15 min, one time)
```bash
ssh -i ~/.ssh/id_nebius_fixathon fixathon@<IP>
bash ~/work/Fixathon/Code/remote/bootstrap_vm.sh            # venv, TangoFlux, 4 GB checkpoint, BioLingual
source ~/work/venv/bin/activate
python ~/work/Fixathon/Code/gen/patch_tangoflux.py ~/work/TangoFlux   # VAE from the snapshot, no gated download
cd ~/work/Fixathon && mkdir -p ../runs ../out
```
At the end, the last line should print `cuda True NVIDIA H100 ...`.

## 5. Pack v0: zero-shot samples (VM, ~15 min)
```bash
python Code/gen/generate.py --prompts Code/gen/prompts_v0.csv --tag v0 --seeds 0 1 2 3 4 5 --out ../out/pack_v0
python Code/eval/biolingual.py --dir ../out/pack_v0 --out ../out/pack_v0/biolingual.csv --emb ../out/pack_v0/emb.npz
```
This produces 21 prompts × 6 seeds = 126 clips. Each is checked by BioLingual: "does an independent model hear a wolf / roe deer?"

**Pull to the Mac and listen** (run on the Mac):
```bash
VM=<IP> bash Code/remote/sync.sh pull out/pack_v0           # → Dataset/processed/pack_v0/
open Dataset/processed/pack_v0
```

## 6. Smoke test fine-tuning end to end (VM, ~10 min)
Do this **before** the long run, so problems with export or generation show up now and not at 08:00.
```bash
bash Code/gen/run_finetune.sh Code/gen/finetune_smoke.yaml 2>&1 | tail -20
python Code/gen/export_ckpt.py ../runs/smoke/best ../ckpt/tangoflux_base ../ckpt/smoke
python Code/gen/generate.py --prompts Code/gen/prompts_ctrl_score.csv --model ../ckpt/smoke --tag smoke --seeds 0 --only rc3_1_near --out ../out/smoke
```
Success means all three commands finish and `../out/smoke/` contains one WAV.

## 7. Full fine-tune (VM, ~3 h, inside tmux so it survives disconnects)
```bash
rm -rf ../runs/smoke ../ckpt/smoke                  # free ~8 GB
tmux new -s ft
bash Code/gen/run_finetune.sh Code/gen/finetune.yaml 2>&1 | tee ../runs/ft1.log
# detach: Ctrl-b then d      reattach later: tmux attach -t ft
```
To monitor from a second ssh session:
```bash
tail -f ~/work/runs/ft1.log                       # step loss
grep -h "Loss Train" ~/work/runs/ft1.log          # per-epoch train/val loss
nvidia-smi                                        # GPU busy?
```
The best checkpoint (lowest val loss) is kept in `~/work/runs/ft1/best`.

## 8. Probe a checkpoint (VM, any time during training, ~10 min)
```bash
python Code/gen/export_ckpt.py ../runs/ft1/best ../ckpt/tangoflux_base ../ckpt/ft1_best
python Code/gen/generate.py --prompts Code/gen/prompts_ctrl_score.csv --model ../ckpt/ft1_best --tag v1 --seeds 0 1 2 3 --out ../out/ctrl_v1
python Code/gen/generate.py --prompts Code/gen/prompts_ctrl_natural.csv --tag v0 --seeds 0 1 2 3 --out ../out/ctrl_v0
for d in ctrl_v0 ctrl_v1; do python Code/eval/biolingual.py --dir ../out/$d --out ../out/$d/biolingual.csv --emb ../out/$d/emb.npz; done
python Code/eval/controllability.py --gen ../out/ctrl_v0 --label "zero-shot (v0)" --fig ../out/ctrl_v0.png
python Code/eval/controllability.py --gen ../out/ctrl_v1 --label "fine-tuned (v1)" --fig ../out/ctrl_v1.png
```
The question to answer: **does v1 hit the requested bark/howl count more often than v0?**

## 9. Pack v1 for Flox (VM, after training)
```bash
python Code/gen/generate.py --prompts Code/gen/prompts_v0.csv --model ../ckpt/ft1_best --tag v1 --seeds 0 1 2 3 4 5 --out ../out/pack_v1
python Code/eval/biolingual.py --dir ../out/pack_v1 --out ../out/pack_v1/biolingual.csv --emb ../out/pack_v1/emb.npz
```
Then pull it to the Mac (on the Mac): `VM=<IP> bash Code/remote/sync.sh pull out/pack_v1`.

## 10. Stop the VM (Nebius console)
- **Stop** whenever nothing is running. The disk is kept; only storage is billed.
- **Start** brings it back, but the public IP may change if it isn't static.
- At the very end, pull everything you need (`out/`, `runs/ft1.log`), then **Delete** the VM and its disk.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Permission denied (publickey)` | Wrong username (must be `fixathon`) or the key wasn't pasted. Check with `ssh -v`. |
| `CUDA out of memory` in training | Set `per_device_batch_size: 8` in `Code/gen/finetune.yaml`, re-push, rerun |
| Upload is very slow | Tell Claude. The clips can be rebuilt on the VM instead (iNat downloads are fast there). |
| Training loss is `nan` | Lower `learning_rate` to `1e-5` |
| VM disconnected mid-training | Training continues in tmux. `ssh` back in and run `tmux attach -t ft` |
