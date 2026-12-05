#!/usr/bin/env bash
# Sync code + training clips Mac -> VM, or pull generated audio VM -> Mac.
#   VM=1.2.3.4 bash Code/remote/sync.sh push      # Code/ + kept clips + tf_data JSON
#   VM=1.2.3.4 bash Code/remote/sync.sh pull out/pack_v0
set -euo pipefail
: "${VM:?set VM=<public ip>}"
U="${VMUSER:-fixathon}"
KEY="$HOME/.ssh/id_nebius_fixathon"
SSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new"
cd "$(dirname "$0")/../.."
case "$1" in
  push)
    $SSH "$U@$VM" "mkdir -p ~/work/Fixathon/Dataset/processed"
    rsync -az -e "$SSH" --exclude '__pycache__' Code "$U@$VM:~/work/Fixathon/"
    rsync -az -e "$SSH" Dataset/processed/tf_data "$U@$VM:~/work/Fixathon/Dataset/processed/"
    rsync -a -e "$SSH" --files-from=Dataset/processed/tf_data/kept_files.txt . "$U@$VM:~/work/Fixathon/"
    ;;
  pull)
    mkdir -p "Dataset/processed/$(basename "$2")"
    rsync -az -e "$SSH" "$U@$VM:~/work/$2/" "Dataset/processed/$(basename "$2")/"
    ;;
  *) echo "usage: push | pull <path under ~/work>"; exit 1;;
esac
