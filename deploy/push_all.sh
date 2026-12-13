#!/usr/bin/env bash
# Run on YOUR LAPTOP, in the folder that holds the kit zip:   bash push_all.sh fraudguard-phase5.zip
# (extract it first:  unzip -p fraudguard-phase5.zip fraudguard/deploy/push_all.sh > push_all.sh)
#  1. copies + unzips the kit on VM1-VM5
#  2. renders the per-VM settings on VM4 (which has your secrets in .env) and hands each VM its folder
#  3. copies the replay data to VM1 and the model artifacts to VM5
# Everything passes through your laptop's SSH connection: the VMs need no keys to each other.
set -euo pipefail
ZIP="${1:-fraudguard-phase5.zip}"
[ -f "$ZIP" ] || { echo "kit zip $ZIP not found"; exit 1; }
eval "$(unzip -p "$ZIP" fraudguard/deploy/cluster.env | sed 's/[[:space:]]*#.*//' | grep '=')"
U=exouser
SSH="ssh -o StrictHostKeyChecking=accept-new"
SCP="scp -o StrictHostKeyChecking=accept-new -q"

echo "== 1. kit -> VM1..VM5"
for H in "$UI_PUBLIC" "$KAFKA_PUBLIC" "$STREAM_PUBLIC" "$DATA_PUBLIC" "$AGENTS_PUBLIC"; do
  $SCP "$ZIP" "$U@$H:~/"
  $SSH "$U@$H" "cd ~ && python3 -m zipfile -e $(basename "$ZIP") . && echo '   unzipped on '\$(hostname)"
done

echo "== 2. render per-VM settings on VM4 and distribute"
$SSH "$U@$DATA_PUBLIC" "cd ~/fraudguard && .venv/bin/python deploy/render.py"
copy_role() {   # copy_role <role> <public ip>
  $SSH "$U@$DATA_PUBLIC" "tar -C ~/fraudguard/deploy/out -cf - $1" \
    | $SSH "$U@$2" "mkdir -p ~/fraudguard/deploy/out && tar -C ~/fraudguard/deploy/out -xf - && echo '   $1 -> '\$(hostname)"
}
copy_role ui "$UI_PUBLIC"
copy_role kafka "$KAFKA_PUBLIC"
copy_role stream "$STREAM_PUBLIC"
copy_role agents "$AGENTS_PUBLIC"

echo "== 3. fraudTest.csv -> VM1 (~150 MB through your laptop, a few minutes), model artifacts -> VM5"
$SSH "$U@$DATA_PUBLIC" "cd ~/fraudguard && tar -cf - \$(ls data/fraudTest.csv data/phase4_holdout_start.txt 2>/dev/null)" \
  | $SSH "$U@$UI_PUBLIC" "mkdir -p ~/fraudguard && tar -C ~/fraudguard -xf - && du -sh ~/fraudguard/data"
$SSH "$U@$DATA_PUBLIC" "tar -C ~/fraudguard -cf - models/artifacts" \
  | $SSH "$U@$AGENTS_PUBLIC" "tar -C ~/fraudguard -xf - && ls ~/fraudguard/models/artifacts | tr '\n' ' '; echo"

cat <<NEXT

Done. Now, on each VM in this order (ssh exouser@<public ip>, then: cd ~/fraudguard && bash deploy/vm_up.sh <role>):
  1. VM2 kafka   $KAFKA_PUBLIC
  2. VM4 data    $DATA_PUBLIC
  3. VM3 stream  $STREAM_PUBLIC
  4. VM1 ui      $UI_PUBLIC
  5. VM5 agents  $AGENTS_PUBLIC   (first: bash scripts/llm_tunnel_setup.sh $LLM_IP)
NEXT
