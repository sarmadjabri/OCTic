set -eu
cd "$(dirname "$0")"
root=runs/patient-independent
python="$PWD/.venv/bin/python"
if [ ! -f "$root/dataset/manifest.json" ]; then
  base="$root/clean"
  if [ ! -f "$base/manifest.json" ]; then
    "$python" -m octic prepare --data data/OCT2026 --out "$base" --exclude-conflicts
  fi
  "$python" -m octic resplit --manifest "$base/manifest.json" --out "$root/dataset"
fi
# Muhammad Ghauri local jobs
systemd-run --user --unit=octic-study --collect --working-directory="$PWD" \
  -p Nice=12 -p CPUQuota=170% -p CPUQuotaPeriodSec=10ms -p MemoryHigh=12G -p MemoryMax=16G \
  -p RuntimeMaxSec=infinity -p "StandardOutput=append:$PWD/$root/progress.log" -p StandardError=inherit \
  /usr/bin/systemd-inhibit --what=idle:sleep --why='OCTic patient-independent study' \
  "$python" -u run.py --unattended "$root"
