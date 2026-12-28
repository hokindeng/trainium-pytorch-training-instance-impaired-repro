#!/bin/bash
# run.sh -- start the reproducer on a trn2.48xlarge: 64 ranks on the 16 chips, inside the TorchNeuron container.
# Run it as root from this folder. The log is repro.log. WARNING: when the fault occurs the instance becomes
# impaired (both EC2 status checks fail, no SSH / SSM), so keep nothing on it that you need.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
IMG=${IMG:-public.ecr.aws/neuron/torch-neuronx:2.14.0-neuronx-py314-sdk2.33.1-ubuntu26.04}
# By default no NEURON_* variable is set: launches are asynchronous.
# Control (ran 107 minutes without the fault):  sudo NEURON_ENV="-e NEURON_LAUNCH_BLOCKING=1" ./run.sh
NEURON_ENV=${NEURON_ENV-}
CFG=${CFG:-repro.yaml}; LOG=${LOG:-repro.log}
mkdir -p "$HERE/pylib" "$HERE/neff_cache"
[ -f "$HERE/pylib/.ok" ] || { docker run --rm -v "$HERE/pylib":/pylib --entrypoint /usr/local/bin/python "$IMG" -m pip install -q --target /pylib safetensors pyyaml einops && touch "$HERE/pylib/.ok"; }
DEV=""; for d in $(seq 0 15); do DEV="$DEV --device=/dev/neuron$d"; done
nohup docker run --rm --name instance-impaired-repro $DEV --network host --shm-size=16g -v "$HERE":"$HERE" -w "$HERE" \
  -e PYTHONUNBUFFERED=1 -e PYTHONPATH="$HERE:$HERE/pylib" -e TORCH_NEURONX_NEFF_CACHE_DIR="$HERE/neff_cache" -e OMP_NUM_THREADS=2 \
  $NEURON_ENV \
  -e PATH=/usr/local/bin:/opt/aws/neuron/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin --entrypoint /usr/bin/env "$IMG" \
  torchrun --nproc_per_node 64 -m ltx_duplex.duplex.train --config "$HERE/$CFG" --device neuron > "$HERE/$LOG" 2>&1 < /dev/null &
echo "started (NEURON_ENV: ${NEURON_ENV:-none}), log: $HERE/$LOG"
echo "watch:   grep 'rank 0' $HERE/$LOG | tail"
echo "kernel:  dmesg -T | grep -E 'FWIO|DMA completion|fw layout'"
