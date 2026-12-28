# trn2.48xlarge becomes impaired during PyTorch training: DMA completion timeout, then "fw layout read failed (-110)"

**Area:** driver / firmware / runtime · **Effect:** the whole instance is lost, with no Python error · **Status:** with the SDK 2.33.1 container, reproduced with this repository in three of three asynchronous runs, on driver 2.32.6.0 (after 21 and about 4 minutes of steps) and on driver 2.32.27.0 (after about 3 minutes). With driver 2.32.27.0 and the SDK 2.34.1 container, one run of about 40 minutes did not fail · **Run time:** 10 to 30 minutes of loading and compiling, then minutes of steps

A training run on the native TorchNeuron backend (64 ranks on the 16 devices of one trn2.48xlarge) makes the instance unusable. The Python processes get no error. The serial console ends with:

```
[ 3921.014946] sysfs failed to read power utilization data from FWIO, skipped 0 log messages
[ 3921.099367] neuron:ndma_memcpy_wait_for_completion: DMA completion timeout on nd01 for UDMA_ENG_128 q0 tx desc count 2 rx desc count 2
[ 3921.099411] nd1: fw layout read failed (-110), retrying every 10000ms
[ 3921.099430] neuron:ndma_memcpy_wait_for_completion: DMA completion timeout on nd02 for UDMA_ENG_128 q0 tx desc count 2 rx desc count 2
```

Then both EC2 status checks report `impaired` and SSH / SSM stop answering. Every instance we rebooted stayed impaired.

We have lost 14 instances this way between December 25 and 28, 2026: 11 with the original training run and 3 with the program in this repository. The original program uses trained weights and real data that we cannot share. This repository is the same training code with random weights and random data.

## Reproducer runs

| Run | Driver | Container | `NEURON_LAUNCH_BLOCKING` | Step time | Steps | Time in steps | Result |
|---|---|---|---|---|---|---|---|
| A | 2.32.6.0 | SDK 2.33.1 | 1 | 10.1 s | 20 | 3 min | no fault, stopped by us |
| B (same boot, right after A) | 2.32.6.0 | SDK 2.33.1 | not set | 7.2 s | 180 | 21 min | **fault**, nd01 and nd02 |
| C | 2.32.6.0 | SDK 2.33.1 | 1 | 10.1 s | 640 | 107 min | no fault, stopped by us |
| D (same boot, right after C) | 2.32.6.0 | SDK 2.33.1 | not set | 7.3 s | 30 | about 4 min | **fault**, nd00 and nd03 |
| E (another instance) | **2.32.27.0** | SDK 2.33.1 | not set | 7.3 s | 20 logged, about 28 | about 3 min | **fault**, nd03 and nd00 |
| F (another instance) | **2.32.27.0** | **SDK 2.34.1** | not set | 7.5 s | 320 | about 40 min | no fault, the Capacity Block ended |

The step lines of rank 0 are in [`results/`](results/).

## What we know

- **`NEURON_LAUNCH_BLOCKING=1` makes the fault rarer, it does not prevent it.** On driver 2.32.6.0, over the original training and the reproducer: 11 instances lost in about 4 hours of steps with asynchronous launches, 2 instances lost in about 19 hours with `NEURON_LAUNCH_BLOCKING=1`. Those 2 ran the original training.
- **`NEURON_RT_DBG_ZEROCOPY=0` does not prevent it**, with or without `NEURON_LAUNCH_BLOCKING=1`.
- **Driver 2.32.27.0 alone does not fix it.** Run E failed on it, with the SDK 2.33.1 container. Before that, on the same instance and in the same boot, the original training ran there without the fault for 22 minutes with asynchronous launches and about 12 hours with `NEURON_LAUNCH_BLOCKING=1`, in the SDK 2.34.1 container and with another frame size for the 12 hours.
- **Driver 2.32.27.0 together with the SDK 2.34.1 container has not failed so far**, but the runs are too short to call it fixed: about 40 minutes (run F) and 22 minutes (original training) with asynchronous launches, on two instances. On driver 2.32.6.0 one asynchronous run lasted 2 h 15 min before the fault, and the original training failed in the SDK 2.34.1 container too.
- **The first sign is always the driver's own power reading.** On all 14 lost instances the failed power read comes first and the DMA timeout 84 to 88 ms later ([`logs/kernel_lines.txt`](logs/kernel_lines.txt)). What stopped the device before that is not visible in the log.
- **It is not one bad host.** The lost instances were on at least five hosts, and several had run for hours before.
- **It is not the weights, the data or a particular batch.** Random ones are enough, and two runs with identical logged losses failed at different steps (441 and 925).
- **It needs training steps.** It never occurred while an instance was idle, downloading or compiling.
- **Power looks normal.** Device power, read every 10 s, was no higher in the failing runs than in the control.
- An older model of the same code base ran more than 40 hours with asynchronous launches without the fault. We have not isolated which part of the newer model matters.

Every lost instance, and the long runs without the fault, are in [`results/instances.md`](results/instances.md).

## Expected

A training program should not be able to take the instance down. If a DMA transfer stalls, the runtime should return an error to the process, and the device should recover or be reported as unhealthy while the instance stays reachable.

## Run

⚠️ **The instance is lost when the fault occurs.** Keep nothing on it that you need.

One trn2.48xlarge with Docker and the Neuron driver. No dataset and no weights are needed.

```bash
sudo ./run.sh                    # 64 ranks, asynchronous launches
grep 'rank 0' repro.log | tail   # one line every 5 steps

sudo NEURON_ENV="-e NEURON_LAUNCH_BLOCKING=1" ./run.sh    # control: 107 minutes without the fault
sudo IMG=public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.1-ubuntu26.04 ./run.sh    # the container of run F
```

Loading takes about 2 minutes and the first compile about 25 minutes. The compiled graphs are kept in `neff_cache/`, so a second start reaches the first step in about 10 minutes. Read the kernel lines from outside the instance:

```bash
aws ec2 get-console-output --latest --instance-id <INSTANCE_ID> --query Output --output text | grep -E 'FWIO|DMA completion|fw layout'
```

Files: `run.sh` (the container command), `repro.yaml` (run settings), `model_config.json` (model sizes: 48 blocks, video width 4,096, audio width 2,048), `ltx_duplex/` (model, parallel layout and trainer; entry point `ltx_duplex/duplex/train.py`).

## Environment

- trn2.48xlarge, us-east-2b, Capacity Block, December 25 to 28, 2026
- AMI `ami-0b114be441c84875d` (Deep Learning AMI Neuron, Ubuntu 24.04, SDK 2.34.0, 20261203), Neuron driver as in the table
- Container `public.ecr.aws/neuron/torch-neuronx:2.14.0-neuronx-py314-sdk2.33.1-ubuntu26.04`; run F with `2.14.3.1-neuronx-py314-sdk2.34.1-ubuntu26.04`
- 64 ranks = 4 tensor-parallel x 16 data-parallel, `torch.compile(backend="neuron")` per block, `all_gather` / `reduce_scatter` across devices in every block
