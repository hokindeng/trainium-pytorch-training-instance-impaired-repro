# Lost instances

All are trn2.48xlarge in us-east-2b with AMI `ami-0b114be441c84875d` (Deep Learning AMI Neuron, Ubuntu 24.04, SDK 2.34.0, 20261203). Times are UTC, December 2026. Driver 2.32.6.0 except for instance 14 (2.32.27.0). The container is SDK 2.33.1 except for instance 4 (SDK 2.34.1).

"Training" is the original program with trained weights and real data, which we cannot share. "Reproducer" is the program in this repository. Time is the time spent in training steps, not the time since launch.

| # | Fault | Program | `NEURON_LAUNCH_BLOCKING=1` | `NEURON_RT_DBG_ZEROCOPY=0` | Steps before the fault | Time in steps | Devices named |
|---|---|---|---|---|---|---|---|
| 1 | Dec 25 19:38 | training | no | no | about 20 | minutes | nd02, nd01 |
| 2 | Dec 25 22:08 | training | no | no | about 145 | 25 min | nd00 |
| 3 | Dec 25 23:03 | training | no | no | about 40 | minutes | nd13, nd14 |
| 4 | Dec 26 00:52 | training | no | no | not recorded | about 6 min | nd02, nd01 |
| 5 | Dec 26 04:04 | training | no | no | not recorded | 2 h 15 min | nd00, nd03 |
| 6 | Dec 26 05:23 | training | no | no | not recorded | about 19 min | nd02, nd01 |
| 7 | Dec 26 14:33 | **reproducer**, run B | no | no | 180 | 21 min | nd01, nd02 |
| 8 | Dec 26 17:36 | **reproducer**, run D | no | no | 30 | about 4 min | nd00, nd03 |
| 9 | Dec 26 22:25 | training | no | no | 11 | about 2 min | nd12 |
| 10 | Dec 27 03:17 | training | no | yes | about 29 | about 4 min | nd12 |
| 11 | Dec 27 08:30 | training | no | yes | 194 | 28 min | nd02 |
| 12 | Dec 27 12:43 | training | **yes** | no | 924 | about 3 h | nd12 |
| 13 | Dec 27 15:20 | training | **yes** | yes | 440 | about 85 min | nd02, nd01 |
| 14 | Dec 28 08:33 | **reproducer**, run E, **driver 2.32.27.0** | no | no | 20 logged, about 28 | about 3 min | nd03, nd00 |

The switches of instances 1 to 6 are inferred from their step time, which is that of asynchronous launches, and from the launch command of that time. For the other instances they were recorded.

Instances 12 and 13 logged identical losses through step 431, the last step logged by both, and failed at different steps.

# Long runs without the fault

| Driver | Program | `NEURON_LAUNCH_BLOCKING=1` | Time in steps | End |
|---|---|---|---|---|
| 2.32.6.0 | training | yes | 3 h 30 min | finished |
| 2.32.6.0 | training | yes | 6 h 20 min | finished; the same instance is number 9 above, later, without the variable |
| 2.32.6.0 | reproducer, run C | yes | 1 h 47 min, 640 steps | stopped by us; number 8 above is the same instance and boot, right after |
| 2.32.6.0 | training | yes | 3 h 17 min, 1,000 steps | finished; number 11 above is the same instance and boot, right after |
| 2.32.27.0 | reproducer, run F, SDK 2.34.1 container | no | about 40 min, 320 steps | the Capacity Block ended |
| 2.32.27.0 | training, SDK 2.34.1 container | no | 22 min, 149 steps | stopped by us; same instance and boot as number 14 above |
| 2.32.27.0 | training, SDK 2.34.1 container, other frame size, last 4.6 h in bf16 | yes | about 12 h, 3,690 steps | an automatic operating system update stopped the container; number 14 above is the same instance and boot, about 2 h later |

An older model of the same code base ran more than 40 hours in December with asynchronous launches and without the fault.
