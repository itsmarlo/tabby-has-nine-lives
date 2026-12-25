# Does TabPFN-4 save more deliveries?

[Back to Tabby](../README.md) · [Benchmark code](../compare.py) · [3.5 Fast log](v35.csv) · [v4 log](v4.csv)

## Three deliveries made the difference

TabPFN-4 delivered **18 of 27** parcels (66.7%). TabPFN 3.5 Fast delivered **15 of 27** (55.6%). Both succeeded on 15 missions and both missed nine. These were the only cases where their outcomes differed.

| Seed | Stuck motor targets | 3.5 Fast | TabPFN-4 |
|---|---|---|---|
| 201 | Front-right knee | Miss | Delivered |
| 201 | Hind-right hip | Miss | Delivered |
| 201 | Front-left knee and hind-right hip | Miss | Delivered |

For example, the front-right knee jam left 3.5 Fast 14 cm short of the finish. TabPFN-4 carried the same parcel 1.16 m with 11 cm of sideways drift. On seeds 202 and 203 the two models delivered the same six parcels per seed. With only three seeds and all differences on one seed, the 11.1 percentage point gain is specific to this sample.

| Metric across the paired missions | 3.5 Fast on CPU | TabPFN-4 via API |
|---|---:|---:|
| Falls | 1 | 0 |
| Mean forward progress | 87.5 cm | 90.9 cm |
| Mean maximum sideways drift | 10.9 cm | 11.2 cm |
| Median planning time | 0.397 s | 8.082 s |
| Final gaits chosen from the five model proposals | 19/27 | 19/27 |

For context, the [original controllers](../dreams/trials.csv) on these same three seeds delivered 12 parcels with the unchanged gait, 15 with four probes alone, 16 with random search and 17 with the Gaussian process.

## How the pairing works

Each version faces all nine motor faults for seeds 201, 202 and 203. We used the first three complete seeds to fit the API budget. The local log also contains seeds 204 and 205 from a 45-mission reproduction run. Those extra missions are excluded from the comparison.

Every pair starts with the same half-second of sensor readings, estimated fault, candidate pool and four measured practice gaits. Each model gets five turns to choose the next gait. Both use a single estimator with random state 0. After the first choice, the two models can build different tables because they test their own proposals.

Only the final attempt on the original simulated cat counts as a delivery. The search cannot see the true stuck angle. A delivery requires at least 75 cm of forward progress, no more than 25 cm of sideways drift and no fall. The simulation pauses during planning, so a slow planner gets just as much simulated walking time as a fast one.

In each CSV, rows 1–9 record the twin’s attempts. The `live` row records the chosen gait on the original cat. Its `elapsed_s` is the sum of all nine planning steps, including the five model calls and simulation work. The v4 client waits for the network and remote service. These are end-to-end times on two different deployments. Neither the live rollout nor initial package imports are timed.

## Verify the published results offline

From the repository root, use the [main Python environment](../README.md#run-locally).

```sh
python compare.py summary
```

This checks the shared probes and replays all 540 rows in MuJoCo using the saved gait choices. It requires no API key or weights. It checks the simulated outcomes, without asking either model to predict again.

## Repeat inference

Run the 3.5 Fast command with the main environment and its local checkpoint. Install the v4 client in a separate Python 3.12 environment because it requires a different pandas version. Set `TABPFN_TOKEN` in your environment for [Prior Labs](https://platform.priorlabs.ai/account/api-keys). The v4 command sends synthetic gait data to the API and consumes credits for 135 prediction rounds.

```sh
python compare.py v35 --out rerun
python3.12 -m venv .venv-v4
.venv-v4/bin/python -m pip install -r requirements-v4.txt
.venv-v4/bin/python compare.py v4 --out rerun
python compare.py summary --out rerun
```

The runner resumes from completed rows. Pick an empty output directory for a fresh run. Use the same `--limit` on all three commands to check a smaller set, such as `--limit 9` for one complete seed. The hosted model alias is `v4_default`. Service updates and network conditions can affect reruns.
