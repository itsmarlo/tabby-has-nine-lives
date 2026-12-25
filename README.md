# Tabby Has Nine Lives

**A parcel cat tries nine futures before committing to one.** A leg servo jams in the middle of a trot. Can the cat use the other motor on that leg to keep the parcel moving?

[Watch the 33-second film](nine-lives.mp4) · [Door 17 · Give Tabby Limbs](https://platform.priorlabs.ai/advent/day/17) · [Continuous mission data](dreams/trials.csv)

![Tabby crossing the finish stripe in a simulated workshop](poster.png)

## What the camera shows

The film replays a successful example chosen from the first experiment, seed 17, front-right knee. With the original gait Tabby tips over. Three random probes miss the goal. The first suggestion from TabPFN travels 1.08 m and stays in the lane. The next one scores higher, going 1.16 m with 6.7 cm of drift. That gait also delivers a parcel 100 g heavier. The finish stripe marks 75 cm of progress. The clock slows down, rewinds and speeds up to show all nine attempts.

The movie uses MuJoCo body poses. The ears, tail, ribbon and display are decorative. The parcel is a rigid mass fixed to the torso. A delivery means carrying the parcel across the line and staying upright within the lane through the end of the run. There is no gripper or unloading step.

## Can Tabby do it in one continuous run?

In [dreams.py](dreams.py) the original cat has one life. The other lives belong to a digital twin.

1. Walk for one second, then inject a stuck servo target. Let the cat continue for half a second. The fault onset is known. Its location and angle are hidden from the planner.
2. Flag joints whose measured angles barely move over the last 400 ms (standard deviation below 0.075 radians). Estimate their stuck targets from their mean angles. Save the current simulation state.
3. Branch nine possible futures in a copy of the physics model using **estimated** faults. Start with the original gait and three joint offsets. For each of the remaining five trials, TabPFN 3.5 Fast predicts the score of every remaining gait from the tried rows. Simulate the highest prediction and append the measured score to the table.
4. Commit the highest **measured** score in the twin to the original cat for 2.5 seconds. The true fault remains active. All controllers share the first half-second and are scored over the full three seconds.

The simulation clock pauses during planning. Median TabPFN planning time was 346 ms on this CPU. The model chooses gait parameters between rollouts. MuJoCo runs the position servos at 250 Hz. This experiment assumes exact pose and velocity measurements, the same physics in the twin, and a known fault time. Real-time physical control remains untested.

| Controller | Deliveries / 45 | Falls | Mean progress |
|---|---:|---:|---:|
| Unchanged gait | 13 | 3 | 0.58 m |
| First four probes only | 21 | 2 | 0.74 m |
| Joint offset grid | 21 | 1 | 0.75 m |
| Random search | 23 | 0 | 0.75 m |
| Gaussian process | 24 | 1 | 0.79 m |
| TabPFN | 22 | 2 | 0.77 m |

TabPFN rescued 10 of 32 failed missions and lost one of 13 previous successes. Compared with stopping after four probes, its five proposals gained two deliveries and lost one. In 31 of 45 missions the final gait came from a model proposal. Both front hip faults and the front-left knee were particularly hard, with zero deliveries for TabPFN. The diagonal double fault succeeded twice in five attempts.

**The recovery system works in some cases. These tests do not establish an advantage for TabPFN over other search methods.** The diagnostic and first three offsets account for most of the gains. The nine cases are four hip servos, four knee servos and a front-left knee plus hind-right hip. Seeds 201–205 each perturb the target angle by up to 0.08 radians and generate a candidate pool shared across cases. Counts are paired simulation outcomes, with correlated trials.

## Two experiments with resets

These tests use practice rollouts with the actual fault, starting from the same moving state at fault onset. They include a separate transfer run with the chosen gait and a 750 g parcel instead of 650 g. The heavier parcel has its own one-second approach. It supplies no scores to the search.

| Method | [Fixed faults](results/trials.csv) / 45 | +100 g | [Varied faults](transfer/trials.csv) / 90 | +100 g |
|---|---:|---:|---:|---:|
| Unchanged | 20 | 20 | 36 | 32 |
| Joint offset grid | 35 | 35 | 69 | 63 |
| Random | 31 | 33 | 70 | 64 |
| Gaussian process | 34 | 34 | 71 | 68 |
| TabPFN | 32 | 32 | 74 | 66 |

The fixed test uses five search seeds with identical physical cases. The diagnostic flags the joint with greatest RMS tracking error. Random, GP and TabPFN share three random probes following the original gait. The varied test uses ten new seeds with target jitter, flags every joint whose absolute mean tracking error exceeds 0.12 radians, and starts with offsets of −0.15, −0.30 and −0.45 radians. These changes were made together after reviewing the first experiment. The first four probes delivered 68/90 in the varied test. TabPFN found four diagonal recoveries in ten searches, one of which transferred to the heavier load.

## What the model learns

[catbot.py](catbot.py) defines the eight-servo quadruped and a hand-designed diagonal trot. A stuck position command still allows compliance under load. This is a simulated servo fault, not physical limb removal or standing back up after a fall.

[search.py](search.py) gives the regressor three inputs per row — stride amplitude, left/right steering bias and an angular offset applied to the other motor of each flagged leg. The search starts with the nominal gait and 128 alternatives. GP uses a Matérn kernel with mean plus half a standard deviation. Random takes the next sampled candidate. The grid tries eight offsets from −0.60 to +0.60 radians in 0.15 steps excluding zero, plus the original gait. No model weights are updated.

A delivery requires forward displacement ≥0.75 m, maximum absolute lateral displacement ≤0.25 m and no fall. A fall means torso height below 0.16 m or tilt exceeding about 63°. The logged score is forward displacement minus 1.5 times lateral drift, 0.25 times absolute final heading in radians, twice the mean of (1 − cosine of tilt), and 2 for a fall. The search adds a one-point delivery bonus. This lets a straighter gait beat a longer one.

## Run locally

Tested with Python 3.12 on Apple silicon. The [official TabPFN 3.5 checkpoint](https://huggingface.co/Prior-Labs/tabpfn_3_5) is downloaded on first inference if available to your Hugging Face account. For an existing checkpoint, set TABPFN_MODEL to the absolute path of tabpfn-v3.5-fast-20260909.safetensors. Weights are excluded from this project.

From this directory, the tests and movie can run using the included logs without model access.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python film.py
```

To repeat inference and replace all three logs, run the following in order. The film expects the original seed 17 in results/trials.csv. Use a different --out for an exploratory run of trial.py.

```sh
python trial.py
python trial.py --adaptive --seeds 101 102 103 104 105 106 107 108 109 110 --out transfer
python dreams.py
python -m unittest -v
python film.py
```

The tests check the healthy trot, original fall, continuity at the planning boundary, selection and delivery criteria, and replay every continuous outcome from its logged candidate. Small numerical differences in contact physics or model predictions can change trajectories on other platforms.
