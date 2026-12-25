# Tabby Has Nine Lives

A front knee and the opposite rear hip jam mid-trot. Tabby has a parcel on its back and three seconds to cross the finish line. In MuJoCo, a simulated copy of the robot cat tries nine ways to get there. TabPFN chooses the last five gaits to test. Tabby gets one shot at the delivery.

**TabPFN-4 delivered 18 of 27 parcels with zero falls.** On the same missions, 3.5 Fast delivered 15 and fell once. One of the three extra deliveries came with a jammed front knee *and* a jammed rear hip. All three gains came from one of the three test seeds.

[**Explore the TabPFN-4 comparison**](comparison/README.md) · [Watch the 33-second side-by-side replay](nine-lives.mp4) · [Run it yourself](#run-locally) · [Door 17](https://platform.priorlabs.ai/advent/day/17)

[![TabPFN 3.5 Fast finishes 0.3 cm from the start. TabPFN-4 carries the parcel 76.2 cm with the same two jammed legs.](poster.png)](nine-lives.mp4)

## Two jammed legs, 1.2 cm to spare

In the [film](nine-lives.mp4), the front-left knee and rear-right hip jam at the same instant. Watch the red joints. Neither motor gets a new working command, even when Tabby starts moving forward again.

| Time | What to watch |
|---|---|
| 0–8 s | Both cats trot into the same fault. The controller gets half a second of joint readings to identify the jam. |
| 8–13.5 s | The clock pauses. The bars show scores measured in each digital twin. The first four trials match. Then the models choose different gaits to test. |
| 13.5–28 s | The cats resume in slow motion. 3.5 Fast picks trial 8 and ends almost back at the start. TabPFN-4 picks trial 5 and clears the 75 cm target by 1.2 cm. |
| 28–33 s | The final scorecard covers all 27 paired missions, including the nine that both models missed. |

Both cats stay upright. The difference is **net forward progress**. Tabby has three simulated seconds to travel at least 75 cm and must stay within 25 cm of the lane center. With 3.5 Fast, Tabby finishes 0.3 cm ahead of the start with 19.5 cm of maximum sideways drift. With v4, Tabby advances 76.2 cm with 20.3 cm of drift.

We selected this mission because the outcome changed. [The renderer](film.py) recreates the MuJoCo poses using the recorded choices for seed 201 and the `diagonal` fault. It checks each trial and both final runs against the [3.5 Fast](comparison/v35.csv) and [v4](comparison/v4.csv) logs. The replay synchronizes simulation time, so the pause on screen does not represent actual planning latency.

## What if Tabby only gets one chance?

In [the continuous experiment](dreams.py), **only a simulated copy of Tabby gets to rewind**. This copy, called a digital twin, tries nine ways to finish the delivery. The original cat gets to use one of them.

1. **Spot the jam.** For half a second after the fault, Tabby keeps trotting. The controller looks for joints that barely move and estimates where they got stuck. It knows when the fault began, but has to work out which motor failed.
2. **Try four gaits in the twin.** Start with the original trot. Then try three adjustments to the other joint on the affected leg. Each attempt adds a row to a table with stride length, steering, joint adjustment and the score MuJoCo measured.
3. **Let TabPFN choose the next five.** TabPFN reads the table and predicts how each untried gait will score. The twin tests the top prediction, adds the result and asks again. The table grows after each attempt. The model weights stay fixed.
4. **Commit to one gait.** Tabby uses the gait with the highest measured score in the twin for the remaining 2.5 seconds. If the twin guessed the fault wrong, Tabby has to live with that choice.

## Would TabPFN-4 save more parcels?

**Yes, in this test.** On 27 paired missions, TabPFN-4 completed all 15 deliveries that 3.5 Fast managed, plus three more. One of those rescues came with two jammed legs. Both versions missed the same nine deliveries.

| Planner | Seed 201 | Seed 202 | Seed 203 | Total | Falls | Median planning time |
|---|---:|---:|---:|---:|---:|---:|
| 3.5 Fast on a local CPU | 3/9 | 6/9 | 6/9 | 15/27 | 1 | 0.40 s |
| TabPFN-4 via API | 6/9 | 6/9 | 6/9 | **18/27** | 0 | 8.08 s |

All three extra deliveries came from one seed. That makes v4 promising, though the lead may change on new missions. The clock pauses during planning. The API time includes network and service delays, so this comparison measures the wait for each setup. The larger experiments below use 3.5 Fast.

[See which faults changed the outcome and replay all 27 pairs](comparison/README.md)

## How did 3.5 Fast compare with simpler controllers?

**Tabby completed 22 of 45 missions, up from 13 with the original trot.** On the same 45 missions, the TabPFN controller rescued ten failed deliveries and lost one that the original trot had completed.

The first four attempts already got Tabby to 21 deliveries. TabPFN’s five suggestions rescued two more and lost one. A model suggestion became the final gait in 31 missions. The Gaussian process finished the most deliveries overall.

| Controller | Deliveries / 45 | Falls | Mean progress |
|---|---:|---:|---:|
| Unchanged gait | 13 | 3 | 0.58 m |
| First four probes only | 21 | 2 | 0.74 m |
| Joint offset grid | 21 | 1 | 0.75 m |
| Random search | 23 | 0 | 0.75 m |
| Gaussian process | 24 | 1 | 0.79 m |
| TabPFN | 22 | 2 | 0.77 m |

The toughest surprise was a double jam. With the front-left knee and hind-right hip both stuck, Tabby still delivered twice in five attempts. A single stuck front-left knee defeated it all five times. [See the paired mission logs](dreams/trials.csv).

**Simulation limits.** The clock pauses while the twin plans, a median of 346 ms for TabPFN on the test CPU. The twin shares the simulator’s physics and gets exact pose and velocity measurements. We haven’t tested real-time control on hardware.

## How much does practice change the result?

In the replay experiments, Tabby can practice with the actual fault. Each attempt starts at the instant of the jam. We then put the chosen gait through a fresh approach with a heavier parcel, without giving the planner any new practice.

Each cell counts deliveries out of **45 fixed-fault runs** or **90 varied-fault runs**.

| Controller | [Fixed](results/trials.csv) · 650 g | Fixed · 750 g | [Varied](transfer/trials.csv) · 650 g | Varied · 750 g |
|---|---:|---:|---:|---:|
| Unchanged | 20 | 20 | 36 | 32 |
| Joint offset grid | 35 | 35 | 69 | 63 |
| Random | 31 | 33 | 70 | 64 |
| Gaussian process | 34 | 34 | 71 | 68 |
| TabPFN | 32 | 32 | 74 | 66 |

TabPFN led with the 650 g parcel in the varied test. The Gaussian process led with the heavier parcel, and a simple sweep of joint angles won both fixed tests. The results support trying alternative gaits after a fault. They don’t establish a consistent winner across search methods.

<details>
<summary><strong>Inside the robot, scoring rules and experiment settings</strong></summary>

### Robot and score

[Tabby’s MuJoCo model](catbot.py) has four legs, each with a hip and knee motor. A hand-designed trot moves diagonal legs together. A jam freezes the motor’s target angle, so the joint can still flex under load. The parcel is a rigid mass attached to the torso. The film draws the robot from simulated poses and adds decorative ears, tail and ribbon.

A delivery requires at least 0.75 m of forward displacement at the end, no more than 0.25 m of lateral displacement from the starting line of travel at any point, and no fall. A fall means torso height below 0.16 m or tilt exceeding about 63°. The logged score subtracts these penalties from forward displacement in meters.

- 1.5 times maximum sideways drift in meters
- 0.25 times absolute final heading in radians
- Twice the mean of (1 − cosine of tilt)
- Two points for a fall

The planner adds one point for a delivery to the logged score when ranking gaits.

### Search and faults

[The search code](search.py) starts with the original gait and 128 alternatives. Random search takes the next sample. The Gaussian process uses a Matérn kernel and ranks by predicted mean plus half a standard deviation. The grid tries the original gait and eight offsets from −0.60 to +0.60 radians in 0.15 steps, excluding zero.

Every benchmark includes each of the eight individual motor faults and one diagonal double fault. Each seed shares a candidate pool across cases, so the counts include correlated runs.

- **Continuous missions** use seeds 201–205 and vary stuck targets by up to 0.08 radians. The controller flags joints with angular standard deviation below 0.075 radians in the last 400 ms and uses their mean angles as estimated targets.
- **Fixed replays** use five search seeds with identical physical cases. The controller flags the joint with the largest root mean square tracking error. Random search, the Gaussian process and TabPFN share the same three random attempts after the original gait.
- **Varied replays** use seeds 101–110 and vary targets by up to 0.08 radians. The controller flags every joint whose absolute mean tracking error exceeds 0.12 radians. The three starting offsets are −0.15, −0.30 and −0.45 radians, also used in continuous missions. We changed the diagnostic and starting offsets together after the fixed test. The first four attempts alone delivered 68 of 90 parcels.

</details>

## Run locally

Tested with Python 3.12 on Apple silicon. The [official TabPFN 3.5 checkpoint](https://huggingface.co/Prior-Labs/tabpfn_3_5) is downloaded on first inference if available to your Hugging Face account. For an existing checkpoint, set TABPFN_MODEL to the absolute path of tabpfn-v3.5-fast-20260909.safetensors. Weights are excluded from this project.

To replay the film and run the tests, use the included logs. No checkpoint or API key is needed.

```sh
git clone https://github.com/itsmarlo/tabby-has-nine-lives.git
cd tabby-has-nine-lives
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
```

The tests check the healthy trot, original fall, continuity at the planning boundary, selection and delivery criteria, and replay every continuous outcome from its logged candidate. Small numerical differences in contact physics or model predictions can change trajectories on other platforms.
