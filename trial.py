"""Nine lives. Each is a three-second branch from the same moving state."""

import argparse
import csv
from pathlib import Path
import numpy as np
from catbot import FAULTS, NOMINAL, damaged, launch, metrics, robot, gait, HZ
from search import candidates, choose, load_model

FIELDS = [
    "seed",
    "fault",
    "method",
    "life",
    "candidate",
    "score",
    "meters",
    "drift",
    "fall",
    "yaw",
    "delivered",
]


def evaluate(m, state, gait, fault, suspect):
    trace = damaged(m, state, gait, fault, suspect=suspect)
    return assess(trace[0])


def assess(trace):
    score, dx, dy, fall, yaw = metrics(trace[None])[0]
    delivered = int(dx >= 0.75 and dy <= 0.25 and not fall)
    return [score, dx, dy, int(fall), yaw, delivered]


def scenario(seed, fault, adaptive):
    if not adaptive:
        return fault
    rng = np.random.default_rng(seed + 10000)
    return [(i, target + rng.uniform(-0.08, 0.08)) for i, target in fault]


def diagnose(error, adaptive):
    if adaptive:
        return np.flatnonzero(abs(error.mean(0)) > 0.12)
    return int(np.argmax(np.mean(error**2, axis=0)))


def experiment(seeds, out, adaptive=False):
    out.mkdir(exist_ok=True, parents=True)
    model = load_model()
    m = robot()
    check = robot(0.75)
    start, heavy = launch(m)[-1], launch(check)[-1]
    with (out / "trials.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for seed in seeds:
            pool = candidates(seed, adaptive)
            for name, base in FAULTS.items():
                fault = scenario(seed, base, adaptive)
                probe = damaged(m, start, NOMINAL, fault)[0]
                error = probe[:, 8:16] - gait(NOMINAL, 3 * HZ)[0]
                suspect = diagnose(error, adaptive)
                cache = {}
                for method in ("unchanged", "grid", "random", "gp", "tabpfn"):
                    used, scores = [], []
                    for life in range(1, 2 if method == "unchanged" else 10):
                        index = choose(method, pool, used, scores, model)
                        if index not in cache:
                            cache[index] = evaluate(
                                m, start, pool[index], fault, suspect
                            )
                        values = cache[index]
                        used.append(index)
                        scores.append(values[0] + values[-1])
                        writer.writerow([seed, name, method, life, index, *values])
                    best = used[np.argmax(scores)]
                    writer.writerow(
                        [
                            seed,
                            name,
                            method,
                            "extra100g",
                            best,
                            *evaluate(check, heavy, pool[best], fault, suspect),
                        ]
                    )
                stream.flush()
                print(seed, name, used, best, round(max(scores), 2), flush=True)
    summary(out)


def summary(out):
    import pandas as pd

    df = pd.read_csv(out / "trials.csv")
    practice = df[df.life != "extra100g"].copy()
    practice["objective"] = practice.score + practice.delivered
    chosen = practice.loc[
        practice.groupby(["seed", "fault", "method"]).objective.idxmax()
    ]
    for group in (chosen, df[df.life == "extra100g"]):
        print(
            group.groupby("method").agg(
                {
                    "meters": "mean",
                    "drift": "mean",
                    "fall": "sum",
                    "delivered": ["sum", "size"],
                    "score": "mean",
                }
            )
        )
        print(
            group.pivot_table(
                index="fault", columns="method", values="delivered", aggfunc="sum"
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 41, 93, 123, 2026])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    experiment(args.seeds, args.out, args.adaptive)
