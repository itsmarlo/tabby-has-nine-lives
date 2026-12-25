"""A single continuous mission per controller. Only the digital twin rewinds."""

import csv
import time
from pathlib import Path
import numpy as np
from catbot import FAULTS, HZ, NOMINAL, damaged, launch, robot
from search import candidates, choose, load_model
from trial import scenario, FIELDS, assess


def observe(probe):
    # Ignore the first 100 ms while joints settle. Look for unusually still joints.
    angles = probe[HZ // 10 :, 8:16]
    return [
        (int(i), float(angles[:, i].mean()))
        for i in np.flatnonzero(angles.std(0) < 0.075)
    ]


def finish(m, probe, params, fault, suspects):
    rest = damaged(m, probe[-1], params, fault, 3 * HZ - len(probe), suspects)[0]
    return np.vstack((probe, rest))


def run():
    model = load_model()
    m = robot()
    start = launch(m)[-1]
    path = Path("dreams")
    path.mkdir(exist_ok=True)
    with (path / "trials.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS + ["planning_s", "observed"])
        for seed in range(201, 206):
            pool = candidates(seed, True)
            for name, base in FAULTS.items():
                actual = scenario(seed, base, True)
                probe = damaged(m, start, NOMINAL, actual, HZ // 2)[0]
                estimate = observe(probe)
                suspects = [i for i, _ in estimate]
                for method, budget in [
                    ("unchanged", 0),
                    ("grid", 9),
                    ("probes", 4),
                    ("random", 9),
                    ("gp", 9),
                    ("tabpfn", 9),
                ]:
                    used, scores = [], []
                    begin = time.perf_counter()
                    for life in range(1, budget + 1):
                        index = choose(method, pool, used, scores, model)
                        trace = finish(m, probe, pool[index], estimate, suspects)
                        values = assess(trace)
                        used.append(index)
                        scores.append(values[0] + values[-1])
                        writer.writerow(
                            [seed, name, method, life, index, *values, "", estimate]
                        )
                    best = used[np.argmax(scores)] if used else 0
                    elapsed = time.perf_counter() - begin
                    # Actual hidden targets enter only the environment, never the planner.
                    live = finish(m, probe, pool[best], actual, suspects)
                    writer.writerow(
                        [
                            seed,
                            name,
                            method,
                            "live",
                            best,
                            *assess(live),
                            elapsed,
                            estimate,
                        ]
                    )
                stream.flush()
                print(seed, name, flush=True)
    import pandas as pd

    df = pd.read_csv(path / "trials.csv")
    live = df[df.life == "live"]
    print(
        live.groupby("method").agg(
            {
                "meters": "mean",
                "fall": "sum",
                "delivered": "sum",
                "planning_s": "median",
            }
        )
    )
    print(
        live.pivot_table(
            index="fault", columns="method", values="delivered", aggfunc="sum"
        )
    )


if __name__ == "__main__":
    run()
