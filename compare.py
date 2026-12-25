"""Paired continuous missions. Run each backend separately, then summarize."""

import argparse
import csv
import time
from pathlib import Path
import numpy as np
from catbot import FAULTS, HZ, NOMINAL, damaged, launch, robot
from dreams import observe, finish
from search import candidates, choose, load_model
from trial import scenario, assess, FIELDS

PAIRS = 27
CASES = [(s, f) for s in range(201, 206) for f in FAULTS]
COLUMNS = FIELDS + ["elapsed_s"]


def run(version, limit, root):
    root.mkdir(exist_ok=True)
    file = root / f"{version}.csv"
    saved = []
    if file.exists():
        with file.open() as stream:
            saved = list(csv.DictReader(stream))
    # A prior run can contain more seeds than the requested paired subset.
    for i, row in enumerate(saved):
        seed, name = CASES[i // 10]
        life = str(i % 10 + 1) if i % 10 < 9 else "live"
        if (row["seed"], row["fault"], row["method"], row["life"]) != (
            str(seed),
            name,
            version,
            life,
        ):
            raise ValueError(f"Unexpected checkpoint row {i + 2} in {file}")
    if len(saved) >= limit * 10:
        return
    if version == "v4":
        from tabpfn_client import TabPFNRegressor

        model = TabPFNRegressor.create_default_for_version(
            "v4", n_estimators=1, random_state=0
        )
        assert model.model_path == "v4_default"
    else:
        model = load_model()
    m = robot()
    start = launch(m)[-1]
    with file.open("a", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if not file.stat().st_size:
            writer.writerow(COLUMNS)
        for case, (seed, name) in enumerate(CASES[:limit]):
            prior = saved[case * 10 : case * 10 + 10]
            if len(prior) == 10:
                continue
            pool = candidates(seed, True)
            actual = scenario(seed, FAULTS[name], True)
            probe = damaged(m, start, NOMINAL, actual, HZ // 2)[0]
            estimate = observe(probe)
            suspects = [i for i, _ in estimate]
            used, scores = [], []
            elapsed = 0.0
            for i in range(9):
                if i < len(prior):
                    r = prior[i]
                    assert (
                        int(r["seed"]),
                        r["fault"],
                        r["method"],
                        int(r["life"]),
                    ) == (seed, name, version, i + 1)
                    index = int(r["candidate"])
                    dt = float(r["elapsed_s"])
                    score = float(r["score"]) + int(r["delivered"])
                else:
                    t = time.perf_counter()
                    index = choose("tabpfn", pool, used, scores, model)
                    values = assess(finish(m, probe, pool[index], estimate, suspects))
                    dt = time.perf_counter() - t
                    score = values[0] + values[-1]
                    writer.writerow([seed, name, version, i + 1, index, *values, dt])
                    stream.flush()
                elapsed += dt
                used.append(index)
                scores.append(score)
            best = used[np.argmax(scores)]
            live = assess(finish(m, probe, pool[best], actual, suspects))
            writer.writerow([seed, name, version, "live", best, *live, elapsed])
            stream.flush()
            print(case + 1, seed, name, best, live[-1], round(elapsed, 3), flush=True)


def verify(df):
    m = robot()
    start = launch(m)[-1]
    for (seed, name), mission in df.groupby(level=["seed", "fault"]):
        pool = candidates(seed, True)
        actual = scenario(seed, FAULTS[name], True)
        probe = damaged(m, start, NOMINAL, actual, HZ // 2)[0]
        estimate = observe(probe)
        suspects = [i for i, _ in estimate]
        tried = mission.iloc[:9]
        assert tried.candidate.nunique() == 9
        assert tried.candidate.iloc[:4].tolist() == [0, 1, 2, 3]
        assert tried.candidate.between(0, 128).all()
        np.testing.assert_allclose(tried.elapsed_s.sum(), mission.iloc[-1].elapsed_s)
        assert (
            mission.iloc[-1].candidate
            == tried.iloc[np.argmax((tried.score + tried.delivered).values)].candidate
        )
        for (_, _, life), row in mission.iterrows():
            fault = actual if life == "live" else estimate
            result = assess(finish(m, probe, pool[int(row.candidate)], fault, suspects))
            np.testing.assert_allclose(
                result, row[FIELDS[5:]].to_numpy(dtype=float), atol=1e-7
            )


def summary(limit, root):
    import pandas as pd

    keys = ["seed", "fault", "life"]
    data = []
    for version in ("v35", "v4"):
        a = pd.read_csv(root / f"{version}.csv").set_index(keys)
        a = a.iloc[: limit * 10]
        if len(a) < limit * 10:
            raise ValueError(
                f"{version} has {len(a) // 10} complete missions, expected {limit}"
            )
        assert (a.method == version).all()
        assert list(a.index) == [
            (s, f, str(i)) for s, f in CASES[:limit] for i in [*range(1, 10), "live"]
        ]
        data.append(a)
    for i in range(1, 5):
        cols = ["candidate", "score", "delivered"]
        pd.testing.assert_frame_equal(
            data[0].xs(str(i), level="life")[cols],
            data[1].xs(str(i), level="life")[cols],
        )
    old = pd.read_csv("dreams/trials.csv").query("method=='tabpfn'").set_index(keys)
    old = old.loc[data[0].index]
    print(
        "3.5 choices reproduced:",
        (old.candidate == data[0].candidate).sum(),
        "/",
        len(old),
    )
    x, y = [d.xs("live", level="life") for d in data]
    print(
        pd.concat([x, y])
        .groupby("method")
        .agg(
            {
                "delivered": "sum",
                "fall": "sum",
                "meters": "mean",
                "drift": "mean",
                "elapsed_s": "median",
            }
        )
    )
    print(pd.crosstab(x.delivered.rename("v35"), y.delivered.rename("v4")))
    print("Same final gait:", (x.candidate == y.candidate).sum())
    print("Different outcomes:")
    print(
        pd.concat([x.delivered.rename("v35"), y.delivered.rename("v4")], axis=1)[
            x.delivered != y.delivered
        ]
    )
    for version, df in zip(("v35", "v4"), data):
        verify(df)
        print(version, "verified all practice and mission outcomes")
    print(pd.DataFrame({"v35": x.delivered, "v4": y.delivered}).groupby("fault").sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=["v35", "v4", "summary"])
    p.add_argument(
        "--limit",
        type=int,
        default=PAIRS,
        help="Number of missions per model (default 27)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("comparison"),
        help="Resume from or summarize this directory",
    )
    args = p.parse_args()
    if not 1 <= args.limit <= len(CASES):
        p.error(f"Choose between 1 and {len(CASES)} missions")
    if args.version == "summary":
        summary(args.limit, args.out)
    else:
        run(args.version, args.limit, args.out)
