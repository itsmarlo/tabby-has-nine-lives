"""Physics and log checks. No checkpoint or network needed."""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from catbot import FAULTS, HZ, NOMINAL, damaged, launch, robot
from search import candidates
from dreams import observe, finish
from trial import assess, scenario


class Tests(unittest.TestCase):
    def test_walk_and_fault(self):
        m = robot()
        state = launch(m)[-1]
        clean = damaged(m, state, NOMINAL, [])[0]
        self.assertEqual(assess(clean)[-1], 1)
        fault = FAULTS["FR knee"]
        failed = damaged(m, state, NOMINAL, fault)[0]
        self.assertEqual(assess(failed)[3], 1)
        probe = failed[: HZ // 2]
        self.assertEqual([j for j, _ in observe(probe)], [3])
        continued = finish(m, probe, NOMINAL, fault, [3])
        np.testing.assert_allclose(continued, failed, atol=1e-6)

    def test_logs(self):
        for folder, n in [("results", 45), ("transfer", 90), ("dreams", 45)]:
            df = pd.read_csv(Path(folder) / "trials.csv")
            self.assertEqual(df[["seed", "fault"]].drop_duplicates().shape[0], n)
            for _, g in df.groupby(["seed", "fault", "method"]):
                trials = g.iloc[:-1]
                self.assertEqual(len(trials.candidate.unique()), len(trials))
                if len(trials):
                    best = (trials.score + trials.delivered).idxmax()
                    self.assertEqual(g.iloc[-1].candidate, trials.loc[best].candidate)
            self.assertTrue(
                ((df.meters >= 0.75) & (df.drift <= 0.25) & (df.fall == 0))
                .eq(df.delivered)
                .all()
            )

    def test_all_live_replays(self):
        m = robot()
        start = launch(m)[-1]
        df = pd.read_csv("dreams/trials.csv")
        for r in df[df.life == "live"].itertuples():
            pool = candidates(r.seed, True)
            fault = scenario(r.seed, FAULTS[r.fault], True)
            probe = damaged(m, start, NOMINAL, fault, HZ // 2)[0]
            suspects = [i for i, _ in observe(probe)]
            actual = finish(m, probe, pool[r.candidate], fault, suspects)
            np.testing.assert_allclose(
                assess(actual),
                [r.score, r.meters, r.drift, r.fall, r.yaw, r.delivered],
                atol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
