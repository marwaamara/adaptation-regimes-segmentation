"""
Deep pipeline on a sound first stage.

The original pipeline builds its convolutional encoder, LSTM forecaster and
Ward clustering on top of library mini-batch k-means with default settings,
which the main experiments show to be a weak first stage. Here the same deep
stages are run on top of the full-update tracker (lambda = 1), so that their
contribution can be judged without that confound.

Usage (from sepa/):  python evaluation/deep_sound_stage.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import K_VALUES
from pipeline.trackers import CentroidTracker
from evaluation.temporal_simulator import TemporalSimulator
from evaluation.repaired_runner import REPAIRED_DIR, set_seed, run_sepa, summarise
from evaluation.computing_runner import load_dataset

SEEDS = 10


class TrackerStage:
    """Adapter giving a CentroidTracker the interface of the incremental stage."""

    def __init__(self, k: int, seed: int):
        self.tracker = CentroidTracker(k, "forgetting", lam=1.0, random_state=seed)

    def partial_fit(self, X):
        return self.tracker.update(X)

    @property
    def centroids(self):
        return self.tracker.centroids.copy()


def main():
    out = {"seeds": SEEDS, "datasets": {}}
    for name in ("or_a", "or_b"):
        tx = load_dataset(name)
        sim = TemporalSimulator(tx, tx["YearMonth"].nunique())
        out["datasets"][name] = {}
        for k in K_VALUES:
            runs = []
            for seed in range(SEEDS):
                set_seed(seed)
                rows, _ = run_sepa(sim, k, seed, first_stage=TrackerStage(k, seed))
                runs.append(rows)
            s = summarise(runs)
            out["datasets"][name][str(k)] = s
            print(name, "k", k, {a: round(b["mean"], 3) for a, b in s.items() if "silhouette" in a}, flush=True)
    with open(os.path.join(REPAIRED_DIR, "deep_sound_stage.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
