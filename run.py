"""Reproduce the experiments in Section 5 from the supplied demand profiles."""

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import shutil

from src import experiments as ex
from src.voyages import verify
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch


def run_stage(label, worker, jobs, workers):
    jobs = list(jobs)
    if not jobs:
        return
    print(f"{label}: {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, job in enumerate(pool.map(worker, jobs), 1):
            print(f"{label} {i}/{len(jobs)}: {job}", flush=True)


def fit(job):
    root, p, seed, quick = job
    ex.e.FORECAST_SEED = seed
    d = root if seed == ex.FSEEDS[0] else root / "repeats" / str(seed)
    ex.prepare((d, p, quick))
    return p, seed


def policy(job):
    root, p, m, a, s, v, quick = job
    dest = ex.directory(root, p, m, a, s, v)
    if not (dest / "replay.pkl").exists():
        if a != "fixed":
            ex.train(job)
        ex.evaluate(job)
    if not quick and a != "fixed":
        log = pd.read_csv(dest / "training.csv")
        counts = log.train_voyage.dropna().value_counts()
        assert set(counts.index) == {f"V{k:03}" for k in range(1, 541)} and counts.eq(2).all()
        assert log.episode[log.validation_cost.notna()].tolist() == [0, 3] + list(
            range(60, 1081, 60)
        )
    scores = pd.read_pickle(dest / "replay.pkl")[0]
    test = scores[scores.scenario == "base"]
    assert len(test) == 180 and set(test.voyage_id) == {f"V{k:03}" for k in range(721, 901)}
    return p, m, a, s, v


def check_run(root, quick):
    """Prevent silent reuse of stale forecasts and policies between configurations."""
    root.mkdir(exist_ok=True, parents=True)
    versions = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        highs=ex.e.highspy.Highs().version(),
    )
    sources = [
        ex.DATA,
        ex.ROOT / "run.py",
        *(ex.ROOT / "src" / k for k in ("experiments.py", "engine.py", "timeout_retry.py")),
    ]
    meta = dict(versions=versions, smoke=quick, inputs={p.name: ex.sha(p) for p in sources})
    file = root / "configuration.json"
    if file.exists():
        if json.loads(file.read_text(encoding="utf8")) != meta:
            raise RuntimeError("Input, code or environment changed. Use a fresh --output folder.")
    elif any(root.iterdir()):
        raise RuntimeError("Use a new output folder or a previous run with configuration.json.")
    else:
        ex.e.dump_json(file, meta)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        help="Experiment stage (default: all). Select smoke for a short test.",
        choices=["smoke", "forecast", "main", "ablation", "sweep", "timing", "summarize", "all"],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ex.ROOT / "outputs",
        help="Parent of separate paper and smoke workspaces",
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="Concurrent CPU processes (default 2)"
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Use at least one worker.")
    return args


def main():
    args = parse_args()
    stage = args.stage
    quick = stage == "smoke"
    if quick:
        print("Smoke test: 10 training episodes per agent. Use 'all' for the full study.", flush=True)
    root = args.output.resolve() / ("smoke" if quick else "paper")
    verify()
    print(f"Working directory: {root}", flush=True)
    check_run(root, quick)
    if stage == "summarize":
        from src.analysis import summarize

        summarize(root)
        return
    predictors = ex.PRED
    methods = ex.METHODS
    seeds = ex.SEEDS
    if quick:
        predictors = ("persistence",)
        methods = ("beta_global",)
        seeds = (42,)
    elif stage in ("ablation", "sweep", "timing"):
        predictors = ("qr",)
        if stage == "ablation":
            methods = ("beta_global", "beta_phase")
        if stage == "timing":
            methods = ("beta_global",)
    run_stage("Forecasts", fit, [(root, p, ex.FSEEDS[0], quick) for p in predictors], args.workers)
    if stage in ("forecast", "all"):
        run_stage(
            "Repeated forecasts",
            fit,
            [(root, p, s, False) for s in ex.FSEEDS[1:] for p in predictors if p != "persistence"],
            args.workers,
        )
        if stage == "forecast":
            return
    for p in predictors:
        folder = root / p / "base"
        folder.mkdir(exist_ok=True)
        shutil.copyfile(root / p / "prepared.pkl", folder / "prepared.pkl")
    pairs = list(product(predictors, methods))
    run_stage(
        "Fixed policies and guidance",
        ex.train,
        [(root, p, m, "setup", 0, "base", quick) for p, m in pairs],
        args.workers,
    )
    jobs = [(root, p, m, "fixed", 0, "base", quick) for p, m in pairs]
    if stage in ("smoke", "main", "ablation", "all"):
        jobs.extend(
            (root, p, m, a, s, "base", quick) for s, (p, m), a in product(seeds, pairs, ex.ALGS)
        )
    run_stage("Dispatch", policy, jobs, args.workers)
    if stage in ("ablation", "all"):
        run_stage(
            "Ablations",
            policy,
            [
                (root, "qr", m, a, s, v, False)
                for m, v, s, a in product(
                    ("beta_global", "beta_phase"), list(ex.MASKS)[1:], seeds, ex.ALGS
                )
            ],
            args.workers,
        )
    if stage in ("sweep", "all"):
        run_stage(
            "Quantile sweep", ex.sweep, [(root, "qr", m, False) for m in methods], args.workers
        )
    if stage in ("timing", "all"):
        from src.benchmark import benchmark

        benchmark(root)
    if stage == "all":
        from src.analysis import summarize

        summarize(root)
    print(f"Completed {stage}.", flush=True)


if __name__ == "__main__":
    main()
