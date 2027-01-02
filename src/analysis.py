"""Compute the numerical data behind Tables 4-8 and Figures 4-10 after training."""

from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import beta, t
from . import experiments as ex

KEY = ["predictor", "method", "algorithm"]
POLICIES = ("fixed", *ex.ALGS)


def forecasts(root, out):
    quality = []
    parameters = []
    fits = []
    examples = []
    for p in ex.PRED:
        for s in ex.FSEEDS if p != "persistence" else ex.FSEEDS[:1]:
            folder = (root if s == ex.FSEEDS[0] else root / "repeats" / str(s)) / p
            metrics = pd.read_csv(folder / "forecast_metrics.csv").query(
                "phase=='all' and split=='test'"
            )
            assert sorted(metrics.n_rows) == [5040, 73080]
            quality.append(metrics.assign(seed=s, coverage_pct=100 * metrics.picp))
        pred = pd.read_csv(root / p / "forecasts.csv").query("split=='test'")
        if p != "persistence":
            examples.append(
                pred.query("horizon==1 and voyage_id=='V723'").assign(
                    period=lambda x: x.target_block + 1
                )
            )
        pars = pd.read_csv(root / p / "beta_parameters.csv")
        parameters.append(pars)
        pars = pars.set_index("group")
        # The fitted distribution is conditional on the load being strictly inside.
        sub = pred[pred.z.between(0, 1, inclusive="neither")]
        z = sub.z.to_numpy()
        w = 1 / (1 + sub.target_block.to_numpy())
        w = w / w.sum()
        for m in ex.METHODS:
            if m == "uniform":
                a, b = 1.0, 1.0
            else:
                v = pars.loc[["global"] * len(z) if m == "beta_global" else sub.phase.tolist()]
                a, b = v.alpha.to_numpy(), v.beta.to_numpy()
            u = beta.cdf(z, a, b)
            k = np.argsort(u)
            cdf = np.cumsum(w[k])
            ks = max(abs(cdf - u[k]).max(), abs(np.r_[0, cdf[:-1]] - u[k]).max())
            fits.append(
                dict(
                    predictor=p,
                    method=m,
                    n=len(z),
                    weighted_ks=ks,
                    conditional_nll=-w @ beta.logpdf(z, a, b),
                )
            )
    fields = ["mae_kw", "rmse_kw", "coverage_pct", "mean_width_kw", "interval_score"]
    table = (
        pd.concat(quality).groupby(["predictor", "range", "n_rows"])[fields].agg(["mean", "std"])
    )
    table.columns = ["_".join(c) for c in table.columns]
    ex.csv(table.reset_index(), out / "table_4.csv")
    ex.csv(pd.concat(parameters), out / "table_5.csv")
    ex.csv(pd.DataFrame(fits), out / "table_6.csv")
    ex.csv(pd.concat(examples), out / "figure_4.csv")


def sweep(root, out):
    rows = []
    for m in ex.METHODS:
        d = ex.directory(root, "qr", m, "fixed", 0, "base")
        states, voyages = pd.read_pickle(d / "sweep.pkl")
        assert len(states) == 16 * 5040 and len(voyages) == 16 * 180
        first = states.groupby("tau")[["ref_kw", "objective"]].mean()
        first["total_cost"] = voyages.groupby("tau").total_cost.sum()
        rows.append(first.reset_index().assign(method=m))
    ex.csv(pd.concat(rows), out / "figure_6.csv")


def paired_counts(base):
    # Average over seeds for the same voyage before comparing two policies.
    c = base.groupby(KEY + ["voyage_id"]).total_cost.mean().unstack("voyage_id")
    rows = []
    for p, m, a in product(ex.PRED, ex.METHODS, POLICIES):
        for panel, ref in [("a", (p, "uniform", a)), ("b", (p, m, "fixed"))]:
            if ref == (p, m, a):
                continue
            diff = c.loc[ref] - c.loc[(p, m, a)]
            rows.append(
                dict(
                    panel=panel,
                    predictor=p,
                    method=m,
                    algorithm=a,
                    cheaper_voyages=int((diff > 0.01).sum()),
                )
            )
    return pd.DataFrame(rows)


def ablations(root, base, out):
    rows = []
    for m, a in product(ex.METHODS[1:], ex.ALGS):
        baseline = (
            base.query("predictor=='qr' and method==@m and algorithm==@a")
            .groupby("seed")
            .total_cost.mean()
        )
        for v in list(ex.MASKS)[1:]:
            deltas = []
            for s in ex.SEEDS:
                d = ex.directory(root, "qr", m, a, s, v)
                scores = pd.read_pickle(d / "replay.pkl")[0].query("scenario=='base'")
                assert len(scores) == scores.voyage_id.nunique() == 180
                deltas.append(scores.total_cost.mean() - baseline.loc[s])
            mean = np.mean(deltas)
            radius = t.ppf(0.975, len(deltas) - 1) * np.std(deltas, ddof=1) / np.sqrt(len(deltas))
            rows.append(
                dict(
                    method=m,
                    algorithm=a,
                    variant=v,
                    delta_cny=mean,
                    lower95=mean - radius,
                    upper95=mean + radius,
                )
            )
    ex.csv(pd.DataFrame(rows), out / "figure_9.csv")


def dispatch(root, out):
    runs = []
    scans = []
    trajectories = []
    learning = []
    timing = []
    for p, m in product(ex.PRED, ex.METHODS):
        fixed = ex.directory(root, p, m, "fixed", 0, "base")
        scan = pd.read_csv(fixed / "fixed_scan.csv")
        best = scan.loc[scan.validation_cost.idxmin()]
        scans.append(dict(predictor=p, method=m, fixed_tau=best.tau))
        for a in POLICIES:
            for s in (0,) if a == "fixed" else ex.SEEDS:
                d = ex.directory(root, p, m, a, s, "base")
                scores, _, tr = pd.read_pickle(d / "replay.pkl")
                assert len(tr) == 5040
                runs.append(scores)
                timing.append(
                    dict(
                        predictor=p,
                        method=m,
                        algorithm=a,
                        seed=s,
                        periods=len(tr),
                        milp_calls=tr.mip_used.sum(),
                    )
                )
                if p != "qr":
                    continue
                if m != "uniform" and a != "fixed":
                    log = pd.read_csv(d / "training.csv").dropna(subset=["validation_cost"])
                    learning.append(
                        log[["episode"]].assign(
                            method=m,
                            algorithm=a,
                            seed=s,
                            validation_mean_cny=log.validation_cost / 180,
                            fixed_mean_cny=best.validation_cost / 180,
                        )
                    )
                if a == "DDQN" or (m == "beta_global" and a == "fixed"):
                    subset = tr[
                        (tr.voyage_id.eq("V853") & (m == "beta_global"))
                        | (tr.voyage_id.eq("V723") & (a == "DDQN") & tr.block.isin([18, 19]))
                    ]
                    trajectories.append(
                        subset.assign(
                            period=subset.block + 1, shortfall_kw=subset.unmet_kwh / ex.e.DT
                        )
                    )
    raw = pd.concat(runs, ignore_index=True)
    base = raw.query("scenario=='base'")
    assert len(base) == 56700 and not base.duplicated(KEY + ["seed", "voyage_id"]).any()
    totals = base.groupby(KEY + ["seed"]).total_cost.sum()
    table = totals.groupby(level=KEY).agg(["mean", "std", "count"]).reset_index()
    table = table.merge(pd.DataFrame(scans), on=KEY[:2])
    table.loc[table.algorithm != "fixed", "fixed_tau"] = np.nan
    ex.csv(table, out / "table_7.csv")
    sel = base.query("predictor=='qr' or (predictor=='bilstm' and method=='beta_global')")
    fields = [
        "fuel_cost",
        "battery_cost",
        "short_cost",
        "sur_cost",
        "terminal_penalty",
        "total_cost",
        "unmet_kwh",
        "shortage_voyage",
    ]
    parts = sel.groupby(KEY)[fields].mean().reset_index()
    parts["shortage_pct"] = 100 * parts.pop("shortage_voyage")
    ex.csv(parts, out / "table_8.csv")
    ex.csv(paired_counts(base), out / "figure_5.csv")
    ex.csv(pd.concat(trajectories), out / "figure_7_by_seed.csv")
    ex.csv(pd.concat(learning), out / "figure_8_by_seed.csv")
    sensitivity = raw.query("predictor=='qr' and method=='beta_phase'").copy()
    sensitivity["bias_pct"] = sensitivity.scenario.map(
        {k: round(100 * v.get("bias", 0)) for k, v in ex.SCENARIOS.items()}
    )
    by_bias = sensitivity.groupby(["algorithm", "bias_pct"], as_index=False).total_cost.mean()
    assert len(by_bias) == 15
    ex.csv(by_bias, out / "figure_10.csv")
    ex.csv(pd.DataFrame(timing), out / "solver_calls.csv")
    return base


def summarize(root):
    out = root / "summary"
    try:
        forecasts(root, out)
        base = dispatch(root, out)
        sweep(root, out)
        ablations(root, base, out)
    except FileNotFoundError as err:
        raise SystemExit(
            f"Missing {err.filename}. Complete the relevant stage or run 'python run.py all'."
        ) from err
    print(f"Numerical summaries written to {out}", flush=True)
