"""Experiment definitions for the 900-voyage study."""

from pathlib import Path
import hashlib, shutil, os
from . import engine as e
from . import timeout_retry

timeout_retry.enable(e)
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "voyages.csv"
SEEDS = tuple(range(42, 52))
FSEEDS = tuple(range(20261130, 20261140))
PRED = ("persistence", "lstm", "bilstm", "qr", "qrlstm")
METHODS = ("uniform", "beta_global", "beta_phase")
ALGS = ("DDQN", "TD3")

FOCUS = (("qr", "beta_phase"),)
MASKS = {
    "base": (),
    "no_pretrain": (),
    "no_energy": (0, 1, 2, 27),
    "no_time": (3, 4, 5, 6, 21, 22, 23, 24, 25, 26),
}
MASKS["neither"] = MASKS["no_energy"] + MASKS["no_time"]
KEY = ["predictor", "method", "algorithm", "seed", "variant"]
SCENARIOS = {
    "base": {},
    "bias_minus10": dict(bias=-0.10),
    "bias_plus10": dict(bias=0.10),
    "bias_minus20": dict(bias=-0.20),
    "bias_plus20": dict(bias=0.20),
}


def csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(p, variant, quick, sc="base"):
    o = SCENARIOS[sc]
    e.H_CAP = o.get("cap", 14.0)
    e.H_INITIAL = o.get("initial", e.H_CAP)
    e.WINDOW = o.get("window", 4)
    e.FIX_RATE = o.get("rate")
    e.MASK = MASKS[variant]
    e.BIDIR = p == "bilstm"
    e.USE_PRETRAIN = variant != "no_pretrain"
    e.MATCH_ZERO = True
    e.EXPERIMENT = p
    e.EPISODES = 10 if quick else 1080
    e.LSTM_MAX_EPOCHS = 1 if quick else 100
    e.GUIDANCE_VOYAGES = e.GUIDANCE_STATES_PER_PHASE = 2 if quick else 12
    e.PRETRAIN_UPDATES = 2 if quick else 600


def prepare(task):
    root, p, quick = task
    configure(p, "base", quick)
    d = root / p
    d.mkdir(exist_ok=True, parents=True)
    if not (d / "ready").exists():
        y, ids, roles = e.load_data(DATA)
        assert ids == [f"V{i:03d}" for i in range(1, 901)]
        e.prepare(y, ids, roles, d)
        (d / "ready").write_text("ok")
    return p


def directory(root, p, m, a, s, v):
    return root / p / v / "jobs" / f"{p}_{m}_{a}_{s}"


def train(task):
    root, p, m, a, s, v, quick = task
    configure(p, v, quick)
    d = root / p / v
    d.mkdir(exist_ok=True, parents=True)
    if a == "setup":
        if not (d / "prepared.pkl").exists():
            shutil.copyfile(root / p / "prepared.pkl", d / "prepared.pkl")
        e.job(d, p, m, "fixed")
        e.prepare_guidance_job(d, p, m)
        return p, m, a
    dest = directory(root, p, m, a, s, v)
    if v == "base":
        e.job(d, p, m, a, s)
    elif not (dest / "done.json").exists():
        dest.mkdir(exist_ok=True, parents=True)
        data = pd.read_pickle(root / p / "prepared.pkl")
        g = e.load_guidance(root / p / "base", p, m)

        for key in ("states", "replay_s", "replay_n"):
            g[key][:, list(e.MASK)] = 0.0
        agent, ep, stage, cost = e.train_pretrained_agent(data, p, m, a, s, g, dest)
        torch.save(
            dict(weights=agent.weights(), selected_episode=ep, selected_stage=stage),
            dest / "policy.pt",
        )
        e.dump_json(dest / "done.json", dict(episode=ep, validation_cost=cost, mask=e.MASK))
    return p, m, a, s, v


def annotate(scores, tr):
    scores["shortage_voyage"] = (scores.shortage_steps > 0).astype(float)
    demand = tr.groupby("voyage_id").actual_kw.sum() * e.DT
    scores["unserved_fraction"] = scores.unmet_kwh / scores.voyage_id.map(demand)
    for df in (scores, tr):
        df["fuel_cost"] = df.hydrogen_kg * e.H_PRICE
        df["battery_cost"] = (
            df.battery_throughput_kwh if df is scores else (df.charge_kw + df.discharge_kw) * e.DT
        ) * e.BAT_COST
        df["short_cost"] = df.unmet_kwh * e.SHORT_COST
        df["sur_cost"] = df.surplus_kwh * e.SURPLUS_COST
        assert np.allclose(
            df.total_cost,
            df.fuel_cost + df.battery_cost + df.short_cost + df.sur_cost + df.terminal_penalty,
            atol=1e-6,
            rtol=0,
        )
    tr["fc_ramp_binding"] = abs(tr.fc_actual_kw - tr.fc_previous_kw) >= e.RAMP - 1e-5
    tr["fc_cap_binding"] = tr.fc_actual_kw >= tr.block.map(e.fc_cap) - 1e-5
    tr["battery_limit"] = (tr.discharge_kw >= e.BAT_MAX - 1e-5) | (tr.charge_kw >= e.BAT_MAX - 1e-5)
    tr["battery_floor"] = tr.energy_after_kwh <= e.E_MIN + 1e-5
    tr["stop_margin_kg"] = tr.hydrogen_after_kg - e.H_MIN - tr.fc_actual_kw.map(e.stopping_use)
    tr["hydrogen_binding"] = tr.stop_margin_kg < 1e-5
    tr["cost_to_date"] = tr.groupby("voyage_id").total_cost.cumsum()


def evaluate(task):
    root, p, m, a, s, v, quick = task
    dest = directory(root, p, m, a, s, v)
    cache = dest / "replay.pkl"
    if cache.exists():
        return p, m, a, s, v
    item = torch.load(dest / "policy.pt", map_location="cpu", weights_only=True)
    if a == "fixed":
        choose = lambda state: item["fixed_tau"]
    else:
        agent = e.Agent(a, s)
        agent.restore(item["weights"])
        choose = lambda state: agent.action(state)[1]
    result = []
    audits = []
    traj = []
    scenarios = SCENARIOS if (p, m) in FOCUS and v == "base" else ["base"]
    for sc in scenarios:
        configure(p, v, quick, sc)
        data = pd.read_pickle(root / p / "prepared.pkl")
        data["forecasts"][p][720:900] *= 1 + SCENARIOS[sc].get("bias", 0)
        env = e.Environment(data, p, m, e.Planner())
        scores, tr = e.replay(env, range(720, 900), choose, True)
        for df in (scores, tr):
            for col, val in zip(KEY, [p, m, a, s, v]):
                df[col] = val
            df["split"] = "test"
            df["scenario"] = sc
        if sc == "base" and v == "base":
            raw = pd.read_csv(dest / "voyage_scores.csv").query("split=='test'")
            assert raw.voyage_id.tolist() == scores.voyage_id.tolist()
            np.testing.assert_allclose(raw.total_cost, scores.total_cost, rtol=0, atol=1e-5)
        annotate(scores, tr)
        audit = e.audit_trace(tr)
        audit["window_violation"] = np.maximum(tr.refuel_kg - tr.block.map(e.rate), 0).max()
        if e.FIX_RATE is not None:
            audit["quota_error"] = np.abs(
                tr.refuel_kg - np.minimum(tr.block.map(e.quota), e.H_CAP - tr.hydrogen_before_kg)
            ).max()
        assert audit.select_dtypes("number").drop(columns="seed").max().max() < 1e-5, audit
        audit["scenario"] = sc
        audit["variant"] = v
        scores["selected_episode"] = item.get("selected_episode", 0)
        result.append(scores)
        audits.append(audit)
        if sc == "base" and v == "base":
            traj.append(tr)
    tmp = cache.with_suffix(".tmp")
    pd.to_pickle((pd.concat(result), pd.concat(audits), pd.concat(traj) if traj else None), tmp)
    os.replace(tmp, cache)
    return p, m, a, s, v


def sweep(task):
    root, p, m, quick = task
    configure(p, "base", quick)
    d = directory(root, p, m, "fixed", 0, "base")
    if (d / "sweep.pkl").exists():
        return p, m
    data = pd.read_pickle(root / p / "prepared.pkl")
    env = e.Environment(data, p, m, e.Planner())
    tr = pd.read_pickle(d / "replay.pkl")[2]
    grid = e.TAUS if quick else np.round(np.linspace(0.20, 0.95, 16), 2)
    rows = []
    voy = []
    for tau in grid:
        f, _ = e.replay(env, range(720, 900), lambda x: tau)
        voy.append(f.assign(tau=tau, predictor=p, method=m))
    for r in tr.itertuples():
        env.reset(data["ids"].index(r.voyage_id))
        for tau in grid:
            env.t = r.block
            env.previous = r.fc_previous_kw
            env.energy = r.energy_before_kwh
            env.hydrogen = r.hydrogen_before_kg
            z = env.step(tau, True)[3]
            rows.append(
                dict(
                    predictor=p,
                    method=m,
                    voyage_id=r.voyage_id,
                    block=r.block,
                    tau=tau,
                    reference_tau=r.tau,
                    ref_kw=z["plan_load_kw"],
                    ref_kwh=z["ref_energy_kwh"],
                    objective=z["plan_objective"],
                    first_actual_cost=z["total_cost"],
                    fc_plan_kw=z["fc_plan_kw"],
                )
            )
    pd.to_pickle((pd.DataFrame(rows), pd.concat(voy)), d / "sweep.tmp")
    os.replace(d / "sweep.tmp", d / "sweep.pkl")
    return p, m
