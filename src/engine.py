"""Forecasting, Beta whitening, rolling dispatch and policy learning."""

FORECAST_SEED = 20261130
TRAIN = list(range(540))
EPISODES = 1080
VALIDATION_EVERY = 60
LSTM_MAX_EPOCHS = 100
LSTM_PATIENCE = 12


USE_PRETRAIN = True
GUIDANCE_VOYAGES = 12
GUIDANCE_STATES_PER_PHASE = 12
PRETRAIN_UPDATES = 600
PRETRAIN_LR = 0.001
DDQN_LR = 0.0003
CRITIC_LR = 0.0003
ACTOR_LR = 0.0001
DDQN_TARGET_TAU = 0.01
TD3_POLICY_DELAY = 4
TD3_ACTOR_WARMUP_STEPS = 256

ENABLE_POWER_RESERVE = True
RESERVE_QUANTILE = 0.99
RESERVE_COST = 10.0
SOLVER_TIME_LIMIT_SECONDS = 5.0
# ==============================================================

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import json, pickle, time
from pathlib import Path
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import betaincinv
from scipy.sparse import lil_matrix
from sklearn.ensemble import GradientBoostingRegressor
import highspy

torch.set_num_threads(1)
DT = 0.25
T = 28
FC_MAX, FC_INITIAL, RAMP = 120.0, 50.0, 20.0
BAT_CAP, E_MIN, E_MAX, E_INITIAL = 200.0, 40.0, 160.0, 100.0
BAT_MAX, ETA = 40.0, 0.95
H_CAP, H_MIN, H_INITIAL, H_RATE, H_PRICE = 14.0, 1.4, 14.0, 0.06, 10.0
REFUEL_MAX = 6.0
BAT_COST, SHORT_COST, SURPLUS_COST, TERMINAL_COST = 0.10, 100.0, 5.0, 1.25
TAUS = np.array([0.20, 0.35, 0.50, 0.75, 0.95])
TAU_MIN, TAU_MAX = 0.20, 0.95
EXPERIMENT = "lstm"
PHASE_NAMES = ("departure", "cruising", "approach", "berthing")
HISTORY = 8


def dump_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def dump_pickle(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def phase(t):
    if 12 <= t <= 15:
        return 3
    k = t if t < 12 else t - 16
    return 0 if k < 3 else (1 if k < 9 else 2)


def berth(t):
    return 12 <= t <= 15


MATCH_ZERO = False
BIDIR = False
MASK = ()
WINDOW = 4
FIX_RATE = None


def rate(t):
    return REFUEL_MAX if 12 <= t < 12 + WINDOW else 0.0


def quota(t):
    return min(rate(t), FIX_RATE) if FIX_RATE is not None else rate(t)


def fc_cap(t):
    return 0.0 if berth(t) else min(FC_MAX, RAMP * (12 - t)) if t < 12 else FC_MAX


def load_data(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    needed = {
        "voyage_id",
        "block",
        "equivalent_actual_kw",
        "policy_split",
        "fc_must_off",
        "berth_planned",
        "refuel_max_kg",
    }
    if needed - set(df):
        raise ValueError("Missing fields: " + str(needed - set(df)))
    groups = []
    ids = []
    roles = []
    for vid, g in df.groupby("voyage_id", sort=True):
        g = g.sort_values("block")
        if list(g.block) != list(range(T)) or g.policy_split.nunique() != 1:
            raise ValueError("Expected 28 blocks in a single split")
        for col in ("fc_must_off", "berth_planned"):
            flags = g[col].astype(str).str.lower().isin(["true", "1"]).to_numpy()
            if not np.array_equal(flags, np.array([berth(t) for t in range(T)])):
                raise ValueError("Expected berth at blocks 12-15: " + str(vid))
        if not np.allclose(
            g.refuel_max_kg, np.array([REFUEL_MAX if berth(t) else 0.0 for t in range(T)])
        ):
            raise ValueError("Unexpected refueling rate")
        y = g.equivalent_actual_kw.to_numpy(float)
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("Loads must be finite and nonnegative")
        if "actual_kw" in g and not np.allclose(y, g.actual_kw.to_numpy(float) * 0.2):
            raise ValueError("Unexpected scaling")
        groups.append(y)
        ids.append(str(vid))
        roles.append(str(g.policy_split.iloc[0]))
    if roles != ["train"] * 540 + ["validation"] * 180 + ["test"] * 180:
        raise ValueError("Expected a 540/180/180 split")
    return np.stack(groups), ids, roles


def features(y, t, j, initial):
    """Forecast j >= t using past loads and scheduled conditions."""
    hist = np.zeros((HISTORY, 2), dtype=np.float32)
    past = y[max(0, t - HISTORY) : t]
    if len(past):
        hist[-len(past) :, 0] = past / 160.0
        hist[-len(past) :, 1] = 1.0
    last = float(y[t - 1]) if t else initial
    avg = float(np.mean(past)) if t else initial
    sd = float(np.std(past)) if len(past) > 1 else 0.0
    p = phase(j)

    static = np.array(
        [
            t / 28.0,
            j / 28.0,
            (j - t + 1) / 28.0,
            last / 160.0,
            avg / 160.0,
            sd / 80.0,
            float(t == 0),
            float(j >= 16),
            *(float(p == k) for k in range(4)),
        ],
        dtype=np.float32,
    )
    return hist, static


def dataset(y, indices, initial):
    seq = []
    static = []
    target = []
    meta = []
    for v in indices:
        for t in range(T):
            for j in range(t, T):
                a, b = features(y[v], t, j, initial)
                seq.append(a)
                static.append(b)
                target.append(y[v, j] / 160.0)
                meta.append((v, t, j))
    return (
        np.array(seq),
        np.array(static),
        np.array(target, dtype=np.float32),
        np.array(meta, dtype=int),
    )


class LoadLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(2, 12 if BIDIR else 24, batch_first=True, bidirectional=BIDIR)
        self.head = nn.Sequential(
            nn.Linear(24 + 12, 32), nn.ReLU(), nn.Linear(32, 3 if EXPERIMENT == "qrlstm" else 1)
        )

    def forward(self, seq, static):
        _, (hidden, _) = self.encoder(seq)

        encoded = torch.cat((hidden[-2], hidden[-1]), dim=1) if BIDIR else hidden[-1]
        z = self.head(torch.cat((encoded, static), dim=1))
        if EXPERIMENT == "qrlstm":
            return torch.cumsum(nn.functional.softplus(z, beta=5), dim=1)
        return z.squeeze(-1)


def forecast_loss(pred, target):
    if EXPERIMENT != "qrlstm":
        return nn.functional.mse_loss(pred, target)
    error = target[:, None] - pred
    q = pred.new_tensor([0.05, 0.5, 0.95])
    return torch.maximum(q * error, (q - 1) * error).mean()


def fit_lstm(seq, static, target, meta, out, *, inner_initial):
    """Select epochs using the inner holdout of the forecasting subset."""
    torch.manual_seed(FORECAST_SEED)
    rng = np.random.default_rng(FORECAST_SEED)
    x = torch.from_numpy(seq)
    s = torch.from_numpy(static)
    yy = torch.from_numpy(target)

    full_s = s
    s = full_s.clone()
    s[meta[:, 1] == 0, 3:5] = inner_initial / 160.0
    train = np.flatnonzero(meta[:, 0] < 240)
    hold = np.flatnonzero(meta[:, 0] >= 240)
    model = LoadLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    best = np.inf
    best_epoch = 1
    stale = 0
    log = []
    for epoch in range(1, LSTM_MAX_EPOCHS + 1):
        model.train()
        losses = []
        for idx in np.array_split(rng.permutation(train), max(1, int(np.ceil(len(train) / 256)))):
            loss = forecast_loss(model(x[idx], s[idx]), yy[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl = float(forecast_loss(model(x[hold], s[hold]), yy[hold]))
        log.append(dict(epoch=epoch, fit_loss=np.mean(losses), inner_holdout_loss=vl))
        if vl < best - 1e-6:
            best = vl
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if epoch % 25 == 0:
            print(EXPERIMENT, FORECAST_SEED, epoch, "holdout loss", vl, flush=True)
        if stale >= LSTM_PATIENCE:
            break

    torch.manual_seed(FORECAST_SEED)
    rng = np.random.default_rng(FORECAST_SEED)
    model = LoadLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    s = full_s
    for epoch in range(best_epoch):
        model.train()
        for idx in np.array_split(rng.permutation(len(yy)), max(1, int(np.ceil(len(yy) / 256)))):
            loss = forecast_loss(model(x[idx], s[idx]), yy[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    model.eval()
    torch.save(
        {"state_dict": model.state_dict(), "selected_epochs": best_epoch},
        out / ("BiLSTM_model.pt" if BIDIR else "LSTM_model.pt"),
    )
    save_csv(pd.DataFrame(log), out / ("BiLSTM_epochs.csv" if BIDIR else "LSTM_epochs.csv"))
    return model, best_epoch


def predict_lstm(model, seq, static):
    ans = []
    with torch.no_grad():
        for start in range(0, len(seq), 1024):
            ans.extend(
                model(
                    torch.from_numpy(seq[start : start + 1024]),
                    torch.from_numpy(static[start : start + 1024]),
                ).numpy()
                * 160.0
            )
    return np.maximum(0, np.array(ans))


def horizon_group(h):
    return 0 if h == 1 else 1 if h <= 4 else 2 if h <= 8 else 3 if h <= 16 else 4


def moment_fit(z, w):
    w = w / w.sum()
    mu = float(w @ z)
    var = float(w @ ((z - mu) ** 2))
    if len(z) < 20 or not (0 < mu < 1 and 1e-8 < var < mu * (1 - mu)):
        return None
    k = mu * (1 - mu) / var - 1
    return (mu * k, (1 - mu) * k)


F, D, C, E, H, Q, U, S, Y = range(9)


def shutdown_planes():
    """sum(max(F-l*RAMP,0)) as a convex piecewise linear envelope."""
    return range(max(1, int(np.ceil(FC_MAX / RAMP))))


class Planner:
    # The timing benchmark switches to the integer model at every step.
    direct_milp = False

    def __init__(self):
        self.models = {}
        self.calls = 0
        self.mip_calls = 0
        self.seconds = 0.0
        self.max_seconds = 0.0
        self.numeric_retries = 0
        self.last = {}

    def build(self, t, integer=False):
        n = T - t
        reserve = ENABLE_POWER_RESERVE and n > 1
        z = 9 * n
        af = z + 1
        ab = z + 2
        gap = z + 3
        size = z + 1 + (3 if reserve else 0)

        fixed = [k for k in range(n) if FIX_RATE is not None and quota(t + k) > 0]
        offset = size
        size += len(fixed)

        def ix(kind, k):
            return kind * n + k

        cost = np.zeros(size)
        lb = np.zeros(size)
        ub = np.full(size, highspy.kHighsInf)
        for k in range(n):
            block = t + k
            ub[ix(F, k)] = fc_cap(block)
            ub[ix(D, k)] = ub[ix(C, k)] = BAT_MAX
            lb[ix(E, k)] = E_MIN
            ub[ix(E, k)] = E_MAX
            lb[ix(H, k)] = H_MIN
            ub[ix(H, k)] = H_CAP
            ub[ix(Q, k)] = quota(block)
            ub[ix(Y, k)] = 1.0
            cost[ix(F, k)] = H_PRICE * H_RATE * DT + 1e-6 * (n - k) / T
            cost[ix(D, k)] = cost[ix(C, k)] = BAT_COST * DT
            cost[ix(Q, k)] = 1e-6
            cost[ix(U, k)] = SHORT_COST * DT
            cost[ix(S, k)] = SURPLUS_COST * DT
        cost[z] = TERMINAL_COST
        if reserve:
            ub[af] = fc_cap(t + 1)
            ub[ab] = BAT_MAX
            cost[gap] = RESERVE_COST * DT
        rows = []
        lower = []
        upper = []

        def add(a, l, u):
            rows.append(a)
            lower.append(l)
            upper.append(u)
            return len(rows) - 1

        balances = []
        e0 = h0 = f0 = risk_row = None
        for k in range(n):
            balances.append(
                add({ix(F, k): 1, ix(D, k): 1, ix(C, k): -1, ix(U, k): 1, ix(S, k): -1}, 0, 0)
            )
            a = {ix(E, k): 1, ix(C, k): -DT * ETA, ix(D, k): DT / ETA}
            if k:
                a[ix(E, k - 1)] = -1
            r = add(a, 0, 0)
            if k == 0:
                e0 = r
            a = {ix(H, k): 1, ix(F, k): H_RATE * DT, ix(Q, k): -1}
            if k:
                a[ix(H, k - 1)] = -1
            r = add(a, 0, 0)
            if k == 0:
                h0 = r
            a = {ix(F, k): 1}
            if k:
                a[ix(F, k - 1)] = -1
            r = add(a, -RAMP, RAMP)
            if k == 0:
                f0 = r
            add({ix(D, k): 1, ix(Y, k): -BAT_MAX}, -highspy.kHighsInf, 0)
            add({ix(C, k): 1, ix(Y, k): BAT_MAX}, -highspy.kHighsInf, BAT_MAX)
            # H_after >= H_MIN + H_RATE*DT*sum_l max(F-l*RAMP,0)。

            for q in shutdown_planes():
                if q:
                    add(
                        {ix(H, k): 1, ix(F, k): -H_RATE * DT * q},
                        H_MIN - H_RATE * DT * RAMP * q * (q + 1) / 2,
                        highspy.kHighsInf,
                    )
        for j, k in enumerate(fixed):
            b = offset + j
            ub[b] = 1.0
            a = quota(t + k)
            add({ix(Q, k): 1, b: a}, a, highspy.kHighsInf)
            add({ix(H, k): 1, b: -(H_CAP - H_MIN)}, H_MIN, highspy.kHighsInf)
        add({ix(E, n - 1): 1, z: 1}, E_INITIAL, highspy.kHighsInf)
        if reserve:
            add({af: 1, ix(F, 0): -1}, -highspy.kHighsInf, RAMP)
            add({ab: 1, ix(E, 0): -ETA / DT}, -highspy.kHighsInf, -ETA * E_MIN / DT)
            for q in shutdown_planes():
                add(
                    {ix(H, 0): 1, af: -H_RATE * DT * (q + 1)},
                    H_MIN - H_RATE * DT * RAMP * q * (q + 1) / 2,
                    highspy.kHighsInf,
                )
            risk_row = add({af: 1, ab: 1, gap: 1}, 0, highspy.kHighsInf)
        matrix = lil_matrix((len(rows), size))
        for r, values in enumerate(rows):
            for col, value in values.items():
                matrix[r, col] = value
        a = matrix.tocsr()
        solver = highspy.Highs()
        solver.setOptionValue("output_flag", False)
        solver.setOptionValue("threads", 1)
        solver.setOptionValue("time_limit", SOLVER_TIME_LIMIT_SECONDS)
        solver.setOptionValue("mip_rel_gap", 1e-8)
        solver.setOptionValue("primal_feasibility_tolerance", 1e-9)
        solver.setOptionValue("dual_feasibility_tolerance", 1e-9)
        solver.addCols(
            size,
            cost,
            lb,
            ub,
            0,
            np.zeros(size + 1, dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=float),
        )
        solver.addRows(
            len(rows),
            np.array(lower),
            np.array(upper),
            a.nnz,
            a.indptr.astype(np.int32),
            a.indices.astype(np.int32),
            a.data,
        )
        if integer:
            ii = np.arange(Y * n, (Y + 1) * n, dtype=np.int32)
            ii = np.r_[ii, np.arange(offset, size, dtype=np.int32)]
            solver.changeColsIntegrality(
                len(ii), ii, np.full(len(ii), highspy.HighsVarType.kInteger, dtype=np.uint8)
            )
        return dict(
            fixed=fixed,
            solver=solver,
            n=n,
            balances=np.array(balances, dtype=np.int32),
            shortages=np.arange(U * n, (U + 1) * n, dtype=np.int32),
            e0=e0,
            h0=h0,
            f0=f0,
            risk_row=risk_row,
            gap=gap,
            reserve=reserve,
        )

    def solve(self, t, load, energy, hydrogen, previous, risk_load=None):
        load = np.asarray(load, dtype=float)
        if len(load) != T - t or not np.isfinite(load).all() or (load < 0).any():
            raise ValueError("Invalid load vector")
        if (
            ENABLE_POWER_RESERVE
            and t < T - 1
            and (risk_load is None or not np.isfinite(risk_load) or risk_load < 0)
        ):
            raise ValueError("A next-step risk load is required")
        started = time.perf_counter()
        self.calls += 1
        for integer in (True,) if self.direct_milp else (False, True):
            key = (t, integer)
            if key not in self.models:
                self.models[key] = self.build(t, integer)
            m = self.models[key]
            s = m["solver"]
            n = m["n"]
            s.clearSolver()
            s.changeRowsBounds(n, m["balances"], load, load)

            s.changeColsBounds(n, m["shortages"], np.zeros(n), load)
            for row, value in ((m["e0"], energy), (m["h0"], hydrogen)):
                s.changeRowBounds(row, value, value)
            s.changeRowBounds(m["f0"], previous - RAMP, previous + RAMP)
            if m["reserve"]:
                s.changeRowBounds(m["risk_row"], float(risk_load), highspy.kHighsInf)
            s.run()
            status = s.getModelStatus()
            if status == highspy.HighsModelStatus.kInfeasible:
                self.numeric_retries += 1
                s.clearSolver()
                s.setOptionValue("primal_feasibility_tolerance", 1e-7)
                s.run()
                status = s.getModelStatus()
                s.setOptionValue("primal_feasibility_tolerance", 1e-9)
            if status != highspy.HighsModelStatus.kOptimal:
                raise RuntimeError(
                    "Dispatch failed: "
                    + str(status)
                    + ", block="
                    + str(t)
                    + f" energy={energy:.12f} hydrogen={hydrogen:.12f} previous_fc={previous:.12f}"
                )
            x = np.array(s.getSolution().col_value)
            simultaneous = np.minimum(x[D * n : (D + 1) * n], x[C * n : (C + 1) * n]).max()
            violation = max(
                [
                    min(abs(x[Q * n + k] - quota(t + k)), abs(x[H * n + k] - H_CAP))
                    for k in m["fixed"]
                ]
                or [0.0]
            )
            if integer or max(simultaneous, violation) < 1e-7:
                break
            self.mip_calls += 1
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        self.max_seconds = max(self.max_seconds, elapsed)
        next_e = float(x[E * n])
        next_h = float(x[H * n])
        first_fc = float(x[0])
        available_fc = available_bat = risk_gap = 0.0
        if m["reserve"]:
            available_fc = max(0.0, min(fc_cap(t + 1), first_fc + RAMP, hydrogen_fc_limit(next_h)))
            available_bat = max(0.0, min(BAT_MAX, (next_e - E_MIN) * ETA / DT))
            risk_gap = max(0.0, float(risk_load) - available_fc - available_bat)
        plan_short = x[U * n : (U + 1) * n]
        reserve_slack = min(
            float(x[H * n + k]) - H_MIN - stopping_use(float(x[k])) for k in range(n)
        )
        self.last = dict(
            plan_objective=float(s.getObjectiveValue()),
            mip_used=int(integer),
            mean_ref_kw=float(load.mean()),
            ref_energy_kwh=float(load.sum() * DT),
            risk_load_next_kw=float(risk_load) if m["reserve"] else 0.0,
            reserve_fc_available_kw=available_fc,
            reserve_bat_available_kw=available_bat,
            reserve_gap_kw=risk_gap,
            reserve_planning_penalty=RESERVE_COST * DT * risk_gap,
            fc_plan_kw=first_fc,
            plan_unmet_kw=float(plan_short[0]),
            plan_unmet_upper_violation_kw=float(np.maximum(plan_short - load, 0).max()),
            plan_shutdown_margin_kg=reserve_slack,
            plan_energy_after_kwh=next_e,
            plan_hydrogen_after_kg=next_h,
        )
        return first_fc, float(max(0, x[Q * n])), float(elapsed)


def stopping_use(fc):
    return H_RATE * DT * sum(max(0.0, fc - RAMP * j) for j in shutdown_planes() if j)


def hydrogen_fc_limit(hydrogen):
    lo, hi = 0.0, FC_MAX
    for _ in range(45):
        mid = (lo + hi) / 2
        if H_RATE * DT * mid + stopping_use(mid) <= hydrogen - H_MIN + 1e-10:
            lo = mid
        else:
            hi = mid
    return lo


def execute(t, actual, planned_fc, planned_refill, energy, hydrogen, previous):
    low = 0.0 if berth(t) else max(0.0, previous - RAMP)
    high = 0.0 if berth(t) else min(fc_cap(t), previous + RAMP, hydrogen_fc_limit(hydrogen))
    if high < low - 1e-5:
        raise RuntimeError("Incompatible hydrogen and ramp bounds")
    high = max(low, high)
    dcap = min(BAT_MAX, max(0, energy - E_MIN) * ETA / DT)
    ccap = min(BAT_MAX, max(0, E_MAX - energy) / (ETA * DT))
    a = max(low, actual - dcap)
    b = min(high, actual + ccap)
    if a <= b:
        fc = float(np.clip(planned_fc, a, b))
    elif actual > high + dcap:
        fc = high
    else:
        fc = low
    d = min(dcap, max(0, actual - fc))
    c = min(ccap, max(0, fc - actual))
    unmet = max(0, actual - fc - d + c) * DT
    surplus = max(0, fc + d - c - actual) * DT
    next_e = energy + DT * (ETA * c - d / ETA)
    used = H_RATE * DT * fc
    q = min(max(0, planned_refill), quota(t), max(0, H_CAP - hydrogen + used))
    next_h = hydrogen - used + q
    terminal = TERMINAL_COST * max(0, E_INITIAL - next_e) if t == T - 1 else 0.0
    cost = (
        H_PRICE * used
        + BAT_COST * DT * (c + d)
        + SHORT_COST * unmet
        + SURPLUS_COST * surplus
        + terminal
    )
    return dict(
        fc_actual_kw=fc,
        charge_kw=c,
        discharge_kw=d,
        unmet_kwh=unmet,
        surplus_kwh=surplus,
        energy_after_kwh=next_e,
        hydrogen_after_kg=next_h,
        refuel_kg=q,
        hydrogen_kg=used,
        terminal_penalty=terminal,
        total_cost=cost,
        soc_after=next_e / BAT_CAP,
    )


class Environment:
    def __init__(self, prepared, predictor, method, planner):
        self.data = prepared
        self.predictor = predictor
        self.method = method
        self.planner = planner
        self.forecasts = prepared["forecasts"][predictor]
        pars = np.ones((4, 2)) if method == "uniform" else prepared["params"][predictor][method]
        self.pars = np.asarray(pars)

    def reset(self, v):
        self.v = int(v)
        self.t = 0
        self.energy = E_INITIAL
        self.hydrogen = H_INITIAL
        self.previous = FC_INITIAL
        return self.state()

    def state(self):
        if self.t == 28:
            return np.zeros(28, dtype=np.float32)
        v, t = self.v, self.t
        forecast = self.forecasts[v, t, t:]
        a, b = self.pars[phase(t)]

        mu = a / (a + b)
        k = a + b
        short = forecast[: min(4, len(forecast))]
        last = self.data["y"][v, t - 1] if t else self.data["initial_forecast"]
        vals = [
            self.energy / BAT_CAP,
            self.hydrogen / H_CAP,
            self.previous / FC_MAX,
            t / 28.0,
            (28 - t) / 28.0,
            max(0, 12 - t) / 12.0,
            float(berth(t)),
            last / 160.0,
            *list(forecast[0] / 160.0),
            *list(short.mean(axis=0) / 160.0),
            *list(forecast.mean(axis=0) / 160.0),
            float(forecast[:, 0].max() / 160.0),
            float(forecast[:, 0].sum() * 0.25 / 400.0),
            mu,
            min(k, 100) / 100.0,
            *(float(phase(t) == c) for c in range(4)),
            float(t == 0),
            float(t >= 16),
            float(self.hydrogen < 3.0),
        ]
        state = np.array(vals, dtype=np.float32)
        state[list(MASK)] = 0.0
        return state

    def step(self, tau, record=False):
        v, t = self.v, self.t
        future = self.forecasts[v, t, t:]
        z = betaincinv(self.pars[:, 0], self.pars[:, 1], tau)
        qs = z[np.array([phase(j) for j in range(t, T)])]
        loads = future[:, 1] + (future[:, 2] - future[:, 1]) * qs
        risk_load = (
            (float(future[1, 2]) + self.data["reserve_margin_kw"][self.predictor])
            if t < T - 1
            else None
        )
        f, q, seconds = self.planner.solve(
            t, loads, self.energy, self.hydrogen, self.previous, risk_load
        )
        planning = dict(self.planner.last)

        actual = float(self.data["y"][v, t])
        result = execute(t, actual, f, q, self.energy, self.hydrogen, self.previous)
        result.update(planning)
        if record:
            result.update(
                voyage_id=self.data["ids"][v],
                block=t,
                phase=PHASE_NAMES[phase(t)],
                tau=float(tau),
                actual_kw=actual,
                point_kw=float(future[0, 0]),
                lower_kw=float(future[0, 1]),
                upper_kw=float(future[0, 2]),
                plan_load_kw=float(loads[0]),
                fc_plan_kw=f,
                refuel_plan_kg=q,
                energy_before_kwh=self.energy,
                hydrogen_before_kg=self.hydrogen,
                fc_previous_kw=self.previous,
                solve_seconds=seconds,
            )
        self.energy = result["energy_after_kwh"]
        self.hydrogen = result["hydrogen_after_kg"]
        self.previous = result["fc_actual_kw"]
        self.t += 1
        return self.state(), -result["total_cost"] / 100.0, self.t == 28, result


def mlp(inp, out):
    return nn.Sequential(
        nn.Linear(inp, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, out)
    )


def prepare_guidance_job(outstr, predictor, method):
    out = Path(outstr)
    folder = out / "guidance" / f"{predictor}_{method}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "guidance.npz"
    if path.exists() and (folder / "done.json").exists():
        return str(path)
    with (out / "prepared.pkl").open("rb") as f:
        prepared = pickle.load(f)
    scan = pd.read_csv(out / "jobs" / f"{predictor}_{method}_fixed_0" / "fixed_scan.csv")
    reference = float(scan.sort_values("validation_cost").iloc[0].tau)
    candidates = np.unique(np.r_[np.round(np.linspace(TAU_MIN, TAU_MAX, 16), 8), TAUS, reference])
    voyages = np.unique(np.rint(np.linspace(0, 539, min(540, GUIDANCE_VOYAGES))).astype(int))
    env = Environment(prepared, predictor, method, Planner())
    samples = []
    transitions = []
    phase_slots = {c: [t for t in range(T) if phase(t) == c] for c in range(4)}
    for i, v in enumerate(voyages):
        wanted = set()
        if i < GUIDANCE_STATES_PER_PHASE:
            for c, slots in phase_slots.items():
                wanted.add(slots[i % len(slots)])
        state = env.reset(int(v))
        for t in range(T):
            if t in wanted:
                samples.append((int(v), t, env.energy, env.hydrogen, env.previous, state.copy()))
            nxt, reward, done, _ = env.step(reference)
            transitions.append((state.copy(), reference, reward, nxt.copy(), done))
            state = nxt

    @lru_cache(maxsize=24000)
    def advance(snapshot, tau):
        v, t, e, h, f = snapshot
        env.reset(v)
        env.t = t
        env.energy = e
        env.hydrogen = h
        env.previous = f
        _, reward, _, _ = env.step(float(tau))
        return (v, t + 1, env.energy, env.hydrogen, env.previous), -reward * 100.0

    tails = {}

    def tail_cost(snapshot):
        path = []
        while snapshot[1] < T and snapshot not in tails:
            nxt, cost = advance(snapshot, reference)
            path.append((snapshot, cost))
            snapshot = nxt
        total = tails.get(snapshot, 0.0)
        for prev, cost in reversed(path):
            total += cost
            tails[prev] = total
        return total

    states = []
    costs = []
    meta = []
    started = time.perf_counter()
    for i, (v, t, e, h, f, s) in enumerate(samples, 1):
        row = []
        for tau in candidates:
            nxt, cost = advance((v, t, e, h, f), float(tau))
            row.append(cost + tail_cost(nxt))
        states.append(s)
        costs.append(row)
        meta.append((v, t))
        if i % 8 == 0 or i == len(samples):
            print(
                "guidance",
                predictor,
                method,
                i,
                "/",
                len(samples),
                "states, seconds",
                round(time.perf_counter() - started, 1),
                flush=True,
            )

    tmp = folder / ("guidance." + str(os.getpid()) + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            states=np.asarray(states, dtype=np.float32),
            costs=np.asarray(costs),
            taus=candidates,
            reference=np.array(reference),
            meta=np.asarray(meta, dtype=int),
            replay_s=np.stack([x[0] for x in transitions]),
            replay_tau=np.array([x[1] for x in transitions]),
            replay_r=np.array([x[2] for x in transitions]),
            replay_n=np.stack([x[3] for x in transitions]),
            replay_done=np.array([x[4] for x in transitions]),
        )
    os.replace(tmp, path)
    pd.DataFrame(
        [
            dict(
                voyage_id=prepared["ids"][int(v)],
                block=int(t),
                phase=PHASE_NAMES[phase(int(t))],
                tau=float(tau),
                remaining_actual_cost=float(costs[i][j]),
            )
            for i, (v, t) in enumerate(meta)
            for j, tau in enumerate(candidates)
        ]
    ).to_csv(folder / "guidance_targets.csv", index=False, encoding="utf-8-sig")
    dump_json(
        folder / "done.json",
        dict(
            reference_tau=reference,
            training_voyages=[prepared["ids"][int(v)] for v in voyages],
            states=len(states),
            candidates=len(candidates),
            solver_calls=env.planner.calls,
            definition="first_candidate_action_then_fixed_reference_to_end",
            seconds=time.perf_counter() - started,
            test_used_for_labels=False,
        ),
    )
    return str(path)


def load_guidance(out, predictor, method):
    path = Path(out) / "guidance" / f"{predictor}_{method}" / "guidance.npz"
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k].copy() for k in d.files}


class Agent:
    def __init__(self, algorithm, seed):
        if algorithm not in ("DDQN", "TD3"):
            raise ValueError("Choose DDQN or TD3 for a learned policy")
        self.algorithm = algorithm
        self.rng = np.random.default_rng(seed)
        self.sample_rng = np.random.default_rng(seed + 100003)
        self.guide_rng = np.random.default_rng(seed + 200003)
        torch.manual_seed(seed)
        self.replay = []
        self.pos = 0
        self.updates = 0
        self.actor_updates = 0
        self.online_steps = 0
        self.last_diagnostics = {}
        if algorithm == "DDQN":
            self.net = mlp(28, 5)
            self.target = deepcopy(self.net)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=DDQN_LR)
        else:
            self.actor = nn.Sequential(mlp(28, 1), nn.Tanh())
            self.actor_target = deepcopy(self.actor)
            self.critics = nn.ModuleList([mlp(29, 1), mlp(29, 1)])
            self.critics_target = deepcopy(self.critics)
            self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
            self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=CRITIC_LR)

    def action(self, state, explore=0.0):
        with torch.no_grad():
            x = torch.from_numpy(state)
            if self.algorithm == "DDQN":
                if explore > 0 and self.rng.random() < explore:
                    action = int(self.rng.integers(len(TAUS)))
                else:
                    action = int(self.net(x).argmax())
                return action, float(TAUS[action])
            a = float(self.actor(x).item())
            if explore > 0:
                a = float(np.clip(a + self.rng.normal(0, explore), -1, 1))
            return a, TAU_MIN + (a + 1) * 0.5 * (TAU_MAX - TAU_MIN)

    def initialize_reference(self, tau):
        if self.algorithm == "DDQN":
            with torch.no_grad():
                self.net[-1].weight.zero_()
                self.net[-1].bias.zero_()
                self.net[-1].bias[int(np.argmin(abs(TAUS - tau)))] = 0.01
            self.target.load_state_dict(self.net.state_dict())
        else:
            raw = float(np.clip(2 * (tau - TAU_MIN) / (TAU_MAX - TAU_MIN) - 1, -0.98, 0.98))
            with torch.no_grad():
                self.actor[0][-1].weight.zero_()
                self.actor[0][-1].bias.fill_(np.arctanh(raw))
            self.actor_target.load_state_dict(self.actor.state_dict())

    def pretrain(self, g, dest):
        states = torch.tensor(g["states"])
        taus = g["taus"]
        reference = float(g["reference"])
        if self.algorithm == "DDQN":
            idx = np.array([np.argmin(abs(taus - t)) for t in TAUS])
            targets = -g["costs"][:, idx] / 100.0
            refidx = int(np.argmin(abs(TAUS - reference)))
            network = self.net
        else:
            targets = -g["costs"] / 100.0
            refidx = int(np.argmin(abs(taus - reference)))
            network = self.critics
        yy = torch.tensor(targets, dtype=torch.float32)
        unique = np.unique(g["meta"][:, 0])
        hold_v = unique[3::4]
        if len(hold_v) == 0:
            hold_v = unique[-1:]
        hold = np.flatnonzero(np.isin(g["meta"][:, 0], hold_v))
        fit = np.flatnonzero(~np.isin(g["meta"][:, 0], hold_v))
        if not len(fit) or not len(hold):
            raise ValueError("Pretraining needs at least two voyages")
        actions = torch.tensor(2 * (taus - TAU_MIN) / (TAU_MAX - TAU_MIN) - 1, dtype=torch.float32)

        def loss_at(indices):
            s = states[indices]
            y = yy[indices]
            if self.algorithm == "DDQN":
                predictions = [self.net(s)]
            else:
                ss = s[:, None, :].expand(-1, len(actions), -1)
                inp = torch.cat((ss, actions[None, :, None].expand(len(s), -1, -1)), dim=-1)
                predictions = [c(inp).squeeze(-1) for c in self.critics]
            loss = 0.0
            for q in predictions:
                loss = (
                    loss
                    + nn.functional.smooth_l1_loss(q, y)
                    + nn.functional.smooth_l1_loss(q - q[:, [refidx]], y - y[:, [refidx]])
                )
            return loss

        optim = torch.optim.Adam(network.parameters(), lr=PRETRAIN_LR)
        best = np.inf
        weights = None
        best_step = 0
        log = []
        for step in range(1, PRETRAIN_UPDATES + 1):
            idx = self.guide_rng.choice(fit, size=min(64, len(fit)), replace=False)
            loss = loss_at(idx)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 5)
            optim.step()
            if step == 1 or step % 50 == 0 or step == PRETRAIN_UPDATES:
                with torch.no_grad():
                    value = float(loss_at(hold))
                log.append(
                    dict(step=step, fit_loss=float(loss.detach()), heldout_voyage_loss=value)
                )
                if value < best:
                    best = value
                    weights = deepcopy(network.state_dict())
                    best_step = step
        network.load_state_dict(weights)
        if self.algorithm == "DDQN":
            self.target.load_state_dict(self.net.state_dict())
            self.opt = torch.optim.Adam(self.net.parameters(), lr=DDQN_LR)
        else:
            self.critics_target.load_state_dict(self.critics.state_dict())
            self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=CRITIC_LR)
        save_csv(pd.DataFrame(log), Path(dest) / "pretraining.csv")
        dump_json(
            Path(dest) / "pretraining_info.json",
            dict(
                algorithm=self.algorithm,
                updates=PRETRAIN_UPDATES,
                best_update=best_step,
                heldout_training_voyages=[int(v) for v in hold_v],
                absolute_and_relative_value_targets=True,
                actor_supervised_pretraining=False,
                actor_initialization="reference_fixed_tau",
                future_test_labels=False,
            ),
        )

    def push(self, s, a, r, n, d, online=True):
        item = (s.copy(), a, float(r), n.copy(), bool(d))
        if len(self.replay) < 12000:
            self.replay.append(item)
        else:
            self.replay[self.pos] = item
        self.pos = (self.pos + 1) % 12000
        if online:
            self.online_steps += 1

    def prefill(self, g):
        ref = float(g["reference"])
        action = (
            int(np.argmin(abs(TAUS - ref)))
            if self.algorithm == "DDQN"
            else 2 * (ref - TAU_MIN) / (TAU_MAX - TAU_MIN) - 1
        )
        for s, r, n, done in zip(g["replay_s"], g["replay_r"], g["replay_n"], g["replay_done"]):
            self.push(s, action, r, n, done, False)

    def learn(self):
        if len(self.replay) < 64:
            return
        batch = [self.replay[i] for i in self.sample_rng.integers(len(self.replay), size=64)]
        s, a, r, n, d = zip(*batch)
        s = torch.tensor(np.array(s))
        n = torch.tensor(np.array(n))
        r = torch.tensor(r, dtype=torch.float32).reshape(-1, 1)
        d = torch.tensor(d, dtype=torch.float32).reshape(-1, 1)
        self.updates += 1
        actor_loss = actor_norm = np.nan
        if self.algorithm == "DDQN":
            ai = torch.tensor(a, dtype=torch.long).reshape(-1, 1)
            with torch.no_grad():
                ni = self.net(n).argmax(dim=1, keepdim=True)
                target = r + (1 - d) * self.target(n).gather(1, ni)
            pred = self.net(s).gather(1, ai)
            loss = nn.functional.smooth_l1_loss(pred, target)
            self.opt.zero_grad()
            loss.backward()
            gradnorm = nn.utils.clip_grad_norm_(self.net.parameters(), 5)
            self.opt.step()
            with torch.no_grad():
                for p, q in zip(self.net.parameters(), self.target.parameters()):
                    q.lerp_(p, DDQN_TARGET_TAU)
        else:
            aa = torch.tensor(a, dtype=torch.float32).reshape(-1, 1)
            with torch.no_grad():
                an = (self.actor_target(n) + (torch.randn_like(aa) * 0.2).clamp(-0.5, 0.5)).clamp(
                    -1, 1
                )
                inp = torch.cat((n, an), dim=1)
                target = r + (1 - d) * torch.minimum(
                    self.critics_target[0](inp), self.critics_target[1](inp)
                )
            inp = torch.cat((s, aa), dim=1)
            pred = self.critics[0](inp)
            loss = sum(nn.functional.smooth_l1_loss(c(inp), target) for c in self.critics)
            self.critic_opt.zero_grad()
            loss.backward()
            gradnorm = nn.utils.clip_grad_norm_(self.critics.parameters(), 5)
            self.critic_opt.step()
            if self.updates % TD3_POLICY_DELAY == 0:
                if self.online_steps >= TD3_ACTOR_WARMUP_STEPS:
                    self.critics.requires_grad_(False)
                    al = -self.critics[0](torch.cat((s, self.actor(s)), dim=1)).mean()
                    self.actor_opt.zero_grad()
                    al.backward()
                    actor_norm = float(nn.utils.clip_grad_norm_(self.actor.parameters(), 5))
                    self.actor_opt.step()
                    self.critics.requires_grad_(True)
                    actor_loss = float(al.detach())
                    self.actor_updates += 1
                with torch.no_grad():
                    for net, targetnet in (
                        (self.actor, self.actor_target),
                        (self.critics, self.critics_target),
                    ):
                        for p, q in zip(net.parameters(), targetnet.parameters()):
                            q.lerp_(p, 0.005)
        self.last_diagnostics = dict(
            update=self.updates,
            online_steps=self.online_steps,
            value_loss=float(loss.detach()),
            predicted_q_mean=float(pred.detach().mean()),
            target_q_mean=float(target.mean()),
            value_gradient_norm=float(gradnorm),
            actor_loss=actor_loss,
            actor_gradient_norm=actor_norm,
            actor_updates=self.actor_updates,
        )

    def weights(self):
        return deepcopy((self.net if self.algorithm == "DDQN" else self.actor).state_dict())

    def restore(self, w):
        (self.net if self.algorithm == "DDQN" else self.actor).load_state_dict(w)

    def training_state(self):
        state = dict(
            algorithm=self.algorithm,
            online_steps=self.online_steps,
            updates=self.updates,
            actor_updates=self.actor_updates,
            explore_rng=self.rng.bit_generator.state,
            sample_rng=self.sample_rng.bit_generator.state,
            guide_rng=self.guide_rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            replay_position=self.pos,
        )
        if self.algorithm == "DDQN":
            state.update(
                net=self.net.state_dict(),
                target=self.target.state_dict(),
                optimizer=self.opt.state_dict(),
            )
        else:
            state.update(
                actor=self.actor.state_dict(),
                actor_target=self.actor_target.state_dict(),
                critics=self.critics.state_dict(),
                critics_target=self.critics_target.state_dict(),
                actor_optimizer=self.actor_opt.state_dict(),
                critic_optimizer=self.critic_opt.state_dict(),
            )
        if self.replay:
            s, a, r, n, d = zip(*self.replay)
            state["replay"] = dict(
                s=torch.tensor(np.array(s)),
                a=torch.tensor(a),
                r=torch.tensor(r),
                n=torch.tensor(np.array(n)),
                d=torch.tensor(d),
            )
        return state


def replay(env, indices, choose, record=False):
    voyages = []
    trace = []
    for v in indices:
        state = env.reset(v)
        rows = []
        for t in range(28):
            state, reward, done, info = env.step(choose(state), record=record)
            rows.append(info)
        voyage = dict(
            voyage_id=env.data["ids"][v],
            total_cost=sum(r["total_cost"] for r in rows),
            hydrogen_kg=sum(r["hydrogen_kg"] for r in rows),
            refuel_kg=sum(r["refuel_kg"] for r in rows),
            unmet_kwh=sum(r["unmet_kwh"] for r in rows),
            surplus_kwh=sum(r["surplus_kwh"] for r in rows),
            battery_throughput_kwh=sum(DT * (r["charge_kw"] + r["discharge_kw"]) for r in rows),
            terminal_penalty=rows[-1]["terminal_penalty"],
            final_soc=env.energy / BAT_CAP,
            final_hydrogen=env.hydrogen,
            shortage_steps=sum(r["unmet_kwh"] > 1e-7 for r in rows),
            reserve_gap_steps=sum(r["reserve_gap_kw"] > 1e-6 for r in rows),
            reserve_gap_kwh=sum(DT * r["reserve_gap_kw"] for r in rows),
            planned_reserve_penalty=sum(r["reserve_planning_penalty"] for r in rows),
            fc_correction_abs_kwh=sum(DT * abs(r["fc_actual_kw"] - r["fc_plan_kw"]) for r in rows),
        )
        voyages.append(voyage)
        if record:
            trace.extend(rows)
    return pd.DataFrame(voyages), pd.DataFrame(trace)


def train_pretrained_agent(prepared, predictor, method, algorithm, seed, g, dest, episodes=None):
    episodes = EPISODES if episodes is None else episodes
    env = Environment(prepared, predictor, method, Planner())
    agent = Agent(algorithm, seed)
    reference = float(g["reference"])
    agent.initialize_reference(reference)
    if USE_PRETRAIN:
        agent.pretrain(g, dest)
    agent.prefill(g)
    schedule_rng = np.random.default_rng(seed)
    schedule = []
    while len(schedule) < episodes:
        schedule.extend(schedule_rng.permutation(TRAIN).tolist())
    log = []
    diagnostics = []
    best = np.inf
    best_weights = None
    best_episode = 0
    best_stage = "none"

    def evaluate(episode, stage, eligible):
        nonlocal best, best_weights, best_episode, best_stage
        scores, trace = replay(env, range(540, 720), lambda s: agent.action(s)[1], True)
        value = float(scores.total_cost.sum())
        row = dict(
            episode=episode,
            stage=stage,
            validation_cost=value,
            validation_unmet_kwh=float(scores.unmet_kwh.sum()),
            validation_final_soc=float(scores.final_soc.mean()),
            tau_mean=float(trace.tau.mean()),
            tau_lower_fraction=float((trace.tau <= 0.201).mean()),
            tau_upper_fraction=float((trace.tau >= 0.949).mean()),
            policy_updated=eligible,
            actor_updates=agent.actor_updates,
        )
        log.append(row)
        if eligible and value < best:
            best = value
            best_weights = agent.weights()
            best_episode = episode
            best_stage = stage
            checkpoint = agent.training_state()
            checkpoint.update(episode=episode, stage=stage, validation_cost=value)
            torch.save(checkpoint, Path(dest) / "best_checkpoint.pt")
        if episode % 360 == 0:
            print(
                "validation",
                predictor,
                method,
                algorithm,
                seed,
                "episode",
                episode,
                "stage",
                stage,
                "cost",
                round(value, 3),
                flush=True,
            )

    evaluate(
        0,
        "pretrained_Q" if USE_PRETRAIN and algorithm == "DDQN" else "fixed_initialization",
        (USE_PRETRAIN or MATCH_ZERO) and algorithm == "DDQN",
    )
    started = time.perf_counter()
    for episode, v in enumerate(schedule[:episodes], 1):
        state = env.reset(v)
        cost = 0.0
        epsilon = (
            max(0.05, 0.30 * (1 - episode / max(1, episodes))) if algorithm == "DDQN" else 0.10
        )
        for t in range(T):
            action, tau = agent.action(state, epsilon)
            nxt, reward, done, info = env.step(tau)
            agent.push(state, action, reward, nxt, done)
            agent.learn()
            state = nxt
            cost += info["total_cost"]
            if agent.updates % 20 == 0:
                diagnostics.append(dict(episode=episode, **agent.last_diagnostics))
        log.append(
            dict(
                episode=episode,
                stage="training",
                train_voyage=prepared["ids"][v],
                train_actual_cost=cost,
            )
        )
        if episode == 3 or episode % VALIDATION_EVERY == 0 or episode == episodes:
            evaluate(episode, "online_learning", algorithm == "DDQN" or agent.actor_updates > 0)
    if best_weights is None:
        best_weights = agent.weights()
        best_stage = "fixed_initialized_no_actor_update"
        best_episode = 0
        scores, _ = replay(env, range(540, 720), lambda s: agent.action(s)[1])
        best = float(scores.total_cost.sum())
    state = agent.training_state()
    state.update(
        episode=episodes,
        schedule=schedule[:episodes],
        selected_episode=best_episode,
        selected_stage=best_stage,
    )
    torch.save(state, Path(dest) / "last_checkpoint.pt")
    agent.restore(best_weights)
    save_csv(pd.DataFrame(log), Path(dest) / "training.csv")
    save_csv(pd.DataFrame(diagnostics), Path(dest) / "diagnostics.csv")
    dump_json(
        Path(dest) / "selection.json",
        dict(
            selected_episode=best_episode,
            selected_stage=best_stage,
            best_learning_validation_cost=best,
            reference_tau=reference,
            seconds=time.perf_counter() - started,
            test_used_for_selection=False,
            contains_fixed_fallback=False,
        ),
    )
    return agent, best_episode, best_stage, best


def job(outstr, predictor, method, algorithm, seed=0):
    out = Path(outstr)
    task = f"{predictor}_{method}_{algorithm}_{seed}"
    dest = out / "jobs" / task
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "done.json").exists():
        return task
    with (out / "prepared.pkl").open("rb") as f:
        prepared = pickle.load(f)
    planner = Planner()
    env = Environment(prepared, predictor, method, planner)
    started = time.perf_counter()
    if algorithm == "fixed":
        scan = []
        best = (np.inf, None)
        for tau in TAUS:
            scores, _ = replay(env, range(540, 720), lambda s: float(tau))
            cost = float(scores.total_cost.sum())
            scan.append(dict(tau=tau, validation_cost=cost, unmet_kwh=scores.unmet_kwh.sum()))
            if cost < best[0]:
                best = (cost, float(tau))
        save_csv(pd.DataFrame(scan), dest / "fixed_scan.csv")
        reference = best[1]
        choose = lambda s: reference
        selected = 0
        stage = "fixed_baseline"
        best_cost = best[0]
        torch.save(dict(fixed_tau=reference), dest / "policy.pt")
    else:
        g = load_guidance(out, predictor, method)
        agent, selected, stage, best_cost = train_pretrained_agent(
            prepared, predictor, method, algorithm, seed, g, dest
        )
        reference = float(g["reference"])
        choose = lambda s: agent.action(s)[1]
        torch.save(
            dict(
                algorithm=algorithm,
                seed=seed,
                selected_episode=selected,
                selected_stage=stage,
                weights=agent.weights(),
            ),
            dest / "policy.pt",
        )
    results = []
    traces = []
    for role, indices in [("validation", range(540, 720)), ("test", range(720, 900))]:
        scores, trace = replay(env, indices, choose, True)
        for frame in (scores, trace):
            frame["predictor"] = predictor
            frame["method"] = method
            frame["algorithm"] = algorithm
            frame["seed"] = seed
            frame["split"] = role
            frame["selected_stage"] = stage
        scores["selected_episode"] = selected
        results.append(scores)
        traces.append(trace)
    raw = pd.concat(results, ignore_index=True)
    save_csv(raw, dest / "voyage_scores.csv")
    save_csv(pd.concat(traces), dest / "trajectories.csv")
    dump_json(
        dest / "done.json",
        dict(
            task=task,
            seconds=time.perf_counter() - started,
            calls=planner.calls,
            mip_calls=planner.mip_calls,
            mean_solve_seconds=planner.seconds / max(1, planner.calls),
            max_solve_seconds=planner.max_seconds,
            numerical_tolerance_retries=planner.numeric_retries,
            selected_episode=selected,
            selected_stage=stage,
            seed=seed,
            algorithm=algorithm,
            pretraining=USE_PRETRAIN,
        ),
    )
    return task


def audit_trace(trace):
    rows = []
    for keys, g in trace.groupby(["predictor", "method", "algorithm", "seed", "split"]):
        violation = max(
            float(np.maximum(E_MIN - g.energy_after_kwh, 0).max()),
            float(np.maximum(g.energy_after_kwh - E_MAX, 0).max()),
            float(np.maximum(H_MIN - g.hydrogen_after_kg, 0).max()),
            float(np.maximum(g.hydrogen_after_kg - H_CAP, 0).max()),
            float(np.maximum(abs(g.fc_actual_kw - g.fc_previous_kw) - RAMP, 0).max()),
            float(np.maximum(g.charge_kw - BAT_MAX, 0).max()),
            float(np.maximum(g.discharge_kw - BAT_MAX, 0).max()),
            float(
                np.maximum(g.fc_actual_kw - np.array([fc_cap(int(t)) for t in g.block]), 0).max()
            ),
        )
        balance = (
            g.fc_actual_kw
            + g.discharge_kw
            - g.charge_kw
            + g.unmet_kwh / DT
            - g.surplus_kwh / DT
            - g.actual_kw
        )
        er = (
            g.energy_after_kwh
            - g.energy_before_kwh
            - DT * (ETA * g.charge_kw - g.discharge_kw / ETA)
        )
        hr = g.hydrogen_after_kg - g.hydrogen_before_kg + g.hydrogen_kg - g.refuel_kg
        stopmargin = g.hydrogen_after_kg - H_MIN - g.fc_actual_kw.map(stopping_use)
        dock = g.block.map(berth)
        rows.append(
            dict(zip(["predictor", "method", "algorithm", "seed", "split"], keys))
            | dict(
                max_bound_violation=violation,
                max_power_balance_residual=float(abs(balance).max()),
                max_energy_residual=float(abs(er).max()),
                max_hydrogen_residual=float(abs(hr).max()),
                refuel_outside_berth=float(g.loc[~dock, "refuel_kg"].sum()),
                max_refuel_excess_kg=float(np.maximum(g.refuel_kg - REFUEL_MAX, 0).max()),
                fc_while_berthing=float(abs(g.loc[dock, "fc_actual_kw"]).max()),
                max_simultaneous_kw=float(np.minimum(g.charge_kw, g.discharge_kw).max()),
                max_shutdown_reserve_violation_kg=float(np.maximum(-stopmargin, 0).max()),
                max_plan_shortage_upper_violation_kw=float(g.plan_unmet_upper_violation_kw.max()),
                max_plan_shutdown_violation_kg=float(
                    np.maximum(-g.plan_shutdown_margin_kg, 0).max()
                ),
            )
        )
    return pd.DataFrame(rows)


def prepare(y, ids, roles, out):
    """Fit one predictor, calibrate intervals and estimate Beta parameters."""
    started = time.perf_counter()
    initial = float(y[:300, 0].mean())
    name = EXPERIMENT
    epochs = None
    crossing = None
    if name in ("lstm", "bilstm", "qr", "qrlstm"):
        seq, st, yy, meta = dataset(y, range(300), initial)
    if name in ("lstm", "bilstm", "qrlstm"):
        lstm, epochs = fit_lstm(seq, st, yy, meta, out, inner_initial=float(y[:240, 0].mean()))
    if name == "qr":
        flat = np.concatenate([seq.reshape(len(seq), -1), st], axis=1)
        qr = []
        for q in (0.05, 0.50, 0.95):
            model = GradientBoostingRegressor(
                loss="quantile",
                alpha=q,
                n_estimators=160,
                max_depth=2,
                min_samples_leaf=20,
                learning_rate=0.05,
                random_state=FORECAST_SEED,
            )
            model.fit(flat, yy * 160.0)
            qr.append(model)
        dump_pickle(out / "gbqr.pkl", qr)
    sq, ss, truth, mm = dataset(y, range(900), initial)
    truth = truth * 160.0
    hgroups = np.array([horizon_group(j - t + 1) for v, t, j in mm])
    cal = (mm[:, 0] >= 300) & (mm[:, 0] < 420)
    cal_rows = []
    if name == "qrlstm":
        raw = predict_lstm(lstm, sq, ss)
        assert np.isfinite(raw).all() and (np.diff(raw, axis=1) >= 0).all()
        crossing = 0.0
        intervals = {name: (raw[:, 1], raw[:, 0], np.maximum(raw[:, 2], raw[:, 0] + 0.1))}
    elif name == "qr":
        flatall = np.concatenate([sq.reshape(len(sq), -1), ss], axis=1)
        raw = np.stack([model.predict(flatall) for model in qr], axis=1)
        crossing = float(np.mean((raw[:, 0] > raw[:, 1]) | (raw[:, 1] > raw[:, 2])))
        raw = np.maximum(0, np.sort(raw, axis=1))
        intervals = {name: (raw[:, 1], raw[:, 0], np.maximum(raw[:, 2], raw[:, 0] + 0.1))}
    else:
        pred = (
            np.array([y[v, t - 1] if t else initial for v, t, j in mm])
            if name == "persistence"
            else predict_lstm(lstm, sq, ss)
        )
        lo = np.empty(len(mm))
        hi = np.empty(len(mm))
        for g in range(5):
            use = cal & (hgroups == g)
            errors = truth[use] - pred[use]
            target = mm[use, 2]
            counts = np.bincount(target, minlength=T)
            weights = 1.0 / counts[target]
            qlo, qhi = np.quantile(errors, [0.05, 0.95], weights=weights, method="inverted_cdf")
            at = hgroups == g
            lo[at] = np.maximum(0, pred[at] + qlo)
            hi[at] = np.maximum(0, pred[at] + qhi)
            cal_rows.append(
                dict(
                    predictor=name,
                    horizon_group=g,
                    n_rows=int(use.sum()),
                    n_voyages=120,
                    error_q05=float(qlo),
                    error_q95=float(qhi),
                )
            )
        intervals = {name: (pred, lo, np.maximum(hi, lo + 0.1))}
        save_csv(pd.DataFrame(cal_rows), out / "interval_calibration.csv")
    params = {}
    betarows = []
    quality = []
    predrows = []
    reserve_margins = {}
    reserve_rows = []
    betamask = (mm[:, 0] >= 420) & (mm[:, 0] < 540)
    for name, (point, lo, hi) in intervals.items():
        nextmask = cal & (mm[:, 2] == mm[:, 1] + 1)
        residual = truth[nextmask] - hi[nextmask]
        margin = max(0.0, float(np.quantile(residual, RESERVE_QUANTILE, method="higher")))
        reserve_margins[name] = margin
        reserve_rows.append(
            dict(
                predictor=name,
                calibration_voyages="V301-V420",
                n_voyages=120,
                n_rows=int(nextmask.sum()),
                quantile=RESERVE_QUANTILE,
                margin_kw=margin,
                empirical_coverage=float(np.mean(residual <= margin)),
                risk_definition="next_issue_upper_plus_nonnegative_calibration_margin",
            )
        )
        z = (truth - lo) / (hi - lo)
        interior = (z > 0) & (z < 1)
        labels = np.array([phase(j) for v, t, j in mm])
        weight = 1.0 / (mm[:, 2] + 1.0)
        globalp = moment_fit(z[betamask & interior], weight[betamask & interior])
        if globalp is None:
            raise RuntimeError(name + " invalid global Beta moment fit")
        params[name] = {"beta_global": np.tile(globalp, (4, 1)), "beta_phase": np.empty((4, 2))}
        for c in [-1, 0, 1, 2, 3]:
            use = betamask if c == -1 else betamask & (labels == c)
            inside = use & interior
            p = globalp if c == -1 else moment_fit(z[inside], weight[inside])
            fallback = p is None
            if p is None:
                p = globalp
            if c >= 0:
                params[name]["beta_phase"][c] = p
            betarows.append(
                dict(
                    predictor=name,
                    group="global" if c == -1 else PHASE_NAMES[c],
                    alpha=p[0],
                    beta=p[1],
                    n_rows=int(use.sum()),
                    interior_rows=int(inside.sum()),
                    independent_voyages=120,
                    lower_tail=float(np.mean(z[use] <= 0)),
                    upper_tail=float(np.mean(z[use] >= 1)),
                    fallback_global=fallback,
                )
            )
        for role in ("validation", "test"):
            splitmask = np.array([roles[v] == role for v, t, j in mm])
            for metric_range in ("one_step", "all_horizons"):
                for c in [-1]:
                    use = splitmask & (
                        (mm[:, 1] == mm[:, 2]) if metric_range == "one_step" else True
                    )
                    if c >= 0:
                        use &= labels == c
                    err = truth[use] - point[use]
                    a = lo[use]
                    b = hi[use]
                    actual = truth[use]
                    score = b - a + 20 * np.maximum(a - actual, 0) + 20 * np.maximum(actual - b, 0)
                    quality.append(
                        dict(
                            predictor=name,
                            split=role,
                            range=metric_range,
                            phase="all" if c == -1 else PHASE_NAMES[c],
                            n_rows=int(use.sum()),
                            mae_kw=float(np.mean(abs(err))),
                            rmse_kw=float(np.sqrt(np.mean(err**2))),
                            picp=float(np.mean((actual >= a) & (actual <= b))),
                            mean_width_kw=float(np.mean(b - a)),
                            pinaw=float(np.mean(b - a) / 160.0),
                            interval_score=float(np.mean(score)),
                        )
                    )
        for k, (v, t, j) in enumerate(mm):
            predrows.append(
                dict(
                    predictor=name,
                    voyage_id=ids[v],
                    split=roles[v],
                    issue_block=t,
                    target_block=j,
                    horizon=j - t + 1,
                    phase=PHASE_NAMES[phase(j)],
                    point_kw=point[k],
                    lower_kw=lo[k],
                    upper_kw=hi[k],
                    actual_kw=truth[k],
                    z=z[k],
                )
            )
    save_csv(pd.DataFrame(reserve_rows), out / "reserve_calibration.csv")
    save_csv(pd.DataFrame(quality), out / "forecast_metrics.csv")
    save_csv(pd.DataFrame(betarows), out / "beta_parameters.csv")
    save_csv(pd.DataFrame(predrows), out / "forecasts.csv")
    arrays = {}
    for name, (point, lo, hi) in intervals.items():
        a = np.full((900, T, T, 3), np.nan, dtype=np.float64)
        a[mm[:, 0], mm[:, 1], mm[:, 2], :] = np.stack([point, lo, hi], axis=1)
        arrays[name] = a
    prepared = dict(
        y=y,
        ids=ids,
        roles=roles,
        forecasts=arrays,
        params=params,
        initial_forecast=initial,
        reserve_margin_kw=reserve_margins,
    )
    dump_pickle(out / "prepared.pkl", prepared)
    dump_json(
        out / "forecast_info.json",
        dict(
            seed=FORECAST_SEED,
            initial_forecast_kw=initial,
            lstm_selected_epochs=epochs,
            qr_crossing_before_sort=crossing,
            preprocessing_seconds=time.perf_counter() - started,
            fit_voyages="V001-V300",
            error_calibration="V301-V420",
            beta_fit="V421-V540",
            lstm_inner_fit="V001-V240",
            lstm_inner_epoch_selection="V241-V300",
        ),
    )
    return prepared
