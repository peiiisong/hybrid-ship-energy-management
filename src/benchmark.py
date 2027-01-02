"""Compare LP-first and direct MILP dispatch from the same 5,040 states."""

import os
from . import experiments as ex
from . import engine as e
import pandas as pd


def benchmark(root):
    ex.configure("qr", "base", False)
    p = "qr"
    m = "beta_global"
    out = root / "timing.csv"
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        a = pd.read_csv(out)
        assert len(a) == 5040 and (a.hybrid_obj - a.direct_obj).abs().max() < 1.0e-4
        return
    cache = root / "qr"
    data = pd.read_pickle(cache / "prepared.pkl")
    tr = pd.read_pickle(cache / "base/jobs/qr_beta_global_fixed_0/replay.pkl")[2]
    base = e.Planner()
    direct = e.Planner()
    direct.direct_milp = True
    env = e.Environment(data, p, m, base)
    rows = []
    assert len(tr) == 5040 and tr.voyage_id.nunique() == 180
    for i, r in enumerate(tr.itertuples()):
        z = {}
        for name, planner in [("hybrid", base), ("direct", direct)][:: 1 if i % 2 == 0 else -1]:
            env.reset(data["ids"].index(r.voyage_id))
            env.planner = planner
            env.t = r.block
            env.previous = r.fc_previous_kw
            env.energy = r.energy_before_kwh
            env.hydrogen = r.hydrogen_before_kg
            info = env.step(r.tau, True)[3]
            z[name + "_ms"] = info["solve_seconds"] * 1000
            z[name + "_obj"] = info["plan_objective"]
            assert abs(info["plan_objective"] - r.plan_objective) < 1e-4
            if name == "direct":
                assert info["mip_used"] == 1
        rows.append(dict(voyage_id=r.voyage_id, block=r.block, **z))
        if (i + 1) % 1008 == 0:
            print("timing", i + 1, "/ 5040", flush=True)
    df = pd.DataFrame(rows)
    diff = (df.hybrid_obj - df.direct_obj).abs().max()
    print("max objective difference", diff, df[["hybrid_ms", "direct_ms"]].mean())
    assert diff < 1.0e-4
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, out)
