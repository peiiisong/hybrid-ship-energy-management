"""Validate or regenerate the public 15-minute inputs without training models."""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import hashlib
import argparse

STEP_MINUTES, DT = 15, 0.25
LEG_MINUTES, BERTH_MINUTES, WARMUP_MINUTES = 180, 60, 60
LEG_DISTANCE_NM = 18.0
LOAD_SCALE = 0.20
REFUEL_RATE_KG_PER_H = 24.0
CONNECT_MINUTES, DISCONNECT_MINUTES = 0, 0
MODES = ("stationary", "station_keeping", "manoeuvring", "transit")


def ar_series(rng, length, sigma, rho):
    """Draw a stationary AR(1) sequence."""
    out = np.zeros(length)
    if not length:
        return out
    out[0] = rng.normal(0.0, sigma)
    for i in range(1, length):
        out[i] = rho * out[i - 1] + rng.normal(0.0, sigma * np.sqrt(1 - rho**2))
    return out


def make_leg(rng):
    """Generate a speed profile with fixed distance and duration."""
    hold = int(rng.choice([0, 0, 0, 5, 10]))
    depart = np.linspace(0.5, 7.5, 45)
    approach = depart[::-1]
    n_cruise = LEG_MINUTES - len(depart) - len(approach) - hold
    shape = np.clip(1.0 + ar_series(rng, n_cruise, 0.02, 0.92), 0.94, 1.06)
    cruise_distance = LEG_DISTANCE_NM * 60 - depart.sum() - approach.sum()
    cruise = shape * (cruise_distance / shape.sum())
    speed = np.concatenate([depart, cruise, approach, np.zeros(hold)])
    modes = (
        list(np.repeat("manoeuvring", 45))
        + list(np.repeat("transit", n_cruise))
        + list(np.repeat("manoeuvring", 45))
        + list(np.repeat("station_keeping", hold))
    )
    if not np.isclose(speed.sum() / 60, LEG_DISTANCE_NM, atol=1e-9):
        raise RuntimeError("Inconsistent sailing distance")
    if speed.max() > 11.6 or speed[len(depart) : len(depart) + n_cruise].min() < 6.5:
        raise RuntimeError("Speed outside design range")
    return speed, np.array(modes), hold


def make_voyage(cal, seed):
    berth_minutes = BERTH_MINUTES
    """Simulate a synthetic route with independent phase-specific noise streams."""
    rng = np.random.default_rng(seed)
    v1, m1, _ = make_leg(rng)
    v2, m2, _ = make_leg(rng)
    speed = np.concatenate([np.zeros(WARMUP_MINUTES), v1, np.zeros(berth_minutes), v2])
    mode = np.concatenate(
        [np.repeat("stationary", WARMUP_MINUTES), m1, np.repeat("stationary", berth_minutes), m2]
    )
    phase = np.concatenate(
        [
            np.repeat("warmup_A", WARMUP_MINUTES),
            np.repeat("sail_A_B", LEG_MINUTES),
            np.repeat("berth_B", berth_minutes),
            np.repeat("sail_B_C", LEG_MINUTES),
        ]
    )
    weather = float(rng.uniform(0.92, 1.08))
    hotel_factor = float(rng.uniform(0.92, 1.08))

    environment = np.ones(len(speed))
    noise = np.zeros(len(speed))
    for phase_number, phase_label in enumerate(["warmup_A", "sail_A_B", "berth_B", "sail_B_C"]):
        positions = np.flatnonzero(phase == phase_label)
        environmental_rng = np.random.default_rng(np.random.SeedSequence([seed, 217, phase_number]))
        noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 811, phase_number]))
        environment[positions] = np.clip(
            1 + ar_series(environmental_rng, len(positions), 0.025, 0.97), 0.92, 1.08
        )
        local_mode = mode[positions]
        for lo in np.flatnonzero(np.r_[True, local_mode[1:] != local_mode[:-1]]):
            hi_candidates = np.flatnonzero(local_mode[lo:] != local_mode[lo])
            hi = lo + int(hi_candidates[0]) if len(hi_candidates) else len(local_mode)
            st = cal["modes"][local_mode[lo]]
            block = ar_series(noise_rng, hi - lo, st["sigma_kw"], st["rho"])
            noise[positions[lo:hi]] = st["bias_kw"] + np.clip(
                block, st["noise_low_kw"], st["noise_high_kw"]
            )
    base = (
        cal["hotel_proxy_kw"] * hotel_factor
        + cal["cubic_kw_per_kn3"] * speed**3 * weather * environment
    )
    hotel = cal["hotel_proxy_kw"] * hotel_factor
    sail = np.isin(phase, ["sail_A_B", "sail_B_C"])
    equivalent = np.where(sail, np.maximum(hotel, base + noise), np.maximum(0.0, base + noise))
    return equivalent[WARMUP_MINUTES:].reshape(28, STEP_MINUTES).mean(axis=1)


def fit_reference(path):
    """Optional re-fit from a local copy of the Gunnerus power/energy data."""
    d = pd.read_csv(path)
    d["t"] = pd.to_datetime(d.time_utc, utc=True)
    d = (
        d.loc[
            (d.t >= pd.Timestamp("2023-10-30", tz="UTC"))
            & (d.t < pd.Timestamp("2023-11-02", tz="UTC"))
        ]
        .sort_values("t")
        .reset_index(drop=True)
    )
    if len(d) != 4320 or d.t.nunique() != 4320:
        raise ValueError("Expected three complete days of one-minute timestamps.")
    d["p"] = pd.to_numeric(d.load_total_kw, errors="coerce") * LOAD_SCALE
    valid = d.p.notna() & d.sog_kn.notna() & d["mode"].isin(MODES)
    idle = (
        valid
        & d["mode"].eq("stationary")
        & d.sog_kn.lt(0.1)
        & d.azi_port_rpmfeedback.abs().lt(1)
        & d.azi_stbd_rpmfeedback.abs().lt(1)
    )
    hotel = float(d.loc[idle, "p"].median())
    cruise = d.loc[valid & d["mode"].eq("transit") & d.sog_kn.ge(8)].copy()
    cubic = float(np.median((cruise.p - hotel) / cruise.sog_kn.pow(3)))
    d["residual"] = d.p - hotel - cubic * d.sog_kn.pow(3)
    stats = {}
    for mode in MODES:
        raw = d.loc[valid & d["mode"].eq(mode), "residual"]
        bias = float(raw.median()) if mode != "transit" else 0.0
        centered = raw - bias
        low, high = centered.quantile([0.05, 0.95]).tolist()
        winsor = centered.clip(low, high)
        sigma = float(winsor.std(ddof=0))
        selected = valid & d["mode"].eq(mode)
        adjacent = (
            selected & selected.shift(1, fill_value=False) & d.t.diff().eq(pd.Timedelta(minutes=1))
        )
        x = d.residual.shift(1).loc[adjacent] - bias
        y = d.residual.loc[adjacent] - bias
        rho_raw = float(x.corr(y)) if len(x) > 3 else 0.0
        if not np.isfinite(rho_raw):
            rho_raw = 0.0
        stats[mode] = dict(
            n=int(len(raw)),
            bias_kw=bias,
            sigma_kw=sigma,
            rho_raw=rho_raw,
            rho=float(np.clip(rho_raw, 0.0, 0.95)),
            noise_low_kw=float(low),
            noise_high_kw=float(high),
        )
    return dict(
        hotel_proxy_kw=hotel,
        cubic_kw_per_kn3=cubic,
        modes=stats,
        source_start=str(d.t.min()),
        source_end=str(d.t.max()),
        valid_reference_minutes=int(valid.sum()),
        transit_minutes=len(cruise),
    )


DATA = Path(__file__).resolve().parents[1] / "data"


def fingerprint(values):
    return hashlib.sha256(np.round(values, 6).astype("<f8").tobytes()).hexdigest()


def verify(rebuild=False, reference=None, output=None):
    """Check the split, berth window and every voyage against the recorded manifest."""
    conf = json.loads((DATA / "calibration.json").read_text(encoding="utf-8-sig"))
    if reference:
        fitted = fit_reference(reference)

        def compare(actual, expected):
            for key, x in actual.items():
                if isinstance(x, dict):
                    compare(x, expected[key])
                elif isinstance(x, str):
                    if x != expected[key]:
                        raise ValueError(f"Calibration mismatch: {key}")
                else:
                    np.testing.assert_allclose(x, expected[key], rtol=1e-8, atol=1e-9, err_msg=key)

        compare(fitted, conf)
        conf = fitted
        print("Reference calibration matches the supplied parameters.")
    manifest = pd.read_csv(DATA / "voyage_manifest.csv")
    data = pd.read_csv(DATA / "voyages.csv", float_precision="round_trip")
    ids = [f"V{i:03}" for i in range(1, 901)]
    split = ["train"] * 540 + ["validation"] * 180 + ["test"] * 180
    subset = ["fit"] * 300 + ["calibration"] * 120 + ["beta"] * 120 + split[540:]
    if (
        manifest.voyage_id.tolist() != ids
        or manifest.split.tolist() != split
        or manifest.subset.tolist() != subset
        or manifest.seed.nunique() != 900
        or manifest.sha256.nunique() != 900
    ):
        raise ValueError("Unexpected manifest or duplicate simulation")
    np.testing.assert_array_equal(data.voyage_id, np.repeat(ids, 28))
    np.testing.assert_array_equal(data.policy_split, np.repeat(split, 28))
    np.testing.assert_array_equal(data.block, np.tile(np.arange(28), 900))
    berth = data.block.between(12, 15)
    for name in ("fc_must_off", "berth_planned"):
        np.testing.assert_array_equal(data[name], berth)
    np.testing.assert_array_equal(data.refuel_max_kg, berth.astype(int) * 6)
    y = data.equivalent_actual_kw.to_numpy().reshape(900, 28)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid power demand")
    for row, profile in zip(manifest.itertuples(), y, strict=True):
        if fingerprint(profile) != row.sha256:
            raise ValueError(f"Invalid fingerprint: {row.voyage_id}")
    print("Verified 900 voyages, 25,200 periods and all input fingerprints.")
    if rebuild or output:
        regen = np.stack([make_voyage(conf, int(seed)) for seed in manifest.seed])
        np.testing.assert_allclose(regen, y, atol=1e-6, rtol=0)
        for row, profile in zip(manifest.itertuples(), regen, strict=True):
            if fingerprint(profile) != row.sha256:
                raise ValueError(f"Regeneration mismatch: {row.voyage_id}")
        print(
            f"All profiles reproduced. Maximum absolute difference: {np.max(abs(regen - y)):.3g} kW"
        )
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            data.assign(equivalent_actual_kw=regen.ravel()).to_csv(output, index=False, mode="x")
            print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="Recreate loads from the manifest and calibration"
    )
    parser.add_argument(
        "--reference", type=Path, help="Optional local Gunnerus power_1min.csv.gz or CSV"
    )
    parser.add_argument("--output", type=Path, help="Write regenerated 15-minute data to a new CSV")
    args = parser.parse_args()
    verify(args.rebuild, args.reference, args.output)
