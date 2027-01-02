"""Redraw the numerical figures from locally generated summary CSVs."""

from pathlib import Path
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRED = {
    "persistence": "Persistence",
    "lstm": "LSTM",
    "bilstm": "BiLSTM",
    "qr": "GBQR",
    "qrlstm": "QR-LSTM",
}
METHOD = {
    "uniform": "Uniform",
    "beta_global": "Global Beta",
    "beta_phase": "Condition-specific Beta",
}
POLICY = {"fixed": "Fixed", "DDQN": "DDQN", "TD3": "TD3"}
BLUE, ORANGE, GREEN = "#174765", "#bc5026", "#008578"
COLORS = [BLUE, ORANGE, GREEN]
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
    }
)


def panels(r, c, w, h):
    fig, axes = plt.subplots(r, c, figsize=(w, h), squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.grid(axis="y", color="#dce5e8", lw=0.65)
    return fig, axes.ravel()


def forecast(d):
    fig, axes = panels(2, 2, 8.8, 5.4)
    for ax, p in zip(axes, list(PRED)[1:]):
        g = d[d.predictor == p].sort_values("period")
        ax.fill_between(g.period, g.lower_kw, g.upper_kw, color="#bcdeeb", label="90% interval")
        ax.plot(g.period, g.point_kw, "--", color=GREEN, label="Point forecast")
        ax.plot(g.period, g.actual_kw, color=BLUE, label="Actual load")
        peak = g.loc[g.actual_kw.idxmax()]
        ax.scatter(peak.period, peak.actual_kw, color=ORANGE, zorder=4)
        ax.set(
            title=PRED[p],
            xlabel="Period",
            ylabel="Load (kW)",
            xlim=(1, 28),
            xticks=[1, 4, 8, 12, 16, 20, 24, 28],
            ylim=(0, 140),
        )
    axes[0].legend(fontsize=7, loc="upper left", ncol=3)
    return fig


def paired(d):
    fig, axes = panels(1, 2, 11, 3.4)
    for ax, k, title in zip(axes, "ab", ["Beta vs. uniform whitening", "Dynamic vs. fixed policy"]):
        df = d[d.panel == k].copy()
        m = {"uniform": "Uniform", "beta_global": "Global", "beta_phase": "By condition"}
        columns = (
            [(a, b) for b in POLICY for a in list(m)[1:]]
            if k == "a"
            else [(a, b) for a in m for b in list(POLICY)[1:]]
        )
        matrix = df.set_index(["predictor", "method", "algorithm"]).cheaper_voyages
        z = np.array([[matrix.loc[(p, a, b)] for a, b in columns] for p in PRED])
        ax.grid(False)
        ax.imshow(z, cmap="RdBu", vmin=0, vmax=180, aspect="auto")
        ax.set(title=title, xticks=range(6), yticks=range(5), yticklabels=list(PRED.values()))
        ax.set_xticklabels(
            [f"{POLICY[b]}\n{m[a]}" if k == "a" else f"{m[a]}\n{POLICY[b]}" for a, b in columns],
            fontsize=7,
        )
        for (i, j), value in np.ndenumerate(z):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if abs(value - 90) > 53 else "#102433",
            )
    return fig


def curves(d, bias=False):
    names = POLICY if bias else METHOD
    x, key = ("bias_pct", "algorithm") if bias else ("tau", "method")
    fields = (
        [("total_cost", "Mean cost per voyage (CNY)")]
        if bias
        else [
            ("ref_kw", "First-step predicted load (kW)"),
            ("objective", "Mean objective (CNY)"),
            ("total_cost", "Total cost (10⁴ CNY)"),
        ]
    )
    fig, axes = panels(1, len(fields), 6.4 if bias else 11, 3.6)
    for ax, (field, label) in zip(axes, fields):
        for (k, name), style in zip(names.items(), ["o-", "s--", "^-."]):
            sub = d[d[key] == k].sort_values(x)
            scale = 10000 if field == "total_cost" and not bias else 1
            ax.plot(sub[x], sub[field] / scale, style, label=name)
        ax.set(xlabel="Forecast bias (%)" if bias else "Whitening quantile level", ylabel=label)
        if bias:
            ax.set_xticks([-20, -10, 0, 10, 20])
    axes[0].legend(fontsize=8)
    return fig


def examples(d):
    fig, axes = panels(2, 2, 9, 5.8)
    for ax, f, label in zip(
        axes[:2],
        ["soc_after", "hydrogen_after_kg"],
        ["End-of-period SOC (%)", "Hydrogen inventory (kg)"],
    ):
        for a in ["fixed", "DDQN"]:
            g = d[(d.voyage_id == "V853") & (d.algorithm == a)].groupby("period")[f].mean()
            ax.plot(g.index, g * (100 if f == "soc_after" else 1), label=POLICY[a])
        ax.axvspan(12.5, 16.5, color=GREEN, alpha=0.12)
        ax.set(title="V853", ylabel=label, xlabel="Period", xlim=(1, 28))
    axes[0].legend()
    peak = d[(d.voyage_id == "V723") & (d.period == 20)].actual_kw.iloc[0]
    for ax, f, period, label in zip(
        axes[2:],
        ["fc_actual_kw", "shortfall_kw"],
        [19, 20],
        ["Fuel cell output (kW)", "Power shortfall (kW)"],
    ):
        for i, (m, name) in enumerate(METHOD.items()):
            g = d[(d.voyage_id == "V723") & (d.period == period) & (d.method == m)]
            ax.scatter(
                g.seed + (i - 1) * 0.2,
                g[f],
                marker=["o", "s", "^"][i],
                label=name,
                color=COLORS[i],
                s=18,
            )
        ax.set(
            title=f"V723, period {period}",
            xlabel="Training seed",
            ylabel=label,
            xticks=range(42, 52),
        )
    axes[2].axhline(peak - 40 - 20, color="0.3", ls="--", lw=1)
    axes[3].legend(fontsize=7)
    return fig


def training(d):
    fig, axes = panels(2, 2, 9, 5.8)
    for i, (a, m) in enumerate((a, m) for a in ["DDQN", "TD3"] for m in list(METHOD)[1:]):
        ax = axes[i]
        g = d[(d.algorithm == a) & (d.method == m)]
        for _, run in g.groupby("seed"):
            ax.plot(run.episode, run.validation_mean_cny, color="#bbdbe7", lw=0.8)
        mu = g.groupby("episode").validation_mean_cny.mean()
        ax.plot(mu.index, mu, color=BLUE, label="Mean across seeds")
        ax.axhline(g.fixed_mean_cny.iloc[0], ls="--", color=ORANGE, label="Fixed policy")
        ax.set(title=f"{a}, {METHOD[m]}", xlabel="Episode", ylabel="Validation cost (CNY/voyage)")
    axes[0].legend(fontsize=7)
    return fig


def ablation(d):
    fig, axes = panels(1, 2, 9.6, 3.6)
    labels = {
        "no_pretrain": "No pretraining",
        "no_energy": "Mask energy",
        "no_time": "Mask voyage progress",
        "neither": "Mask both",
    }
    for ax, m in zip(axes, list(METHOD)[1:]):
        ax.axvline(0, color="0.5", lw=0.9)
        for a, dy, fmt in [("DDQN", -0.12, "o"), ("TD3", 0.12, "s")]:
            g = d[(d.method == m) & (d.algorithm == a)].set_index("variant").loc[list(labels)]
            ax.errorbar(
                g.delta_cny,
                np.arange(4) + dy,
                xerr=[g.delta_cny - g.lower95, g.upper95 - g.delta_cny],
                fmt=fmt,
                label=a,
                capsize=3,
            )
        ax.set(
            title=METHOD[m],
            xlabel="Cost change (CNY/voyage)",
            yticks=range(4),
            yticklabels=list(labels.values()),
            ylim=(3.6, -0.6),
        )
    axes[0].legend(fontsize=7)
    return fig


def main(root):
    dest = root / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    for n, draw in enumerate(
        [forecast, paired, curves, examples, training, ablation, lambda d: curves(d, True)], 4
    ):
        suffix = "_by_seed" if n in [7, 8] else ""
        src = root / "summary" / f"figure_{n}{suffix}.csv"
        if not src.is_file():
            raise SystemExit(f"Missing {src}. Run the numerical summaries first.")
        fig = draw(pd.read_csv(src))
        fig.savefig(dest / f"Figure_{n}.pdf", bbox_inches="tight")
        plt.close(fig)
    print(f"Figures written to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs"
    )
    main(parser.parse_args().output / "paper")
