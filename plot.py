"""Render the gallery from archived traces; no plant or optimiser required."""

from verify import root, rows, summary
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.colors import LinearSegmentedColormap
import json

out = root / "figures"
out.mkdir(exist_ok=True)
navy = "#142f4b"
blue = "#1659b0"
teal = "#007e72"
orange = "#ce5622"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3cfdb",
        "axes.labelcolor": navy,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "font.family": "DejaVu Sans",
    }
)


def trace(s, m, c, k):
    return np.array(
        [float(a[k]) for a in rows(root / "data" / s / "traces" / m / (c + ".csv"))]
    )


def panel(title, sub, n=1):
    f, ax = plt.subplots(n, 1, figsize=(10, 3.9 if n == 1 else 5.5), squeeze=False)
    f.subplots_adjust(
        left=0.10, right=0.97, bottom=0.145, top=0.76 if n == 1 else 0.81, hspace=0.28
    )
    f.text(0.06, 0.91, title, weight="bold", fontsize=16)
    f.text(0.06, 0.84 if n == 1 else 0.855, sub, fontsize=10, color="#48617a")
    for a in ax[:, 0]:
        a.grid(axis="y", color="#e1e8ee")
        a.set_axisbelow(True)
    return f, ax[:, 0]


def save(f, name):
    f.savefig(out / (name + ".png"), dpi=155)
    plt.close(f)


def compare(s, c, names, labels, title, name, fields, animate=False):
    f, axes = panel(title, c + "    /    300 model steps", len(fields))
    x = np.arange(1, 301)
    lines = []
    for a, (k, lab) in zip(axes, fields):
        if k == "true_y":
            a.step(
                x,
                trace(s, names[0], c, "reference"),
                where="post",
                ls="--",
                color=navy,
                lw=1.25,
                label="Target",
            )
        if k == "delta_R":
            for v in (-0.1, 0.1):
                a.axhline(v, ls="--", lw=1, color=navy)
        for m, label, color in zip(names, labels, [orange, blue, teal]):
            y = trace(s, m, c, k)
            (line,) = a.plot(x, y, color=color, lw=1.55, label=label)
            lines.append((line, y))
        a.set(xlim=(1, 300), ylabel=lab)
        a.set_ylim(a.get_ylim())
    axes[0].legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.01),
        frameon=False,
        ncol=4,
        fontsize=9,
        borderaxespad=0,
    )
    axes[-1].set_xlabel("Model step")
    f.savefig(out / (name + ".png"), dpi=155)
    if animate:
        clock = f.text(0.93, 0.92, "", ha="right", color=teal, weight="bold")
        with PillowWriter(fps=10).saving(
            f, str(out / "response.gif"), dpi=90
        ) as writer:
            for j in list(range(5, 301, 5)) + [300] * 6:
                for line, y in lines:
                    line.set_data(x[:j], y[:j])
                clock.set_text(f"{j:03} / 300")
                writer.grab_frame()
    plt.close(f)


def heat(s):
    table = rows(root / "data" / s / "metrics.csv")
    cases = [
        c["name"]
        for c in json.loads((root / "configs" / s / "protocol.json").read_text())[
            "test"
        ]
    ]
    methods = list(dict.fromkeys(a["method"] for a in table))
    f, ax = plt.subplots(1, 2, figsize=(12, 5))
    f.subplots_adjust(left=0.17, right=0.98, top=0.76, bottom=0.26, wspace=0.10)
    f.text(
        0.05, 0.90, "Per-case results    /    " + s.upper(), fontsize=16, weight="bold"
    )
    f.text(
        0.05,
        0.83,
        (
            "Darker cells indicate higher values within each metric.  * Extra state and parameter information."
            if s == "nmpc"
            else "Darker cells indicate higher values within each metric.  Lower is better."
        ),
    )
    for i, (a, k) in enumerate(zip(ax, ["iae", "tv"])):
        mat = np.array(
            [
                [
                    float(
                        next(
                            t[k]
                            for t in table
                            if t["method"] == m and t["scenario"] == c
                        )
                    )
                    for c in cases
                ]
                for m in methods
            ]
        )
        a.imshow(
            mat,
            aspect="auto",
            cmap=LinearSegmentedColormap.from_list("ink", ["#eff8f6", "#04766c"]),
        )
        a.set_title(k.upper(), weight="bold")
        a.set_xticks(
            range(len(cases)),
            [c[5:] for c in cases],
            rotation=34,
            ha="right",
            fontsize=9,
        )
        a.set_yticks(
            range(len(methods)),
            [
                (
                    m.replace(
                        "NMPC_matched_state_reference", "Matched state *"
                    ).replace("NMPC_nominal_output", "Nominal NMPC")
                    if i == 0
                    else ""
                )
                for m in methods
            ],
        )
        for (j, l), v in np.ndenumerate(mat):
            a.text(
                l,
                j,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v > (mat.min() + mat.max()) / 2 else navy,
                fontsize=9,
            )
    save(f, s + "_matrix")


if __name__ == "__main__":
    list(summary())
    pid = "PID_tracking"
    mpc = "NMPC_nominal_output"
    output = ("true_y", "Top composition")
    move = ("delta_R", "Change in R")
    compare(
        "qp",
        "test_drift_up",
        ["FFDL_no_history", "FFDL_QP"],
        ["History removed", "Full predictor"],
        "Output history under parameter drift",
        "history",
        [output, ("R", "Reflux ratio R")],
        True,
    )
    compare(
        "qp",
        "test_nominal_159",
        ["FFDL_clip", "FFDL_QP"],
        ["Clip after solve", "Constrained QP"],
        "Planned constraints and executed moves",
        "actuator",
        [("R", "Reflux ratio R"), move],
    )
    for c, n, t in [
        ("test_noise_stress_1655", "noise", "High measurement noise"),
        ("test_drift_down", "drift", "Downward parameter drift"),
    ]:
        compare(
            "nmpc",
            c,
            [pid, mpc, "PID_smooth"],
            ["Tracking PID", "Nominal NMPC", "Smooth PID"],
            t,
            n,
            [output, move],
        )
    for s in ["qp", "nmpc"]:
        heat(s)
    times = np.array(
        [
            float(a["controller_seconds"]) * 1000
            for file in (root / "data/nmpc/traces" / mpc).glob("*.csv")
            for a in rows(file)
        ]
    )
    f, (a,) = panel(
        "Control computation time",
        "Nominal NMPC    /    2,400 steps    /    act + update, excluding plant integration",
    )
    a.hist(times, bins=45, color=blue, rwidth=0.93)
    for v, col, label in [
        (np.median(times), teal, "Median"),
        (np.percentile(times, 95, method="weibull"), orange, "P95"),
        (times.max(), navy, "Max"),
    ]:
        a.axvline(v, color=col, lw=1.8, ls="--", label=f"{label}   {v:.1f} ms")
    a.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.91, 1))
    a.set(xlabel="Wall time (ms)", ylabel="Steps")
    save(f, "timing")
    table = rows(root / "data/nmpc/metrics.csv")
    cases = [
        c["name"]
        for c in json.loads((root / "configs/nmpc/protocol.json").read_text())["test"]
    ]
    f, (a,) = panel(
        "Where does NMPC reduce actuator movement?",
        "Difference in TV    /    nominal NMPC minus tracking PID    /    lower favors NMPC",
    )
    d = {(t["method"], t["scenario"]): float(t["tv"]) for t in table}
    vals = [d[mpc, c] - d[pid, c] for c in cases]
    bars = a.bar(
        range(8), vals, color=[teal if v < 0 else orange for v in vals], width=0.64
    )
    a.axhline(0, color=navy, lw=0.9)
    a.bar_label(bars, fmt="%+.2f", padding=3)
    a.set_xticks(
        range(8),
        [
            "Low",
            "Nominal A",
            "Nominal B",
            "High",
            "Drift up",
            "Drift down",
            "Noise",
            "High noise",
        ],
    )
    a.set(ylabel="TV difference", ylim=(-10.4, 4.6))
    save(f, "difference")
