"""Plot an unpacked, verified set of MX-5 study summaries."""

import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

if __package__:
    from . import check_results
else:
    import check_results


_INK = "#172c3e"
_MUTED = "#526679"
_TEAL = "#00796a"
_BLUE = "#375ea4"
_ALERT = "#aa3c26"
_GRID = "#dce4eb"


def _axis(ax, title, labels):
    ax.set_title(title, color=_INK, fontsize=13, loc="left", weight="bold",
                 pad=16)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.grid(axis="x", color=_GRID)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED, length=0, pad=6)
    ax.spines[:].set_visible(False)


def _forces(ax, data):
    _axis(ax, "Peak force-component error (N)",
          ["16 regular cases", "2 spin starts", "Sharp split", "Fixed lap"])
    stress = data["stress"]["scenarios"]
    groups = [data["convergence"]["scenarios"].values(),
              [stress["spin_forward"], stress["spin_reverse"]],
              [stress["split_step"]], [data["lapcheck"]["fixed_commands"]]]
    ax.set_xscale("log")
    ax.set_xlim(0.07, 1400)
    ax.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.axvline(25, ls="--", color=_ALERT, lw=1)
    ax.text(25, 3.56, " 25 N", fontsize=9, color=_ALERT, va="bottom")
    for k, color, offset in ((2, _BLUE, -.16), (3, _TEAL, .16)):
        for i, cases in enumerate(groups):
            rows = [c["candidates"][f"scalar{k}"] for c in cases]
            value = max(r["against_fine"]["errors"]["force_n"] for r in rows)
            failed = not all(r["admitted"] for r in rows)
            y = i + offset
            ax.plot(value, y, marker="X" if failed else "o", ms=8, color=color)
            suffix = "  ABS" if failed and value < 25 else ""
            ax.annotate(f"{value:.3g}{suffix}", (value, y), xytext=(8, 0),
                        textcoords="offset points", va="center", color=color)


def _ratios(ax, timing):
    _axis(ax, "Free-running time ratio: dense / Schur",
          ["Explicit, 2 steps", "Scalar, 2 steps",
           "Explicit, 3 steps", "Scalar, 3 steps"])
    ax.axvline(1.10, ls="--", lw=1, color=_ALERT)
    ax.axvline(1, color=_MUTED, lw=1)
    right = 1.1
    for name, color, dy in (("sine", _BLUE, -.16),
                            ("sine_repeat", _TEAL, .16)):
        rows = timing[name]["dense_over_schur"]
        for i, model in enumerate(("explicit2", "scalar2", "explicit3",
                                   "scalar3")):
            row = rows[model]
            lo, hi = row["ci95"]
            y = i + dy
            ax.plot([lo, hi], [y, y], color=color, lw=2)
            ax.plot(row["median"], y, "o", color=color, ms=6)
            ax.annotate(f"{row['median']:.3f}", (hi, y), xytext=(8, 0),
                        textcoords="offset points", va="center", color=color)
            right = max(right, hi)
    left = min(ax.get_xlim()[0], 0.97)
    ax.set_xlim(left, right + .22 * (right - left))


def _table(ax, timing):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    rows = [(label, timing[k]["configurations"]["scalar3_schur"])
            for label, k in (("Sine, first *", "sine"),
                             ("Sine, repeat", "sine_repeat"),
                             ("Hill hold", "parking"), ("Turn", "turn"))]
    rows.append(("Replay, 22 windows", timing["stream"]["all"]["scalar3"]))
    rows.append(("Circuit, first", timing["endurance"]["continuous"]))
    rows.append(("Circuit, repeat", timing["endurance_repeat"]["continuous"]))
    columns = [0.015, .249, .353, .484, .63, .754, .885, .981]
    headers = ("Workload", "Pooled", "Slowest", "P99 (ms)", "Late / total",
               "Peak lag (ms)", "End lag (ms)", "Screen")

    def line(y, cells, colors, weight):
        for i, text in enumerate(cells):
            ax.text(columns[i], y, text, color=colors[i], weight=weight,
                    size=10, ha="right" if i else "left", va="center")

    height = 1 / (len(rows) + 1)
    ax.axhspan(1 - height, 1, color=_INK)
    line(1 - height / 2, headers, ["white"] * len(headers), "bold")
    for i, (name, row) in enumerate(rows):
        y = 1 - (i + 1.5) * height
        if i % 2 == 0:
            ax.axhspan(y - height / 2, y + height / 2, color="#eff4f8")
        speed = row["free"]["throughput"]
        paced = row["paced"]
        late = paced["deadline_misses"]["count"]
        total = row["runs"] * row["frames"]
        backlog = paced["backlog_ms"]
        p99 = paced["command_release_to_first_state_ms"]["p99"]
        cells = [name, f"{speed['pooled']:.2f}x", f"{speed['min']:.2f}x",
                 f"{p99:.3f}", f"{late:,} / {total:,}",
                 f"{backlog['worst_peak']:.3f}",
                 f"{backlog['worst_final']:.3f}",
                 "pass" if row["passed"] else "fail"]
        colors = [_INK] * len(headers)
        colors[4] = _ALERT if late else _TEAL
        colors[-1] = _TEAL if row["passed"] else _ALERT
        line(y, cells, colors, "normal")


def plot(root, output):
    data = check_results.verify(root)
    timing = data["timing"]
    fig = Figure(figsize=(15, 10.4))
    FigureCanvasAgg(fig)

    def note(x, y, text, size=10, color=_MUTED, weight="normal"):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight)

    note(.046, .945, "MX-5   /   Dry asphalt, one simulated car", 21, _INK,
         "bold")
    note(.046, .91, "3 ms publication period   |   Synthetic chassis   |   "
         "Release build, Ryzen 9 5950X, CPU 6   |   No physical devices", 12)
    _forces(fig.add_axes([.145, .574, .306, .245]), data)
    _ratios(fig.add_axes([.635, .574, .307, .245]), timing)
    note(.046, .515, "2 x 1.5 ms", 11, _BLUE, "bold")
    note(.15, .515, "3 x 1 ms", 11, _TEAL, "bold")
    note(.245, .515, "X = failed numerical check", 10)
    note(.046, .488, "Scalar vs explicit 0.125 ms. The fixed lap fails "
         "only on ABS mode at 1.5 ms.")
    note(.536, .515, "First *", 11, _BLUE, "bold")
    note(.614, .515, "Repeat", 11, _TEAL, "bold")
    note(.697, .515, "Median and paired 95% interval, 12 rounds")
    note(.536, .488, "Values above 1 favor Schur. The gain criterion needs "
         "a lower bound above 1.10.")
    note(.046, .426, "Scalar, three 1 ms steps, Schur solve", 14, _INK, "bold")
    _table(fig.add_axes([.046, .165, .91, .238]), timing)
    note(.046, .139, "Screen: slowest free run >= 1.25x real time, peak "
         "backlog <= 8.33 ms, final <= 3 ms. On-time completion requires "
         "zero late finishes.")
    note(.046, .114, "P99: command release to first computed state. "
         "The circuit uses normal GC. * One metadata check may have "
         "interfered with the first sine block.")
    strict = [timing[k] for k in ("endurance", "endurance_repeat")]
    steps = " / ".join(f"{s['strict_on_time']:,}" for s in strict)
    reasons = " / ".join(s["mock"]["stop"]["reason"] for s in strict)
    yaw = data["regression"]["all"]["yaw_rms_dps"]
    note(.046, .085, f"Strict mock loop (first / repeat): {steps} "
         f"on-time steps. Exit: {reasons}. Each continuous circuit run "
         "covers 300 simulated seconds.", 10, _INK)
    note(.046, .053, "Frozen 22-window yaw RMS (deg/s): "
         f"brush {yaw['brush']:.3f}, MF {yaw['mf']:.3f}, "
         f"lag model {yaw['lag']:.3f}.", 11, _INK, "bold")
    note(.046, .025, "Numerical agreement does not establish vehicle "
         "accuracy. These software measurements exclude display and "
         "hardware latency.")
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    plot(**vars(parser.parse_args()))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
