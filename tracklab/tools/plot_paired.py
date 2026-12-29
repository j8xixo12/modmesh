"""Render the lap-weighted suspension contrasts from a checked aggregate."""

import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

if __package__:
    from . import check_paired
else:
    import check_paired


_INK = "#172c3e"
_MUTED = "#526679"
_SETTINGS = (("rear_bar", "Rear bar +25%", "#00796a"),
             ("front_spring", "Front springs +20%", "#375ea4"))
_ROWS = (
    ("Front peak travel", "mm", "front_peak_travel_mm", 2),
    ("Rear peak travel", "mm", "rear_peak_travel_mm", 2),
    ("Roll change, RMS", "deg", "roll_rms_deg", 3),
    ("Pitch change, RMS", "deg", "pitch_rms_deg", 3),
    ("Yaw rate, RMS", "deg/s", "yaw_rms_dps", 3),
    ("Minimum wheel load", "N", "minimum_load_n", 2),
    ("Exit speed", "m/s", "exit_speed_m_s", 3),
)


def _bars(ax, title, groups, bound):
    ax.set_title(title, fontsize=14, loc="left", weight="bold", color=_INK,
                 pad=15)
    ax.set_yticks([0, 1], [name for name, _ in groups])
    ax.set_ylim(1.48, -.48)
    ax.set_xlim(-bound, bound)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=_MUTED, length=0, pad=6, labelsize=11)
    ax.grid(axis="x", color="#dce4eb")
    ax.set_axisbelow(True)
    ax.axvline(0, color=_MUTED, linewidth=1)
    for i, (_, rows) in enumerate(groups):
        for dy, (k, _, color) in zip((-.18, .18), _SETTINGS, strict=True):
            row = rows[k]
            mean = row["mean"]
            low, high = row["leave_one_lap_out"]
            y = i + dy
            ax.barh(y, mean, height=.28, color=color, alpha=.88)
            ax.plot([low, high], [y, y], color=_INK, marker="|", ms=9, lw=2)
            ax.annotate(f"{mean:+.2f}", (high if mean >= 0 else low, y),
                        xytext=(8 if mean >= 0 else -8, 0),
                        textcoords="offset points", va="center", color=color,
                        weight="bold", ha="left" if mean >= 0 else "right")


def _table(ax, results):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    cols = (.012, .31, .425, .564, .705, .837, .985)
    labels = ("Response", "Unit", "Baseline A", "Rear bar", "B - A",
              "Front springs", "B - A")
    height = 1 / (len(_ROWS) + 1)

    def line(y, values, colors, strong=False):
        for j, (x, text) in enumerate(zip(cols, values, strict=True)):
            ax.text(x, y, text, color=colors[j], fontsize=11, va="center",
                    ha="left" if j == 0 else "right",
                    weight="bold" if strong or j in (4, 6) else "normal")

    ax.axhspan(1 - height, 1, color=_INK)
    line(1 - height / 2, labels, ["white"] * 7, True)
    for i, (label, unit, key, digits) in enumerate(_ROWS):
        y = 1 - (i + 1.5) * height
        if i % 2 == 0:
            ax.axhspan(y - height / 2, y + height / 2, color="#eff4f8")
        cells = [label, unit, f"{results['means']['base'][key]:.{digits}f}"]
        colors = [_INK, _MUTED, _INK]
        for k, _, color in _SETTINGS:
            delta = results["changes"][k][key]["mean"]
            cells += [f"{results['means'][k][key]:.{digits}f}",
                      f"{delta:+.{digits}f}"]
            colors += [_INK, color]
        line(y, cells, colors)


def plot(summary, output):
    data = check_paired.read(summary)
    results = data["effects"]["24"]
    pedals = data["exploratory_pedals"]
    rear = "rear_load_rms_n"
    axles = [(label, {m: v[key] for m, v in results["changes"].items()})
             for label, key in (("Rear", rear), ("Front", "front_load_rms_n"))]
    phases = [(label, {m: v[rear] for m, v in pedals[k]["changes"].items()})
              for label, k in (("Brake", "brake"), ("Throttle", "gas"))]
    limit = max(abs(x) for _, rows in axles + phases for r in rows.values()
                for x in r["leave_one_lap_out"])
    bound = max(25, 25 * int(limit * 1.32 / 25 + 1))
    fig = Figure(figsize=(15, 9.6))
    FigureCanvasAgg(fig)

    def note(x, y, text, size=11, color=_MUTED, weight="normal"):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight)

    note(.045, .942, "MX-5   /   How suspension changes wheel loading",
         22, _INK, "bold")
    note(.045, .902, "Fixed steering, throttle, brake and launch state   |   "
         "22 windows, 5 equally weighted laps   |   Flat dry asphalt   |   "
         "0.125 ms explicit wheels", 12)
    for x, (_, name, color) in zip((.045, .203), _SETTINGS, strict=True):
        note(x, .846, name, 12, color, "bold")
    note(.4, .846, "Each bar shows B minus A. Black marks span the five "
         "leave-one-lap-out means.")
    _bars(fig.add_axes([.094, .575, .365, .195]),
          "Right-left load RMS: change (N)", axles, bound)
    _bars(fig.add_axes([.582, .575, .365, .195]),
          "Rear axle by pedal: exploratory (N)", phases, bound)
    note(.045, .505, "Scoring: 0.501 to 3.996 s. Compute each window's "
         "RMS first, then average within each lap. Positive values indicate "
         "a larger load imbalance.")
    brake, gas = (pedals[k]["frames"] for k in ("brake", "gas"))
    short = pedals["gas"]["under_100ms"]
    note(.045, .475, f"Exactly one pedal above 5%: {brake:,} brake and "
         f"{gas:,} throttle samples. {pedals['other_frames']:,} others appear "
         f"only in full scores. Throttle under 0.1 s: {short}/22 windows.")
    note(.045, .416, "Two separate changes to the same baseline", 14, _INK,
         "bold")
    _table(fig.add_axes([.045, .139, .907, .252]), results)
    note(.045, .1, "Travel is the largest absolute change from the starting "
         "position on either side of an axle. Deltas use unrounded values.")
    note(.045, .066, "The driver inputs repeat exactly. The simulated paths "
         "and ABS responses can diverge. These model comparisons cannot "
         "predict real lap times.", 11, _INK)
    with Path(output).open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    plot(**vars(parser.parse_args()))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
