"""Synthetic four-corner design hardpoints and coordinate drawings."""

from pathlib import Path

from .alignment import _design_offset
from .geometry import _design_models, vehicle_model


def coordinates(profile="hybrid"):
    """Return design-frame points in metres, with their body classifications.

    The origin is on the road below the front axle, x forward, y left and z
    up. Hub faces are hypotheses with a fixed wheel center, not a wheel fit.
    """
    vm = vehicle_model(profile)
    models, _ = _design_models(vm)
    offsets = _design_offset(models)["corners"]
    corners = {}
    for name, model in models.items():
        bodies = {"wheel_center": "wheel", "spring_chassis": "chassis",
                  "spring_upright": "upright", "arb_pivot": "chassis",
                  "arb_tip": "bar", "arb_upright": "upright"}
        for body, inner, outer in model.links.values():
            bodies[inner] = body
            bodies[outer] = "upright"
        points = {key: {"xyz_m": model.hp[key].tolist(), "body": body}
                  for key, body in bodies.items()}
        for label in ("zero", "plus_45_mm"):
            points["hub_mount_" + label] = {
                "xyz_m": offsets[name][label]["hub_mount_m"],
                "body": "hub hypothesis",
            }
        corners[name] = points
    return {
        "profile": profile,
        "frame": "Design road under front axle; x forward, y left, z up.",
        "units": "m",
        "provenance": "Synthetic assumptions, not measured geometry.",
        "hub_hypotheses": "center + offset * outward spin axis; fixed center.",
        "corners": corners,
    }


_COLORS = {"chassis": "#1d6093", "rack": "#008baa", "upright": "#b43e37",
           "bar": "#008260", "wheel": "#172c3e", "hub hypothesis": "#7d44ae"}
_LINES = {"Link": ("#566b7e", "-"), "Spring / damper": ("#d07b12", "--"),
          "Anti-roll bar": ("#008260", "-.")}


def _projection(ax, points, axle, view):
    vertical = 1 if view == "top" else 2
    xy = {}
    labels = {}
    for i, (name, point) in enumerate(points.items(), 1):
        xyz = point["xyz_m"]
        xy[name] = (1000 * xyz[0], 1000 * xyz[vertical])
        labels.setdefault(xy[name], []).append(str(i))

    def connect(name, start, end, style):
        color, line = _LINES[style]
        ax.plot(*zip(xy[start], xy[end]), color=color, ls=line, lw=1.6,
                gid=f"{axle}-{view}-{name}", zorder=2)

    for name in points:
        if name.endswith("_inner"):
            link = name.removesuffix("_inner")
            connect(link, name, link + "_outer", "Link")
    connect("spring", "spring_chassis", "spring_upright", "Spring / damper")
    connect("arb_arm", "arb_pivot", "arb_tip", "Anti-roll bar")
    connect("arb_link", "arb_tip", "arb_upright", "Anti-roll bar")
    for name, loc in xy.items():
        if name == "hub_mount_zero":
            continue
        hub = name == "hub_mount_plus_45_mm"
        color = _COLORS[points[name]["body"]]
        ax.scatter(*loc, s=82 if hub else 32, zorder=3,
                   facecolors="none" if hub else color,
                   edgecolors=color if hub else "white", lw=1.5 if hub else .7)

    offsets = {"1/17": (-22, -10), "18": (19, 11), "3": (-14, 3),
               "5": (12, -8), "6": (-14, 8), "8/10": (22, 10),
               "12/14": (-23, 2), "15": (-15, -5), "16": (-13, 9)}
    if axle == "rear":
        offsets.update({"3": (-16, 5), "8": (10, 10),
                        "6": (-14, -2), "15": (12, -8), "16": (13, 8)})
    if view == "side" and axle == "front":
        offsets.update({"5": (12, 8), "9": (-10, -9), "12/14": (-10, 14),
                        "15": (-17, 4), "16": (19, 2)})
    elif view == "side":
        offsets.update({"3": (12, 4), "7": (-11, 8), "8": (11, -7),
                        "15": (12, 7), "16": (12, -6)})
    elif axle == "front":
        offsets.update({"2": (-11, -7), "9": (-10, -7), "13": (-11, 8)})
    else:
        offsets.update({"1/17": (22, 0), "5": (-13, -7),
                        "11": (-11, 9), "14": (-13, 3)})
    for loc, ids in labels.items():
        text = "/".join(ids)
        ax.annotate(text, loc, xytext=offsets.get(text, (10, 9)),
                    textcoords="offset points", fontsize=9,
                    color="#172c3e", ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="#8095a6", lw=0.7,
                                    shrinkA=0, shrinkB=4))
    center = xy["wheel_center"][0]
    ax.set_xlim(center - 290, center + 330)
    ax.set_ylim((290, 850) if view == "top" else (140, 700))
    ax.set_title(f"{axle.title()} left  |  {view} view", loc="left",
                 fontweight="bold", color="#172c3e")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)" if view == "top" else "z (mm)")
    ax.grid(True, color="#dce4eb", lw=0.7)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#a9bac7")


def _key(ax, points, axle):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0, .94, f"{axle.title()} point index", fontsize=12,
            color="#172c3e", fontweight="bold")
    for i, (name, point) in enumerate(points.items(), 1):
        y = .925 - i * .046
        color = _COLORS[point["body"]]
        ax.text(.12, y, f"{i}.", va="center", ha="right", weight="bold",
                color=color, fontsize=9)
        label = name.replace("_", " ").replace("plus 45", "+45")
        ax.text(.18, y, label, va="center", fontsize=9, color="#172c3e")


def draw(path, profile="hybrid"):
    """Save a left-side top/side coordinate diagram without overwriting.

    The right side is the mirror in y. File format follows the path suffix.
    Requires matplotlib with the Agg backend.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    path = Path(path)
    formats = FigureCanvasAgg.get_supported_filetypes()
    fmt = path.suffix.lower().lstrip(".")
    if fmt not in formats:
        raise ValueError("drawing path needs a supported image extension")
    table = coordinates(profile)
    fig = Figure(figsize=(15, 12.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, width_ratios=[1, 1, 0.46])
    fig.suptitle(f"MX-5  |  Synthetic {profile} suspension hardpoints\n"
                 "Global coordinates: x forward, y left, z up. "
                 "Shared labels mark coincident points.",
                 fontsize=14, color="#172c3e")
    for row, axle in enumerate(("front", "rear")):
        points = table["corners"][axle + "_left"]
        for col, view in enumerate(("top", "side")):
            _projection(axes[row, col], points, axle, view)
        _key(axes[row, 2], points, axle)
    handles = [Line2D([], [], marker="o", linestyle="", color=color,
                      markerfacecolor="none" if body.startswith("hub")
                      else color, label=body.title())
               for body, color in _COLORS.items()]
    handles.extend(Line2D([], [], color=color, ls=line, label=name)
                   for name, (color, line) in _LINES.items())
    fig.legend(handles=handles, loc="outside lower center", ncol=9,
               frameon=False, columnspacing=1.2, fontsize=9)
    with path.open("xb") as output:
        fig.savefig(output, format=fmt, dpi=160)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
