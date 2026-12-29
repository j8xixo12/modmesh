"""Locate the first material and ABS discrepancies in split-road braking."""

from dataclasses import replace

import numpy as np

from . import study, validation, vehicle


def _drive(setup):
    car = vehicle.build(setup)
    data = {key: [] for key in ("abs_mode", "abs_slip", "abs_speed",
                                "position", "omega", "pressure", "centers",
                                "fx", "fy", "fz")}
    capacities, masks = [], []
    _, commands = validation.scenario("split_step")
    s = car.snapshot()
    for index in range(len(commands) + 1):
        if index:
            s = car.step(**commands[index - 1])
        validation.check_clock(s, index, setup)
        validation.check_contact(s, setup)
        for key in data:
            data[key].append(s[key])
        capacities.append([c["capacity"] for c in s["tires"]])
        masks.append([c["low_grip_mask"] for c in s["tires"]])
    data["capacity"] = capacities
    data["masks"] = masks
    result = {key: np.asarray(values) for key, values in data.items()}
    validation.require(all(np.isfinite(a).all() for a in result.values()),
                       "nonfinite event trace")
    result["counts"] = {key: s[key] for key in (
        "ticks", "evaluations", "systems", "solves", "brake_splits",
        "surface_splits", "relaxation_splits", "max_relaxation_factor")}
    return result


def _events(data):
    # Capacity per unit load is load-sensitive. Detect large changes only,
    # independent of the center crossing (camber offsets the patch).
    load = data["fz"]
    ratio = np.divide(data["capacity"], load, out=np.zeros_like(load),
                      where=load > 0)
    u, v = ratio[:-1], ratio[1:]
    lower = np.minimum(u, v)
    jumps = (lower > 0) & (np.maximum(u, v) > 1.5 * lower)
    center_vy = np.diff(data["centers"][:, :, 1], axis=0) / vehicle.PERIOD
    return [dict(wheel=int(k), frame=int(i + 1),
                 factor=float(v[i, k] / u[i, k]),
                 center_y_m=float(data["centers"][i + 1, k, 1]),
                 center_vy_m_s=float(center_vy[i, k]))
            for i, k in np.argwhere(jumps)]


def _compare(a, b):
    force = np.maximum.reduce([abs(a[k] - b[k]) for k in ("fx", "fy", "fz")])
    position = np.linalg.norm(a["position"] - b["position"], axis=1)
    over = np.argwhere(force >= validation.LIMIT["force_n"])
    mode = np.argwhere(a["abs_mode"] != b["abs_mode"])
    branch = None
    if len(mode):
        i, k = map(int, mode[0])
        validation.require(i % 2 == 1, "ABS changed outside its sample clock")
        branch = dict(
            wheel=k, frame=i, sample_s=(i - 1) * vehicle.PERIOD,
            slip=[float(x["abs_slip"][i, k]) for x in (a, b)],
            reference_m_s=[float(x["abs_speed"][i]) for x in (a, b)],
            mode=[int(x["abs_mode"][i, k]) for x in (a, b)],
            pressure_delta_before_pa=float(abs(a["pressure"][i - 1]
                                               - b["pressure"][i - 1]).max()),
        )
    return dict(peak_force_n=float(force.max()),
                peak_spin_rad_s=float(abs(a["omega"] - b["omega"]).max()),
                peak_position_m=float(position.max()),
                end_position_m=float(position[-1]),
                first_force_failure_frame=int(over[0, 0]) if over.size else
                None,
                first_abs_difference=branch)


def diagnose(jobs=1, **changes):
    setup, _ = validation.scenario("split_step")
    cfg = replace(setup, schur=False, **changes)
    cases = {str(n): replace(cfg, substeps=n) for n in (2, 3, 6, 12, 24, 48)}
    pairs = [(str(n), "24") for n in (2, 3, 6, 12, 48)]
    for n in (3, 24):
        for delta in (1e-9, 1e-6):
            name = f"{n}_plus_{delta}"
            cases[name] = replace(cases[str(n)], speed=cfg.speed + delta)
            pairs.append((name, str(n)))
    for n in (12, 24):
        cases[f"{n}_schur"] = replace(cases[str(n)], schur=True)
        pairs.append((f"{n}_schur", str(n)))
    for tag, overrides in (("no_abs", dict(abs_enabled=False)),
                           ("finite", dict(road="split")),
                           ("three", dict(stations=3))):
        for n in (12, 24):
            cases[f"{n}_{tag}"] = replace(cases[str(n)], **overrides)
        pairs.append((f"12_{tag}", f"24_{tag}"))
    env = study.environment()
    raw = dict(zip(cases, study.parallel(_drive, cases.values(), jobs),
                   strict=True))
    return dict(
        environment=env, code_sha256=study.checksum(__file__),
        frames=len(raw["2"]["fz"]) - 1, period_s=vehicle.PERIOD,
        resolve_edges=cfg.resolve_edges,
        cases={key: dict(counts=data["counts"], jumps=_events(data),
                         station_crossings=[
                             dict(frame=int(i + 1), wheel=int(k),
                                  before=int(data["masks"][i, k]),
                                  after=int(data["masks"][i + 1, k]))
                             for i, k in np.argwhere(
                                 np.diff(data["masks"], axis=0))],
                         end_m=data["position"][-1].tolist())
               for key, data in raw.items()},
        comparisons={f"{a}_vs_{b}": _compare(raw[a], raw[b])
                     for a, b in pairs},
    )


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
