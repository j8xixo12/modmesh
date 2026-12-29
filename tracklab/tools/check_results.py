"""Check the MX-5 study summaries with the Python standard library.

Run ``python3 check_results.py [directory]`` in an unpacked results bundle.
The checks cover internal consistency, file identity and numerical gates.
Only the private checkout can recompute the reports from logs and clocks.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


LIMIT = dict(yaw_dps=0.05, speed_m_s=0.02, force_n=25.0, spin_rad_s=0.25,
             position_m=0.001)
SAME = dict(state=1e-7, force_n=1e-5)
HEALTH = dict(rod_error=1e-4, driver_error=1e-4, joint_error=1e-4,
              quaternion_error=1e-10, power_error=1e-6,
              max_caliper_power=1e-7)
CASES = {
    "sine": (1000, 1), "shift": (3100, 9), "parking": (1600, 1),
    "reverse": (1600, 3), "lock": (1600, 1), "abs": (1600, 1),
    "split": (1600, 1), "bump": (420, 9), "kerb": (420, 9),
    "rumble": (660, 9), "bank": (420, 9), "hill": (1000, 9),
    "crest": (650, 9), "lift": (700, 9), "turn": (450, 9), "kpc": (450, 9),
}
ROADS = {"split", "split_step", "bump", "kerb", "rumble", "bank", "hill",
         "crest", "lift", "circuit"}
STRESS = {"split_step", "spin_forward", "spin_reverse"}
MODELS = {"explicit2", "scalar2", "explicit3", "scalar3"}
GROUPS = {"all": 22, "original_matched": 18}
PROFILES = {"hybrid", "street", "cup"}
CORNERS = {a + "_" + s for a in ("front", "rear") for s in ("left", "right")}
REPORTS = {"suite", "convergence", "stress", "lapcheck", "lap",
           "regression", "stream", "timing", "versions"}
RIGS = {"axlerig_street", "axlerig_hybrid", "axlerig_cup", "differential",
        "handling", "skidpad", "tirerig", "fastwheel", "hardpoints"}
FILES = ({name + ".json" for name in REPORTS}
         | {"rigs/" + name + ".json" for name in RIGS}
         | {"check_results.py", "plot_results.py", "README.md",
            "rigs/hardpoints.png"})


def require(ok, label):
    if not ok:
        raise ValueError(label)


def _unique(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate key")
    return result


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=_unique)
    json.dumps(data, allow_nan=False)
    return data


def _checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_run(row, name, steps, scalar=False, schur=False):
    if name == "circuit":
        frames, stations = 11827, 9
    elif name in STRESS:
        frames, stations = (1600 if name == "split_step" else 120), 1
    else:
        frames, stations = CASES[name.split("_")[0]]
        if name in ("kerb_1", "kerb_3"):
            stations = int(name[-1])
    road = name if name in ROADS else "flat"
    if name.startswith("kerb_"):
        road = "kerb"
    require(row["frames"] == frames and row["stations"] == stations
            and row["road"] == road and row["substeps"] == steps
            and row["scalar"] is scalar and row["schur"] is schur,
            f"wrong configuration: {name}")
    require(not row["health_failures"] and all(
        0 <= row["peaks"][k] < value for k, value in HEALTH.items()),
        "health threshold or status")
    n = row["frames"]
    end = row["end"]
    counts = [end[key + "_splits"] for key in
              ("brake", "surface", "relaxation")]
    require(all(type(x) is int and x >= 0 for x in counts)
            and all(type(end[k]) is int for k in (
                "ticks", "controls", "evaluations", "systems", "solves"))
            and (name == "split_step" or end["surface_splits"] == 0)
            and end["ticks"] == n * steps
            and end["controls"] == (n + 1) // 2
            and end["evaluations"] == 1 + 5 * end["ticks"] + 9 * sum(counts)
            and end["evaluations"] <= end["solves"] <= 5 * end["evaluations"]
            and end["systems"] == (end["evaluations"] if schur
                                   else end["solves"])
            and end["bodies"] == (12 if scalar else 16)
            and end["order"] == 13 * end["bodies"] + 2
            and end["dof"] == end["bodies"] - 2
            and abs(end["time"] - 0.003 * n) < 1e-10
            and 0 <= end["max_relaxation_factor"] <= 0.75,
            "clock, split or relaxation mismatch")


def _comparison(check, limits=LIMIT):
    require(check["limits"] == limits, "numerical limits changed")
    errors = check["errors"]
    require(all(k in errors for k in limits)
            and all(type(x) in (int, float) and x >= 0
                    for x in errors.values()), "invalid peak error")
    failures = {k for k, v in limits.items() if errors[k] >= v}
    modes = check["discrete_differences"]
    require(set(modes) <= {"abs_mode", "lifts", "landings"}
            and all(type(m["samples"]) is int and m["samples"] > 0
                    and len(m["first"]) == 2 and m["first"][0] >= 0
                    and 0 <= m["first"][1] < 4 for m in modes.values()),
            "invalid discrete difference")
    if "abs_mode" in modes:
        mode = modes["abs_mode"]
        require(type(mode["with_pressure"]) is int
                and 0 <= mode["with_pressure"] <= mode["samples"],
                "invalid ABS difference")
    failures.update(modes)
    require(set(check["failures"]) == failures
            and check["ok"] is (not failures), "incorrect comparison verdict")
    return not failures


def _admitted(case, scenario):
    lap = scenario == "circuit"
    require(_comparison(case["refinement"]), "reference did not converge")
    require(set(case["candidates"]) == MODELS, "missing candidate")
    if lap:
        require(case["command_source"] == "explicit3"
                and case["command_frames"] > 0, "lap commands")
        expected = MODELS | {m + "_dense" for m in MODELS}
        require(set(case["runs"]) == expected | {"dense12", "dense24"},
                "missing fixed-command lap")
        for run in case["runs"].values():
            require(run["ok"] and run["summary"]["frames"]
                    == case["command_frames"], "incomplete lap")
    else:
        require(case["reference_valid"] is True, "invalid reference")
    for key, steps in (("reference", 12), ("fine", 24)):
        ref = case["runs"][f"dense{steps}"]["summary"] if lap else case[key]
        _check_run(ref, scenario, steps)
    admitted = set()
    for name, row in case["candidates"].items():
        summary = case["runs"][name]["summary"] if lap else row["summary"]
        scalar, steps = name.startswith("scalar"), int(name[-1])
        _check_run(summary, scenario, steps, scalar, True)
        if lap:
            dense = case["runs"][name + "_dense"]["summary"]
            _check_run(dense, scenario, steps, scalar)
        checks = [_comparison(row["same_solver_input"], SAME)]
        for key in ("resolution", "against_fine", "dense_resolution",
                    "dense_against_fine", "explicit_comparison"):
            if key != "explicit_comparison" or not lap or summary["scalar"]:
                checks.append(_comparison(row[key]))
        require(row["admitted"] is all(checks), "candidate verdict")
        if all(checks):
            admitted.add(name)
    return admitted


def _geometry(suite):
    require(set(suite["alignment"]) == set(suite["configurations"])
            == PROFILES,
            "missing vehicle configuration")
    for profile, cfg in suite["configurations"].items():
        audit = suite["alignment"][profile]
        mass = 1122.6 if profile == "cup" else 1066
        weights = cfg["design_wheel_load_n"]
        require(audit["profile"] == cfg["assumptions"]["profile"] == profile
                and cfg["wheelbase_m"] == audit["wheelbase_m"] == 2.31
                and audit["total_mass_kg"] == cfg["mass"]["total_kg"] == mass
                and math.isclose(sum(cfg["mass"]["bodies_kg"].values()), mass)
                and weights == audit["design_wheel_load_n"]
                and set(weights) == set(audit["corners"]) == CORNERS
                and math.isclose(sum(weights.values()), 9.81 * mass)
                and audit["checks"] == {"finite_sweeps": True,
                                        "mirrored_sweeps": True},
                "design pose")
        grid = audit["bump_from_static_m"]
        require(len(grid) == 11 and grid[5] == 0 and grid[0] == -0.04
                and grid[-1] == 0.04 and sorted(set(grid)) == grid,
                "bump coverage")
        for axle, track in (("front", 1.49), ("rear", 1.50)):
            row = cfg[axle]
            rate = row["spring_rate_n_per_m"] * row["spring_motion_ratio"]**2
            offset = audit["design_offset"]["axles"][axle]
            delta = offset["hub_mount_track_change_m"]
            require(math.isclose(row["spring_rate_at_wheel_n_per_m"], rate)
                    and offset["wheel_center_track_m"] == cfg["track_m"][axle]
                    == track == offset["zero_hub_mount_track_m"]
                    and math.isclose(offset["plus_45_mm_hub_mount_track_m"],
                                     track + delta)
                    and 0.089 < delta <= 0.09,
                    "motion ratio or hub spacing")
            for side in ("left", "right"):
                corner = audit["corners"][axle + "_" + side]
                sweep = corner["bump_sweep"]
                require(all(len(v) == len(grid) for v in sweep.values())
                        and math.dist(sweep["travel_m"], grid) < 1e-12
                        and min(sweep["kc_wheel_rate_n_per_m"]) > 0
                        and math.isclose(row["spring_free_offset_m"],
                                         corner["spring_free_offset_m"])
                        and all(math.isclose(row[k], sweep[k][5], abs_tol=1e-8)
                                for k in ("camber_rad", "toe_rad")),
                        "four-corner sweep")
    old = suite["legacy"]
    require(old["profile"] == "hybrid" and old["initial_speed_m_s"] == 12
            and set(old["legacy"]) == {"brake", "coast"}
            and old["legacy"]["brake"]["speed_m_s"]
            < old["legacy"]["coast"]["speed_m_s"], "legacy control")
    for name, run in old["legacy"].items():
        require(set(run["wheels"]) == CORNERS and run["yaw_rate_rad_s"] > 0
                and math.isclose(run["time_s"], 0.12), "legacy coverage")
        for corner, wheel in run["wheels"].items():
            ratio = -0.25 if corner.startswith("front") else -0.15
            load = wheel["normal_force_n"]
            force = load * ratio if name == "brake" else 0
            require(load > 0 and math.isclose(wheel["longitudinal_force_n"],
                                              force, abs_tol=1e-5),
                    "legacy force demand")


def _numerics(data):
    suite = data["suite"]
    _geometry(suite)
    extras = {"kerb_1", "kerb_3", "turn_open", "lock_full_length",
              "lock_original_damping", "split_step", "sine_mf"}
    extras.update(f"{p}_{c}" for p in ("street", "cup")
                  for c in ("turn", "abs", "kerb"))
    require(set(suite["scenarios"]) == set(CASES) | extras, "incomplete suite")
    for key, row in suite["scenarios"].items():
        scenario = key.removeprefix("street_").removeprefix("cup_")
        _check_run(row, scenario, 3, schur=True)
        mass = 1122.6 if key.startswith("cup_") else 1066.0
        require(math.isclose(row["end"]["mass"], mass), "wrong chassis mass")
    matrices = suite["actual_matrices"]
    require(set(matrices) == {f"{n}/{m}" for n in (12, 16)
                              for m in ("park", "roll")}, "matrix coverage")
    for key, row in matrices.items():
        n = int(key[:2])
        require(row["bodies"] == n and row["order"] == 13 * n + 2
                and row["dof"] == n - 2 and 0 <= row["residual"] < 1e-10
                and 0 <= row["solver_difference"] < 1e-7, "matrix audit")
    three = {"scalar3", "explicit3"}
    for name, names in (("convergence", set(CASES)), ("stress", STRESS)):
        test = data[name]
        require(test["thresholds"] == LIMIT and test["same_step"] == SAME
                and test["health"] == HEALTH, "changed thresholds")
        require(set(test["scenarios"]) == names, "missing scenario")
        for key, case in test["scenarios"].items():
            expected = three if key == "split_step" else MODELS
            require(_admitted(case, key) == expected, f"admission: {key}")
    split = data["stress"]["scenarios"]["split_step"]["candidates"]
    for name in MODELS - three:
        check = split[name]["against_fine"]
        require(set(check["failures"]) == {
            "abs_mode", "force_n", "spin_rad_s", "position_m", "yaw_dps"}
            and check["discrete_differences"]["abs_mode"]["with_pressure"]
            == 2, "lost split-surface failures")
    lap = data["lapcheck"]["fixed_commands"]
    require(_admitted(lap, "circuit") == three and lap["ok"] is False,
            "fixed lap verdict")
    for name in MODELS - three:
        check = lap["candidates"][name]["against_fine"]
        mode = check["discrete_differences"]["abs_mode"]
        require(check["failures"] == ["abs_mode"] and mode["samples"] == 2
                and mode["with_pressure"] == 0, "lost ABS mismatch")
    recorded, setup = data["lap"]["result"], data["lap"]["configuration"]
    closed = data["lapcheck"]["closed_loop"]
    require(data["lapcheck"]["start"] == {
        "road": "circuit", "stations": 9, "speed_m_s": 9, "rpm": 4100}
        and setup["profile"] == "hybrid" and setup["speed"] == 9
        and setup["rpm"] == 4100 and setup["abs_enabled"]
        and not setup["magic_formula"], "lap configuration")
    configs = data["lapcheck"]["configurations"]
    require(set(configs) == set(lap["runs"]), "incomplete lap configurations")
    keys = ("substeps", "scalar", "schur")
    for name, cfg in configs.items():
        summary = lap["runs"][name]["summary"]
        require(cfg == {k: summary[k] for k in keys},
                "inconsistent lap configuration")
    require(set(closed) == MODELS | {"dense12", "dense24"}
            and all(item["ok"] is True for item in closed.values())
            and closed["explicit3"]["summary"]["steps"]
            == lap["command_frames"] and setup["substeps"] == 3
            and setup["scalar"] and setup["schur"]
            and setup["stations"] == 9 and setup["road"] == "circuit"
            and recorded == closed["scalar3"]["summary"]
            and suite["laps"][-1] == recorded
            and suite["laps"][1] == closed["explicit3"]["summary"]
            and [(r["stations"], r["scalar"]) for r in suite["laps"]]
            == [(1, False), (9, False), (9, True)]
            and math.isclose(recorded["finish_time_s"]
                             - recorded["start_time_s"],
                             recorded["lap_time_s"]), "feedback lap")


def _replay(data):
    offline, causal = data["regression"], data["stream"]
    fields = {"environment", "code_sha256", "fit", "mode", "threshold",
              "torque_per_decel", *GROUPS}
    require(set(offline) == set(causal) == fields and
            offline["fit"] == causal["fit"] == "frozen training laps"
            and offline["torque_per_decel"] == causal["torque_per_decel"]
            == 1066 * 0.3 + 4 / 0.3, "unexpected replay data")
    require(offline["mode"] == "offline_2000ms"
            and causal["mode"] == "causal_1998ms"
            and offline["code_sha256"] == causal["code_sha256"]
            and offline["threshold"] == causal["threshold"] == LIMIT,
            "incompatible replay reports")
    for group, size in GROUPS.items():
        row = offline[group]
        require(set(row) == {"windows", "step_admissions", "yaw_rms_dps",
                             "speed_rms_m_s", "peak_step_error",
                             "delta_vs_lag_95_dps",
                             "delta_brush_vs_mf_95_dps"},
                "unexpected regression field")
        laws = {"brush", "mf"}
        baselines = {"geo", "lag"}
        if group == "original_matched":
            baselines.update({"previous_mf", "previous_sctm"})
        require(set(row["yaw_rms_dps"]) == laws | baselines
                and all(v >= 0 for v in row["yaw_rms_dps"].values())
                and all(set(row[k]) == laws for k in (
                    "speed_rms_m_s", "peak_step_error", "delta_vs_lag_95_dps"))
                and all(v >= 0 for v in row["speed_rms_m_s"].values()),
                "unexpected aggregate metrics")
        lo, hi = row["delta_brush_vs_mf_95_dps"]
        yaw = row["yaw_rms_dps"]
        require(lo <= yaw["brush"] - yaw["mf"] <= hi, "paired tire interval")
        require(row["windows"] == size and row["step_admissions"]
                == {"brush": size, "mf": size}, "offline coverage")
        for law in ("brush", "mf"):
            errors = row["peak_step_error"][law]
            require(set(errors) == set(LIMIT) and all(
                0 <= errors[k] < v for k, v in LIMIT.items()),
                "offline step error")
            gap = row["yaw_rms_dps"][law] - row["yaw_rms_dps"]["lag"]
            lo, hi = row["delta_vs_lag_95_dps"][law]
            require(0 < lo <= gap <= hi, "inconsistent baseline comparison")
        require(set(causal[group]) == MODELS, "stream configurations")
        for result in causal[group].values():
            require(set(result) == {"windows", "admitted", "max_errors",
                                    "failure_counts"}
                    and set(result["max_errors"]) == set(LIMIT)
                    and result["windows"] == result["admitted"] == size
                    and not result["failure_counts"] and all(
                        0 <= result["max_errors"][k] < v
                        for k, v in LIMIT.items()), "stream coverage")
    for key in MODELS:
        full = causal["all"][key]["max_errors"]
        matched = causal["original_matched"][key]["max_errors"]
        require(all(matched[k] <= full[k] for k in LIMIT),
                "subset exceeds full replay error")


def _rigs(rigs):
    for profile in PROFILES:
        rig = rigs["axlerig_" + profile]
        axles = (rig["front"], rig["rear"])
        weight = (1122.6 if profile == "cup" else 1066) * 9.81
        require(rig["profile"] == profile and math.isclose(
            2 * sum(a["design_wheel_load_n"] for a in axles), weight),
            "design weight")
        for axle in axles:
            bar, bare = axle["with_arb"], axle["without_arb"]
            kh = bare["equal_travel"]["stiffness_n_per_m"]
            require(math.isclose(kh, 2 * axle["kc_wheel_rate_n_per_m"])
                    and math.isclose(
                        kh, bar["equal_travel"]["stiffness_n_per_m"])
                    and bar["opposite_travel"]["stiffness_nm_per_rad"]
                    > bare["opposite_travel"]["stiffness_nm_per_rad"] > 0,
                    "axle stiffness")
        for mode in ("with_arb", "without_arb"):
            k = [a[mode]["series_roll_stiffness_nm_per_rad"] for a in axles]
            share = rig["roll_distribution"][mode]["series_tire"]
            require(math.isclose(share["total_nm_per_rad"], sum(k))
                    and math.isclose(share["front_fraction"], k[0] / sum(k))
                    and math.isclose(share["rear_fraction"], k[1] / sum(k)),
                    "roll distribution")
    pairs = rigs["skidpad"]["pairs"]
    require(len(pairs) == 6 and rigs["skidpad"]["ok"] is True
            and {(p["profile"], p["direction"]) for p in pairs}
            == {(p, d) for p in PROFILES for d in ("left", "right")}
            and all(len(p["cases"]) == 2 and all(
                c["settled"] and c["radius_m"] == 40
                and c["target_speed_m_s"] == v
                for c, v in zip(p["cases"], (7, 11))) for p in pairs),
            "skidpad coverage")
    handling = rigs["handling"]["cases"]
    require(set(handling) == {"abs_stop", "locked_stop", "coast",
                              "step_steer", "slalom", "lift_off",
                              "trail_braking", "power_out"}
            and all(not r["health_failures"] and r["min_corner_load_n"] >= 0
                    and r["duration_s"] == r["frames"] * 0.003
                    for r in handling.values()), "handling coverage")
    for name in ("abs_stop", "locked_stop"):
        case = handling[name]
        rest = case["stopping"]["settled"]
        require(case["abs_enabled"] is (name == "abs_stop")
                and (case["abs_dumps"] > 0) == case["abs_enabled"]
                and rest["duration_s"] >= 0.5 and rest["delta_x_m"] > 0
                and rest["max_body_speed_m_s"] < 0.01
                and rest["max_wheel_rate_rad_s"] < 1e-5, "sustained rest")
    for law in ("brush", "mf"):
        tire = rigs["tirerig"]["laws"][law]
        require(math.isclose(tire["locked"]["fz_n"], 2050)
                and tire["summary"]["peak_brake_n"]
                <= tire["locked"]["fx_n"] < 0, "locked braking")
        for count in ("1", "9"):
            fast = rigs["fastwheel"]["laws"][law][count]
            stress = fast["stress"]
            require(len(fast["cases"]) == 11
                    and 0 < stress["max_accepted_factor"] <= 0.75
                    and math.isclose(stress["state"][0], stress["exact_x"]),
                    "frozen-wheel refinement")
    cases = rigs["differential"]["cases"]
    for name in ("straight_split", "corner_negative", "corner_positive"):
        straight = name == "straight_split"
        variants = cases[name]["variants"]
        expected = {"open", "lsd"}
        if not straight:
            expected.update({"open_kpc", "lsd_kpc"})
        require(set(variants) == expected, "drive variants")
        stage = "powered" if straight else "lift_off"
        side = "drive" if straight else "coast"
        power = variants["lsd"]["phases"][stage]["powertrain"]
        require(power["loaded_cap_hits"][side] > 0
                and power["lsd_cap_excess_nm"] <= 1e-7
                and power["min_loss_at_loaded_hit_w"] > 0, "LSD limits")
        if not straight:
            kpc = variants["lsd_kpc"]["phases"][stage]
            require(kpc["brakes"]["kpc_cap_hits"] > 0
                    and kpc["signed_brake_work_j"] < 0, "KPC braking")
    points = rigs["hardpoints"]["corners"]
    require(set(points) == CORNERS and rigs["hardpoints"]["units"] == "m"
            and rigs["hardpoints"]["profile"] == "hybrid", "hardpoint table")
    for axle in ("front", "rear"):
        left, right = (points[axle + "_" + s] for s in ("left", "right"))
        require(len(left) == 18 and set(left) == set(right), "corner points")
        for name, pt in left.items():
            x, y, z = pt["xyz_m"]
            require(right[name]["xyz_m"] == [x, -y, z], "corner mirror")
        center = left["wheel_center"]["xyz_m"]
        require(left["hub_mount_zero"]["xyz_m"] == center and math.isclose(
            math.dist(center, left["hub_mount_plus_45_mm"]["xyz_m"]), 0.045),
            "hub hypotheses")


def _quantiles(row):
    values = [row[k] for k in ("p50", "p95", "p99", "max")]
    require(len(row) == 4 and values[0] >= 0 and sorted(values) == values
            and all(type(x) in (int, float) for x in values),
            "timing percentiles")


def _clock(row, rounds, frames, stride=2):
    require(all(type(row[k]) is int for k in ("runs", "frames", "stride"))
            and (row["runs"], row["frames"], row["stride"])
            == (rounds, frames, stride), "timing denominator")
    throughput = row["free"]["throughput"]
    low, pooled, high = (throughput[k] for k in ("min", "pooled", "max"))
    misses = row["paced"]["deadline_misses"]
    count, affected = misses["count"], misses["affected_runs"]
    backlog = row["paced"]["backlog_ms"]
    peak, final = backlog["worst_peak"], backlog["worst_final"]
    fields = {"command_release_to_first_state_ms", "deadline_misses",
              "backlog_ms", "service"}
    require(set(row["free"]) == {"throughput", "service"}
            and set(row["paced"]) == fields
            and set(throughput) == {"min", "max", "pooled"}
            and set(misses) == {"affected_runs", "count", "fraction"}
            and set(backlog) == {"recovered_runs", "worst_peak",
                                 "worst_final"}, "unexpected timing data")
    for mode in ("free", "paced"):
        require(set(row[mode]["service"]) == {"wall_ms", "thread_cpu_ms"},
                "unexpected service data")
        for clock in ("wall_ms", "thread_cpu_ms"):
            _quantiles(row[mode]["service"][clock])
    latency = row["paced"]["command_release_to_first_state_ms"]
    _quantiles(latency)
    require(0 < low <= pooled <= high and 0 <= final <= peak
            and latency["max"] <= 3 + peak + 1e-10
            and row["paced"]["service"]["wall_ms"]["max"] <= 3 + peak + 1e-10
            and type(count) is int and type(affected) is int
            and type(backlog["recovered_runs"]) is int
            and 0 <= affected <= min(count, rounds)
            and count <= affected * frames
            and 0 <= backlog["recovered_runs"] <= affected
            and (final == 0) == (backlog["recovered_runs"] == affected)
            and misses["fraction"] == count / (rounds * frames)
            and (count == 0) == (peak == 0)
            and row["all_on_time"] is (count == 0)
            and row["passed"] is (low >= 1.25 and peak <= 8.33 and final <= 3),
            "inconsistent timing gates")
    return count


def _repetition(row, rounds, frames, stride=2):
    count = _clock(row, rounds, frames, stride)
    worst = row["worst_consecutive_paced_misses"]
    recoveries = row["late_ticks_followed_by_recovery"]
    affected = row["paced"]["deadline_misses"]["affected_runs"]
    recovered = row["paced"]["backlog_ms"]["recovered_runs"]
    streaks = recoveries + affected - recovered
    require(type(worst) is int and type(recoveries) is int
            and recovered <= recoveries <= count
            and streaks <= count and worst <= count - streaks + 1
            and 0 <= worst <= min(frames, count)
            and count <= streaks * worst
            and (worst == 0) == (count == 0), "miss streaks")
    return count


def _sine(test):
    configs = test["configurations"]
    keys = {m + s for m in MODELS for s in ("_dense", "_schur")}
    require(set(configs) == keys, "missing paired timings")
    for row in configs.values():
        _repetition(row, 12, 1000)
    pairs = test["dense_over_schur"]
    require(set(pairs) == MODELS, "missing paired ratios")
    for row in pairs.values():
        low, high = row["ci95"]
        require(0 < low <= row["median"] <= high
                and row["material"] is (low > 1.10), "paired ratio")


def _check_subset(full, subset):
    extra = full["windows"] - subset["windows"]
    speeds = full["free"]["throughput"]
    smaller = subset["free"]["throughput"]
    a, b = full["paced"], subset["paced"]
    late = a["deadline_misses"]["count"] - b["deadline_misses"]["count"]
    windows = full["windows_with_misses"] - subset["windows_with_misses"]
    runs = full["passes_with_misses"] - subset["passes_with_misses"]
    require(0 <= windows <= extra and windows <= runs <= windows * 4
            and runs <= late <= runs * full["frames"]
            and speeds["min"] <= smaller["min"] <= smaller["max"]
            <= speeds["max"]
            and all(b["backlog_ms"][k] <= a["backlog_ms"][k]
                    for k in ("worst_peak", "worst_final", "recovered_runs")),
            "inconsistent timing subset")


def _timing(data):
    timing = data["timing"]
    require(set(timing) == {"sine", "sine_repeat", "parking", "turn", "stream",
                            "endurance", "endurance_repeat"},
            "timing coverage")
    for case in ("sine", "sine_repeat"):
        _sine(timing[case])
    for case in ("parking", "turn"):
        configs = timing[case]["configurations"]
        require(set(configs) == {"scalar3_schur"}, "missing short timings")
        _repetition(configs["scalar3_schur"], 4, CASES[case][0])
    require(set(timing["stream"]) == set(GROUPS), "unexpected stream group")
    for group, size in GROUPS.items():
        values = timing["stream"][group]
        require(set(values) == {"scalar2", "scalar3"}, "missing stream")
        for row in values.values():
            require(set(row) == {
                "all_on_time", "by_pass_throughput", "frames", "free",
                "paced", "passed", "passes", "passes_with_misses", "runs",
                "stride", "windows", "windows_with_misses"},
                "unexpected stream timing data")
            _clock(row, size * 4, 666)
            pooled = row["by_pass_throughput"]
            speeds = row["free"]["throughput"]
            require(set(pooled) == {"min", "max"}
                    and speeds["min"] <= pooled["min"] <= speeds["pooled"]
                    <= pooled["max"] <= speeds["max"], "stream throughput")
            require(row["windows"] == size and row["passes"] == size * 4
                    and row["passes_with_misses"]
                    == row["paced"]["deadline_misses"]["affected_runs"]
                    and row["windows_with_misses"] <= size
                    and row["windows_with_misses"]
                    <= row["passes_with_misses"]
                    <= 4 * row["windows_with_misses"],
                    "invalid stream denominator")
    for model, full in timing["stream"]["all"].items():
        _check_subset(full, timing["stream"]["original_matched"][model])
    first = _endurance(timing["endurance"])
    second = _endurance(timing["endurance_repeat"])
    require(first == second, "endurance batches disagree on vehicle response")


def _endurance(test):
    count = _repetition(test["continuous"], 1, 100000, stride=1)
    for mode in ("free", "paced"):
        run = test["mock"][mode]
        collections = run["gc_collections"]
        require(run["normal_gc"] is True and run["paced"] is (mode == "paced")
                and len(collections) == 3
                and all(type(n) is int and n >= 0 for n in collections)
                and run["substeps"] == 3
                and all(0 <= run["peaks"][k] < v for k, v in HEALTH.items())
                and run["force_updates"] == run["frames"] == 100000
                and run["lap_complete"] and run["laps"] > 0,
                "incomplete endurance run")
    free, paced = (test["mock"][mode] for mode in ("free", "paced"))
    fields = ("laps", "min_lap_time_s", "max_lap_time_s", "peaks",
              "balance_peaks", "max_lateral_error_m", "max_road_offset_m",
              "nonzero_force_updates", "peak_force_nm")
    for field in fields:
        require(free[field] == paced[field], "endurance trajectory")
    clock = test["continuous"]["paced"]
    peak = clock["backlog_ms"]["worst_peak"]
    require(paced["deadline_misses"] == count
            and round(peak * 1e6) == paced["worst_deadline_overrun_ns"],
            "endurance misses")
    _delivery(test["delivery"], clock)
    stop = test["mock"]["stop"]
    n = test["strict_on_time"]
    complete = (n == 100000 and stop["reason"] == "duration"
                and stop["deadline_misses"] == 0 and stop["error"] is None
                and stop["worst_deadline_overrun_ms"] == 0
                and stop["detection_to_cleanup_ms"] is None)
    overrun = (n < 100000 and stop["reason"] == "overrun"
               and stop["deadline_misses"] == 1
               and stop["error"] == "3 ms step deadline missed"
               and stop["worst_deadline_overrun_ms"] >= 0
               and (stop["samples"] == n)
               == (stop["worst_start_lag_ms"] >= 3)
               and stop["detection_to_cleanup_ms"] >= 0)
    require(type(n) is int and stop["mode"] == "mock"
            and not stop["shutdown_errors"]
            and all(type(stop[k]) is int for k in (
                "publications", "force_updates", "force_submission_attempts",
                "steps", "samples", "nonzero_force_updates"))
            and 0 <= stop["nonzero_force_updates"] <= stop["force_updates"]
            and 0 <= stop["mean_poll_to_step_ms"]
            <= stop["max_poll_to_step_ms"]
            and 0 <= stop["mean_force_submission_ms"]
            <= stop["max_force_submission_ms"]
            and 0 <= n <= stop["publications"] == test["strict_prefix_checked"]
            == stop["force_updates"] <= stop["force_submission_attempts"]
            <= stop["steps"] <= stop["samples"] <= min(n + 1, 100000)
            and (complete or overrun), "invalid strict mock stop")
    return {field: free[field] for field in fields}


def _delivery(data, clock):
    count = clock["deadline_misses"]["count"]
    worst = data["worst_slot_ns"]
    elapsed = clock["command_release_to_first_state_ms"]["max"]
    require(all(type(x) is int and x >= 0 for x in worst.values())
            and worst["start_lag"] + worst["wall"] == worst["elapsed"]
            == round(elapsed * 1e6) and worst["cpu"] <= worst["wall"] + 10000
            and max(0, worst["elapsed"] - 3000000)
            == round(clock["backlog_ms"]["worst_peak"] * 1e6),
            "circuit slot times")
    for name, field in (("wall", "wall_ms"), ("cpu", "thread_cpu_ms")):
        maximum = clock["service"][field]["max"]
        over = data[name + "_over_budget"]
        require(type(over) is int and 0 <= over <= 100000
                and (over > 0) == (maximum > 3)
                and worst[name] <= round(maximum * 1e6),
                "circuit service times")
    require(type(data["started_after_deadline"]) is int
            and type(data["late_with_short_service"]) is int
            and 0 <= data["started_after_deadline"] <= count
            and 0 <= data["late_with_short_service"] <= count
            and data["wall_over_budget"] + data["late_with_short_service"]
            == count and (worst["start_lag"] <= 3000000
                          or data["started_after_deadline"] > 0),
            "circuit miss counts")
    reads = data["ideal_reader_120hz"]
    gap, gaps = reads["gap_ns"], reads["gaps_over_frame"]
    low, high = reads["min_pairs"], reads["max_pairs"]
    frame = 25_000_000
    require(set(reads) == {"gap_ns", "gaps_over_frame", "min_pairs",
                           "max_pairs"}
            and all(type(x) is int and x >= 0 for x in reads.values())
            and 3000000 <= gap <= max(3000000, worst["elapsed"])
            and gaps <= count
            and (gap * 3 > frame) == (gaps > 0) == (high > 0)
            and gap * 3 // frame - 1 <= low <= high
            <= gaps * ((gap * 3 - 1) // frame), "ideal reader bounds")


def _versions(data, manifest):
    versions = data["versions"]
    env = data["suite"]["environment"]
    fields = {"compiler", "extension", "native_sha256", "numpy", "platform",
              "processor", "python", "sources_sha256", "thp"}
    require(set(env) == fields
            and env["processor"] == "AMD Ryzen 9 5950X 16-Core Processor"
            and env["thp"] == "[always] madvise never"
            and all(data[key]["environment"] == env
                    for key in REPORTS - {"lap", "timing"})
            and versions["admission"] == {
                k: manifest[k + ".json"]
                for k in ("convergence", "lapcheck", "stream")},
            "mixed study versions")
    host = versions["host"]
    require(host["affinity"] == [6] and host["smt_siblings"] == "6,22"
            and host["scheduler"] == host["nice"] == 0
            and host["os"] == "Linux" and host["kernel"] in env["platform"]
            and host["build"]["type"] == "Release"
            and host["build"]["qt"] == "ON"
            and host["build"]["profile"] == "OFF"
            and host["build"]["cache_matches_extension_directory"] is True
            and host["driver"] == "amd-pstate-epp"
            and host["governor"] == "powersave"
            and host["energy_preference"] == "balance_performance"
            and host["boost"] == "1" and host["threadpools"]
            and all(p["num_threads"] == 1 for p in host["threadpools"])
            and all(host["thread_env"][k + "_NUM_THREADS"] == "1"
                    for k in ("OMP", "OPENBLAS", "MKL")),
            "timing conditions")
    for key in ("timing", "rigs"):
        bundle = versions[key]
        sources, build = bundle["sources"], bundle["build"]
        digest = hashlib.sha256(json.dumps(sources, sort_keys=True)
                                .encode()).hexdigest()
        require(build["native_sha256"] == env["native_sha256"]
                and len(sources) == build["tracklab_file_count"] == 34
                and build["dependencies_sha256"]
                == versions["timing"]["build"]["dependencies_sha256"]
                and build["tracklab_sha256"] == digest
                and sources["tracklab/recording.py"]
                == data["stream"]["code_sha256"], "inconsistent source set")
    timing, rigs = (versions[k]["sources"] for k in ("timing", "rigs"))
    changed = {k for k in timing if timing[k] != rigs.get(k)}
    require(set(timing) == set(rigs) and changed == {"tracklab/hardpoints.py"},
            "unexplained rig version difference")


def verify(root):
    manifest = _read(root / "manifest.json")
    require(set(manifest) == FILES, "unexpected or missing report in manifest")
    for name, digest in manifest.items():
        path = root / name
        require(path.resolve().is_relative_to(root.resolve())
                and path.is_file() and _checksum(path) == digest,
                f"missing or changed file: {name}")
    data = {key: _read(root / f"{key}.json") for key in REPORTS}
    _versions(data, manifest)
    _numerics(data)
    _rigs({key: _read(root / "rigs" / f"{key}.json") for key in RIGS})
    _replay(data)
    _timing(data)
    return data


def _show(data):
    print("Report checks passed. Numerical exclusions retained:")
    print("2 x 1.5 ms fails the fixed lap and split_step.")
    print("Frozen replay yaw RMS (deg/s):")
    for key in GROUPS:
        row = data["regression"][key]
        yaw = row["yaw_rms_dps"]
        print(f"  {row['windows']} windows: brush {yaw['brush']:.3f}, "
              f"MF {yaw['mf']:.3f}, lag {yaw['lag']:.3f}")
    timing = data["timing"]
    print("Scalar 3 x 1 ms Schur. Screen = throughput and backlog only.")
    print("Workload           pooled   min   peak ms      late/total   screen")
    rows = {k: timing[k]["configurations"]["scalar3_schur"]
            for k in ("sine", "sine_repeat", "turn", "parking")}
    rows.update({f"stream_{n}": timing["stream"][k]["scalar3"]
                 for k, n in GROUPS.items()})
    long = ("endurance", "endurance_repeat")
    rows.update({k: timing[k]["continuous"] for k in long})
    for label, row in rows.items():
        free = row["free"]["throughput"]
        peak = row["paced"]["backlog_ms"]["worst_peak"]
        misses = row["paced"]["deadline_misses"]["count"]
        screen = "pass" if row["passed"] else "fail"
        print(f"{label:18} {free['pooled']:5.2f} {free['min']:5.2f}"
              f" {peak:9.3f} {misses:8}/{row['frames'] * row['runs']:<6}"
              f"  {screen}")
    for key in long:
        strict = timing[key]
        reads = strict["delivery"]["ideal_reader_120hz"]
        print(f"{key}: {strict['strict_on_time']} strict mock steps on time, "
              f"reason: {strict['mock']['stop']['reason']}.")
        print(f"  Ideal 120 Hz: {reads['min_pairs']} to {reads['max_pairs']}"
              " adjacent same-state pairs in 36,000 reads.")
    print("Private replay and timing samples are outside this bundle.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent)
    try:
        _show(verify(parser.parse_args().directory))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise SystemExit(f"Check failed: {exc}") from exc


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
