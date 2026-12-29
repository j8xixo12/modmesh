"""Check consistency of the public paired aggregate."""

import argparse
import json
import math
from pathlib import Path


METHODS = ("base", "rear_bar", "front_spring")
CHANGED = METHODS[1:]
LEVELS = ("3", "12", "24")
PAIRS = ("3_vs_12", "3_vs_24", "12_vs_24")
LIMITS = dict(yaw_dps=0.05, speed_m_s=0.02, force_n=25.0,
              spin_rad_s=0.25, position_m=0.001)
PEAKS = (*LIMITS, "steering_nm", "engine_rpm", "travel_m", "brake_nm",
         "brake_work_j", "brake_step_work_j")
RMS = ("rear_load_rms_n", "front_load_rms_n", "roll_rms_deg",
       "pitch_rms_deg", "yaw_rms_dps")
METRICS = (*RMS, "front_peak_travel_mm", "rear_peak_travel_mm",
           "minimum_load_n", "steering_rms_nm", "exit_speed_m_s")
SWITCHES = ("pressure_dumps", "mode_changes_from_base",
            "changes_under_pressure", "affected_windows", "lifts")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(value, names, where):
    require(type(value) is dict and set(value) == set(names),
            f"{where}: unexpected fields")


def number(value, where, minimum=None):
    require(type(value) in (int, float) and math.isfinite(value),
            f"{where}: expected finite number")
    require(minimum is None or value >= minimum, f"{where}: out of range")


def count(value, where, maximum):
    require(type(value) is int and 0 <= value <= maximum,
            f"{where}: invalid count")


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def stats(value, where):
    fields(value, ("mean", "between_lap_sd", "leave_one_lap_out",
                   "positive_laps", "positive_windows", "negative_windows"),
           where)
    number(value["mean"], where)
    number(value["between_lap_sd"], where, 0)
    bounds = value["leave_one_lap_out"]
    require(type(bounds) is list and len(bounds) == 2, f"{where}: bounds")
    for x in bounds:
        number(x, where)
    require(bounds[0] <= bounds[1]
            and (bounds[0] <= value["mean"] or close(bounds[0], value["mean"]))
            and (value["mean"] <= bounds[1]
                 or close(value["mean"], bounds[1])), f"{where}: bounds")
    count(value["positive_laps"], where, 5)
    count(value["positive_windows"], where, 22)
    count(value["negative_windows"], where, 22)
    require(value["positive_windows"] + value["negative_windows"] <= 22,
            f"{where}: sign counts")
    require(value["positive_laps"] <= value["positive_windows"],
            f"{where}: positive support")
    require(5 - value["positive_laps"] <= 22 - value["positive_windows"],
            f"{where}: lap support")
    mean = value["mean"]
    require(value["positive_laps"] != 0 or mean <= 0,
            f"{where}: positive lap mean")
    require(value["positive_windows"] != 0 or mean <= 0,
            f"{where}: positive window mean")
    require(value["negative_windows"] != 0 or mean >= 0,
            f"{where}: negative window mean")
    require(value["positive_windows"] != 22 or mean > 0,
            f"{where}: positive window mean")
    require(value["negative_windows"] != 22 or mean < 0,
            f"{where}: negative window mean")
    require(value["positive_laps"] != 5 or mean > 0,
            f"{where}: positive lap mean")


def check(data):
    """Raise ValueError if the released aggregate is inconsistent."""
    fields(data, ("windows", "laps", "frames", "releases", "score_first",
                  "settings", "levels", "limits", "checks",
                  "valid_reference", "admitted", "effects", "primary",
                  "exploratory_pedals"), "root")
    for key, expected in (("windows", 22), ("laps", 5), ("frames", 1332),
                          ("releases", 666), ("score_first", 167)):
        require(type(data[key]) is int and data[key] == expected, key)
    require(data["levels"] == [3, 12, 24]
            and all(type(n) is int for n in data["levels"]), "levels")
    fields(data["settings"], METHODS, "settings")
    factors = ("front_spring", "rear_spring", "front_damper", "rear_damper",
               "front_bar", "rear_bar")
    for method in METHODS:
        setting = data["settings"][method]
        fields(setting, factors, method)
        for factor in factors:
            expected = (1.25 if method == factor == "rear_bar" else
                        1.2 if method == factor == "front_spring" else 1.0)
            number(setting[factor], factor)
            require(setting[factor] == expected, f"{method}: {factor}")
    fields(data["limits"], LIMITS, "limits")
    for key, expected in LIMITS.items():
        number(data["limits"][key], key)
        require(data["limits"][key] == expected, key)
    for name, expected in (("valid_reference", True), ("admitted", 22)):
        fields(data[name], METHODS, name)
        for method in METHODS:
            value = data[name][method]
            require(type(value) is type(expected) and value == expected, name)
    fields(data["checks"], PAIRS, "checks")
    for pair in PAIRS:
        fields(data["checks"][pair], METHODS, pair)
        for method in METHODS:
            item = data["checks"][pair][method]
            fields(item, ("count", "passed", "failures", "peak",
                          "abs_differing_samples", "abs_with_pressure"), pair)
            require(type(item["count"]) is int and item["count"] == 22
                    and type(item["passed"]) is int and item["passed"] == 22
                    and item["failures"] == {}, f"{pair}: status")
            require(type(item["failures"]) is dict, f"{pair}: failures")
            require(type(item["abs_differing_samples"]) is int
                    and item["abs_differing_samples"] == 0
                    and type(item["abs_with_pressure"]) is int
                    and item["abs_with_pressure"] == 0, f"{pair}: modes")
            fields(item["peak"], PEAKS, pair)
            for key, value in item["peak"].items():
                number(value, key, 0)
                if key in LIMITS:
                    require(value < LIMITS[key], f"{pair}: {key}")
    fields(data["effects"], LEVELS, "effects")
    for level in LEVELS:
        effect = data["effects"][level]
        fields(effect, ("means", "changes", "separation", "switches"), level)
        fields(effect["means"], METHODS, "means")
        fields(effect["changes"], CHANGED, "changes")
        fields(effect["separation"], CHANGED, "separation")
        fields(effect["switches"], METHODS, "switches")
        for method in METHODS:
            means = effect["means"][method]
            fields(means, METRICS, "means")
            for key, value in means.items():
                number(value, key, 0 if key != "exit_speed_m_s" else None)
            switch = effect["switches"][method]
            fields(switch, SWITCHES, "switches")
            for key, value in switch.items():
                if key == "lifts":
                    require(type(value) is int and value >= 0, key)
                elif key == "pressure_dumps":
                    count(value, key, 666 * 22 * 4)
                else:
                    count(value, key, 22 if key == "affected_windows"
                          else 22 * 1333 * 4)
            changes = switch["mode_changes_from_base"]
            affected = switch["affected_windows"]
            require(switch["changes_under_pressure"] <= changes
                    and affected <= changes <= affected * 1333 * 4,
                    "switch support")
            if method == "base":
                require(changes == 0, "base switches")
            for key in ("mode_changes_from_base", "affected_windows", "lifts"):
                require(switch[key] == data["effects"]["3"]["switches"][
                    method][key], f"{method}: {key} across levels")
        for method in CHANGED:
            changes = effect["changes"][method]
            fields(changes, METRICS, "changes")
            for key, value in changes.items():
                stats(value, key)
                delta = (effect["means"][method][key]
                         - effect["means"]["base"][key])
                require(close(value["mean"], delta), f"{key}: delta")
            sep = effect["separation"][method]
            fields(sep, ("yaw_difference_rms_dps", "end_separation_m"),
                   "separation")
            for key, value in sep.items():
                number(value, key, 0)
    primary = data["primary"]
    fields(primary, ("metric", "setting", "screen_n",
                     "max_window_refinement_n", "passed"), "primary")
    number(primary["screen_n"], "screen")
    number(primary["max_window_refinement_n"], "refinement", 0)
    require(primary["metric"] == "rear_load_rms_n"
            and primary["setting"] == "rear_bar"
            and primary["screen_n"] == 25.0
            and primary["passed"] is True, "primary")
    result = data["effects"]["24"]["changes"]["rear_bar"]["rear_load_rms_n"]
    previous = data["effects"]["12"]["changes"]["rear_bar"]["rear_load_rms_n"]
    spread = primary["max_window_refinement_n"]
    require(result["positive_laps"] == 5 and result["mean"] >= 25
            and result["mean"] > spread
            and abs(result["mean"] - previous["mean"]) <= spread + 1e-9,
            "primary screen or refinement")
    pedals = data["exploratory_pedals"]
    fields(pedals, ("threshold", "other_frames", "brake", "gas"), "pedals")
    number(pedals["threshold"], "threshold")
    require(pedals["threshold"] == 0.05, "threshold")
    total = 22 * (1333 - 167)
    count(pedals["other_frames"], "other frames", total)
    for phase in ("brake", "gas"):
        item = pedals[phase]
        fields(item, ("frames", "changes", "under_100ms"), phase)
        count(item["frames"], phase, total)
        require(item["frames"] % 2 == 0, f"{phase}: frame parity")
        count(item["under_100ms"], phase, 22)
        short = item["under_100ms"]
        require(item["frames"] >= short * 2 + (22 - short) * 34
                and item["frames"] <= short * 32 + (22 - short) * 1164,
                f"{phase}: duration support")
        fields(item["changes"], CHANGED, phase)
        for method in CHANGED:
            fields(item["changes"][method], RMS, phase)
            for key, value in item["changes"][method].items():
                stats(value, f"{phase}: {key}")
    require(pedals["other_frames"] + pedals["brake"]["frames"]
            + pedals["gas"]["frames"] == total, "pedal total")


def read(path):
    """Load and validate a public aggregate."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream, object_pairs_hook=unique_pairs)
    check(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path,
                        default=Path(__file__).with_name("summary.json"))
    args = parser.parse_args()
    try:
        read(args.path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Invalid aggregate: {exc}\n")
    print("Aggregate consistency checks passed; raw runs were not verified.")


if __name__ == "__main__":
    main()


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
