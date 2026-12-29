# MX-5 dry asphalt study: offline checks

Unpack this directory and run `python3 -B check_results.py` (Python 3.10+).
No extension, network access, driving logs, game assets or GUI are needed.
The manifest detects accidental file changes. It is not a signature. The
checker recomputes verdicts from summaries. It cannot replay unpublished
trajectories or reproduce the original host timing from those summaries.
For the optional figure, run `python3 -B plot_results.py . overview.png`
with Matplotlib available. Use a new output path. The plotting script runs
the same checks first.

* `suite.json` contains 29 synthetic runs, geometry and matrix checks.
  `convergence.json` compares four configurations with 0.25 and 0.125 ms
  reference steps in 16 cases. `stress.json` adds two spin starts and a
  sharp material transition. `lapcheck.json` separates fixed commands from
  feedback. `lap.json` describes the scalar three-step feedback lap.
* Each publication covers 3 ms. `scalar3` uses three 1 ms RK4 steps with
  scalar wheel speeds. `explicit2` uses two 1.5 ms steps with four explicit
  spinning bodies. `_dense` is the full augmented solve. `_schur` eliminates
  intermediate variables and recovers all reactions. The shorter step passes
  the fixed lap and the sharp split; the longer one fails both.
* `rigs/` contains the dry-tire, high-speed, handling, skidpad, differential
  and suspension checks. The drawing uses mm; the coordinate table uses m.
  All geometry and unmeasured parameters are research assumptions.
* `regression.json` scores the frozen 2 s replay. `stream.json` tests
  numerical convergence when commands consume only available samples every
  6 ms for 1.998 s. Both historical replays use steering and equivalent
  braking in neutral. `original_matched` is an overlapping subset of `all`.
  The reports contain group statistics only.
* `timing.json` contains separate groups for each workload. The original
  sine block may include interference from one metadata check on the same
  CPU. `sine_repeat` repeats all 192 runs in the same order. Keep the two
  blocks separate. `dense_over_schur` is a ratio of free-running wall
  times, paired by round. A value above one favors Schur.
* `all_on_time` requires zero late finishes. `passed` requires minimum free
  throughput of 1.25 times real time, peak backlog at most 8.33 ms and final
  backlog at most 3 ms. Short blocks suspend cyclic garbage collection.
  `endurance` and `endurance_repeat` each cover 100,000 releases with
  cyclic GC enabled. `gc_collections` counts actual collections by generation.
  Only mock input and output were used. The strict loop stops at the first
  deadline reached or exceeded. Its on-time prefix is a separate trial.
* `delivery` splits the longest release-to-finish time into start lag and
  elapsed wall time during service. CPU time is measured inside service.
  Do not add it to the wall time. A late finish can follow short service
  when a tick starts late. The count of services over 3 ms plus the count
  of late ticks with service at most 3 ms equals the total late finishes.
  Start times and CPU times are separate diagnostics, not additional misses.
  These clocks cannot by themselves attribute delays to the OS or to GC.
* `ideal_reader_120hz` asks how often two consecutive reads would see the
  same publication. Start from the initial pose. Read the latest state whose
  simulation time and completion time have both arrived. For each possible
  starting phase, take 36,000 reads in [0, 300 s). Report the minimum and
  maximum over phases. This model omits interpolation, buffering, rendering
  and scanout. It does not measure actual dropped frames.
* `versions.json` links the aggregate reports to software and measurement
  conditions. The hardpoint drawing was revised after timing. The vehicle
  and solver inputs were unchanged. Personal traces, raw clocks and build
  artifacts stay outside this package.

The engineering thresholds test numerical consistency. Real vehicle accuracy,
production controller calibration and physical device latency remain open.

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
