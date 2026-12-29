# MX-5 suspension changes with fixed driver inputs

Open `suspension.png` for the two comparisons. The rear bar and the front
springs both reduce roll in this model. The changes in rear load imbalance
have opposite signs. Neither test measures real-car speed or handling.

## Check this package

Extract into a fresh directory and run `python3 -B check_paired.py` there.
This needs Python 3.10+ and the standard library. It checks the aggregate
schema, counts, numerical limits, differences of means, direction counts,
primary screen, and pedal totals. To check that the five files still match
the supplied manifest, run `sha256sum -c SHA256SUMS` on Linux. This checks
for accidental edits. It cannot authenticate the origin of the results.

With Matplotlib installed, `python3 -B plot_paired.py summary.json redraw.png`
regenerates the figure after validation. Choose a new output path.
The package excludes individual runs, driving commands, timestamps, routes,
personal identifiers, vehicle packages and binaries. An independent replay
requires the private inputs and the local build.

## What changed?

The 1,066 kg hybrid uses a street tire model and candidate Cup suspension
rates on flat dry asphalt. Each B starts from the same baseline A:

* `rear_bar`: rear torsional rate 330 to 412.5 N m/rad, up 25 percent.
* `front_spring`: front spring rate 87.56 to 105.08 N/mm, up 20 percent.
  Recomputing preload maintains the same starting pose and wheel loads.

Each window uses recorded launch speed and engine rpm. The car starts
straight with zero sideslip and zero hydraulic pressure. Steering follows
the training sign and zero offset. Both pedal percentages are divided by
100. The latest sample available every 6 ms drives two 3 ms publications,
with a fixed gear and a fully engaged clutch. Steering and pedals match at
every step. Path, brake pressure and ABS mode can diverge between setups.

## Reading summary.json

Each collection comprises 22 windows from five laps, three suspensions and
three integration settings. Every run contains the launch and 1,332 steps.
Before export the local tool compares the two collections byte for byte:
telemetry, state checks and summary for all 198 runs. The report uses one
collection. Repeating the calculations adds no independent observations.

* `effects.24` is the primary result. The step counts 24 and 12 correspond
  to 0.125 and 0.25 ms with explicit spinning bodies and an augmented solve.
  Level 3 uses 1 ms, scalar wheel speeds and a Schur solve. `checks` compares
  each suspension to itself at different resolutions. `limits` contains the
  strict peak discrepancy thresholds. ABS mode and cumulative lift and
  landing counts must also match at each publication.
* Score indices 167 through 1,332 inclusive, 0.501 to 3.996 s. Compute
  each metric separately for A and B. The front and rear load scores are
  RMS of right minus left normal force. Roll and pitch are relative to
  launch. Peak travel uses the greatest absolute change on either side
  since launch. For each contrast, average B minus A within each lap and
  then give each lap equal weight. The between-lap SD uses divisor four.
  The two leave-one-lap-out limits are the extreme means after removing
  one lap at a time. They describe sensitivity to the five recorded laps.
* `primary` screens the rear bar's effect on the rear load score. Require
  valid fine references, five positive lap means, at least 25 N overall
  and an effect larger than the largest per-window change on halving the
  fine step. The other responses are descriptive. `separation` contains
  RMS of paired yaw-rate differences and final horizontal distance. A
  difference of two RMS scores can be negative; RMS of differences cannot.
* `switches` counts ABS mode disagreements with A across wheels and
  publications, also counting how many windows have a disagreement.
  `pressure_dumps` counts wheel samples in dump mode under positive pressure
  at controller updates. The driver holds the same pedals in both runs.
* `exploratory_pedals` keeps samples where exactly one pedal exceeds 5%.
  Other samples remain in the full scores. Each pedal group uses the same
  lap weighting. A short group can contribute as much as a long one within
  a lap. Steering, speed and earlier control history also vary between groups.
  These contrasts cannot isolate a causal effect of applying throttle.

Numerical agreement does not establish tire calibration, suspension geometry,
pedal mapping, controller accuracy, or physical device timing.

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
