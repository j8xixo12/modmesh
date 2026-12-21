# RaceChrono driving and suspension analysis

## Development plan

The first use case is a Mazda MX-5 at Lihpao. A driver wants to know where
two laps differ, how repeatable the difference is, and how the suspension
would respond to the same recorded manoeuvre with a different setup.
Keep those questions separate. The driver comparison uses two recordings
from a session. The setup comparison uses **one** recorded input twice.

Build on the Vehicle suspension application, the RaceChrono reader and the
existing full-vehicle multibody (MBS) solver. Keep analysis available to
scripts and tests without Qt. Use the same channel definitions, units and
comparisons in the interface. System identification and a second simplified
vehicle model are outside this plan.

### What a result means

| Evidence | Examples | How to read it |
| --- | --- | --- |
| Recorded | CAN pedals, steering wheel, wheel speeds, GPS fixes | Show source, units, missing samples and quality. A logged zero can be suspect. |
| Derived | RaceChrono `calc`, integrated distance, G-G, elapsed time difference | Name the inputs, alignment and sign convention. Errors can accumulate. |
| Model estimate | Roll, pitch, suspension travel, four normal loads | Conditional on the vehicle, setup, inputs, starting equilibrium and solver. |
| Assumption | Converted tire data, grip coefficient, brake bias, steering ratio, flat road | Retain the value, origin and any changes with each run. |
| Unknown | Absolute grip reserve, actual wheel lift, lap time after a modification | Require independent measurements or a validated prediction method. |

### Eight stages

Stages 1 to 3 form the V0.1 target. Stages 4 to 8 describe future work.
Each stage has a check that must pass before relying on the next analysis.

1. **RaceChrono channels.** Read v3 and older CSV exports on one sorted,
   deduplicated time base. Keep the lap spans, source and unit of each
   channel. Include speed, acceleration, steering, yaw rate, accelerator,
   brake and clutch position, brake pressure, gear, engine and wheel speeds,
   distance and GPS quality. Preserve missing samples. Check that duplicate
   sources, missing GPS, invalid optional units and a failed replay leave
   the other recorded channels usable.
2. **Driving by lap.** Select a reference and another lap, display their
   traces over elapsed time or estimated distance, and compute the elapsed
   time difference at shared distances. Show the recorded G-G distribution,
   GPS paths where available and consistency across laps. Identify missing
   edges, gaps, incomplete laps and uncertain alignment. Check the sign of
   the delta with a known time loss, then swap the laps. Identical laps
   must give zero on their common support.
3. **Setup manager and MBS A/B.** Start from the vehicle file. Change the
   front and rear springs, ride heights, bars, dampers, stop clearances and
   vertical tire rates where the model supports them. Keep the vehicle data,
   settings, assumptions, replay window, input samples, warnings and result
   together. Restore a setup without writing to the original vehicle.
   Compare curves and numerical changes in body motion, travel and wheel
   loads. Reject different inputs and partial runs. Repeating an unchanged
   setup must reproduce its result within solver tolerance.
4. **Corners and consistency.** Define named entry, apex and exit gates on
   a reference lap. Review and adjust the gates on the map. Align by track
   position, check for ambiguous matches at nearby turns and exclude pit,
   traffic, warm-up and incomplete laps from a chosen comparison set.
   Show braking onset, peak deceleration, release and trail braking,
   minimum speed, throttle pickup, steering corrections, exit speed, line
   and segment time with the spread over repeated laps. Check gate order
   and timing against hand-marked examples. Suppress lateral line claims
   finer than the position uncertainty.
5. **Suspension and dampers.** Add per-corner shaft travel, velocity,
   compression and rebound force, velocity histograms, stop engagement,
   travel remaining, wheel unloading and load transfer by axle. Distinguish
   shaft motion from wheel motion through the linkage. Use damper and stop
   states from the solver. Check static, symmetric bump and single-wheel
   cases, force signs, units and energy dissipation. Compare to measured
   travel and gyro rates where instrumentation permits.
6. **Tires.** Start with vertical compliance, wheel loads, load variation,
   wheel speed differences and recorded acceleration demand. Compare ranges
   of plausible tire parameters and report when the order of two setups
   changes across that range. Separate wheel speed differences due to a turn
   from slip. Require measured force versus slip and load, camber effects
   and operating conditions before estimating absolute per-tire reserve.
   Check sensitivity to unknown pressure, temperature and load dependence.
7. **Virtual tests.** Use controlled inputs such as a step steer, steady
   circle, straight braking, slalom and a defined road disturbance. Keep
   speed, road, load and manoeuvre fixed for each A/B test. Verify symmetry,
   equilibrium, convergence with time step, and repeatability. Report each
   response with the exact test definition and validity range.
8. **Forward dynamics.** The existing `car.step_steer` test starts the car
   at a given speed and drives the steering rack. Its Magic Formula tires
   generate forces from slip. The car can turn without a recorded path.
   Extend this test to accept steering wheel, drive and brake histories
   and record the path in world coordinates. Validate independently
   against held-out manoeuvres, then laps, with measured uncertainties and
   a specified driver or path-following policy. Only consider predicted
   lap times after validation of the tires, road, powertrain and controls.

## V0.1 comparison rules

### Driving

Open **App > Vehicle suspension > Driving** and choose **Open log**.
Choose **Ref** and **Other** for a comparison, or **Whole log** to inspect
a recording without lap markers. Select the channel and horizontal axis.
Hover over either curve to read the nearest samples on both plots. Missing
readings appear as gaps. None of these steps requires a successful replay.

Check the source and unit next to the plot. **Driving** skips channels
with unknown scaling. The clock defaults to seconds and gear needs no unit.
Rows with the same timestamp can supply missing readings if all their
shared readings agree. A conflict keeps the earlier row in file order.
For older exports with missing units, **Log replay** reports its assumptions
about speed, acceleration, angles and rates. Verify these before comparison.

Each lap spans the first to the last retained sample with that lap number.
**Sample span (Other - Ref)** compares those durations, independently of
the distance axis. It can differ from both the time delta at the last
shared distance and the transponder time. The median and median absolute
deviation of these spans exclude repeated lap numbers (including isolated
samples), laps next to missing lap markers, laps at either file boundary
and laps with time gaps over one second. A gap across a lap change excludes
both adjacent laps from this statistic. When a lap number repeats, the
selectors in **Driving** and **Log replay** label each part in time order.
Review pit and traffic laps before interpreting this measure of consistency.

Use the same distance source for both laps. An integral of speed drifts
with speed error, wheel slip and tire circumference. The exported distance
can also differ from the driven length. State the source, show both lengths
where available and provide a time view if distance is unreliable. Do not
stretch a lap to the length of another or extrapolate beyond shared data.
At distance `s` the time delta is `t_other(s) - t_reference(s)` in seconds.
A positive delta means the other lap arrived later at that estimated
distance. Different lines can reach the same distance at different places.

**Speed integral** prefers CAN speed, then GPS speed. A series takes
precedence over a single reading. When several speed channels are available,
the **Speed** selector changes the speed trace and its integral for both
laps together. It does not change the input of **Log replay**. Integration
uses the trapezoidal rule. A missing endpoint, a gap over one second or a
stationary interval can make distance ambiguous. **Elapsed time** remains
available. Compare the reported lengths before interpreting a time delta.
The log distance discrepancy is relative to the speed integral.

Check the GPS accuracy and update rate when supplied. **GPS paths** uses
valid exported positions after removing consecutive repeats. A position
held across a lap boundary appears in both laps. The 3D map
reduces these to roughly one point every two metres. A dense CSV can
contain interpolated positions between low-rate fixes. A line overlay then
provides context only. G-G shows the recorded acceleration distribution;
its outer samples depend on the driver, sampling and sensor orientation.
Retain the logged signs for raw plots and show the replay's axis and
steering corrections separately. Check brake pressure against pedal
position and strong deceleration. Flag suspicious zeros and missing data;
do not reconstruct pressure from acceleration.

Brake time counts pedal readings above 0%, and high accelerator time
counts readings above 95%. Hold each reading until the next valid sample
only when at most one second separates them. The denominator is the
covered time. A throttle position channel need not follow the pedal.
The pressure check counts zeros with the brake pedal pressed and logged
longitudinal acceleration below -0.6 g, using the recorded sign.

### Setup

1. Select the vehicle. In **Driving**, choose **Use ref in replay**, or
   set a time window directly in **Log replay**.
2. Choose **Calculate motion**, then **Setup A/B > Keep as A**.
3. Change one setting in **Setup**. Replay the same selection. Choose
   **Keep as B** and select the model response.
4. Inspect the input differences first. The change is **B minus A**, in
   the displayed units. **Apply A** restores the baseline for the next
   change. **Reset to vehicle** uses the current vehicle and its edits.

Both slots are in memory per vehicle. The replay keeps the full precision
of unedited vehicle settings even if the controls show rounded values.
Applying settings leaves the log, time window and model files untouched.
Later edits leave the saved settings and curves intact. A cancelled,
failed, stopped or clipped replay cannot replace a slot. Select a shorter
supported window if needed. A window starting or ending inside a gap over
one second is clipped even when the CSV has no rows in that gap. Replacing
or removing the saved log invalidates the comparison. The saved settings
remain available to inspect and apply. Reopen the CSV and repeat both runs.
The comparison checks the file path and revision, requested window,
sources, device orientation, rig yaw stiffness, driving samples and output
time grids. If the vehicle model also changed, review that change before
attributing any difference to a setup field.

The replay starts in equilibrium at the first acceleration sample. Body
angles and wheel travel relative to that state can hide a static offset.
Use the same lead-in and time window for both setups. Hold the recorded
times, longitudinal and lateral acceleration, steering input when used,
and speed for lateral support fixed. The model assigns lateral force in
proportion to normal load and splits longitudinal force by brake bias or
drive split. It uses mean speed for lateral damping. A friction warning
does not clip the imposed demand. The tire slip curve cannot change the
prescribed acceleration or the recorded line.

Starting in a turn applies the first recorded acceleration and steering
input immediately. If the first equilibrium solve fails, a half-load pose
can seed another attempt at full load. This adds no time to the replay.
The rig restrains yaw with the same torsional stiffness as the steady-turn
test (1,000,000 N m/rad) throughout the replay. This keeps the chassis
aligned with the acceleration axes while wheel loads redistribute. Roll,
pitch and heave remain free. Under combined braking or drive and cornering,
the rig can carry a substantial yaw moment. **Messages > Show information**
and the saved setup show the largest absolute fixture moment at the output
samples. It cannot establish the car's yaw response or handling balance.
Recalculate both setups when comparing with results from an earlier rig.

The application and `SuspensionSession.run_log_replay` use the front
brake and drive shares in the vehicle file unless explicitly overridden.
When absent, the assumptions are 65% front braking and rear-wheel drive.

Check the speed source in the replay. Its default is the first usable
measured speed column in file order, which can differ from the CAN speed
used for lap distance. Replay needs at least two finite readings at distinct
times and uses a calculated source only if necessary. Without speed,
lateral support assumes 20 m/s. Missing longitudinal acceleration defaults
to zero. Without a steering ratio or steering angle, the wheels stay
unsteered. Replay checks acceleration signs against the speed derivative
and the turn rate from GPS bearing. It computes rates on the observations,
then interpolates them onto faster log rows within each continuous segment.
An export may repeat a held reading or record a new reading with the same
value. Replay treats adjacent repeats as held values and equal readings
separated by blank rows as separate updates. A gap over one second between
updates breaks the segment even if every intervening row repeats the last
value. Replay does not extend the last slope into a tail of repeated values.
An isolated observation or a constant reference cannot establish a sign.

Replay checks the sign of the steering wheel angle against lateral
acceleration. It estimates the straight-ahead offset only if the
low-acceleration samples include turns in both directions at speed. A
steady turn alone cannot establish the steering zero. The driver plots
keep the original data in each case.

Treat a simulated zero normal load as a model warning. The replay still
applies the prescribed longitudinal force split and lateral damping when
one wheel unloads. Interpret the response during such intervals with
caution. Never conclude that the real wheel lifted or that a setup will
be faster.

The tire vertical rate is an independent assumption in N/mm. A pressure
setting needs a measured relationship to that rate. The **rigid tires** option
approximates rigidity by multiplying the vertical rate and damping by 20.
The saved setup shows the original rate and the multiplier separately.
A click number needs a measured force-velocity map for the specific
damper. Between measured clicks the model interpolates forces. A fractional
click is an interpolation, even if the physical adjuster has only whole
steps. Matching bump and rebound clicks retain the whole curve, including
any measured force at rest. Without a map, changing a low-speed slope
scales the corresponding side of the curve. An existing curve with a zero
low-speed slope cannot be scaled to a positive slope. Independent bump and
rebound adjustments require both directions of shaft speed and zero force
at rest. If the curve already passes through the origin between samples,
the solver gets an explicit point there so changing one side leaves the
other unchanged.
These changes cannot prescribe a manufacturer's click setting.

### Compare setups without Qt

Run this example from the repository root with the multibody extension.
It works with `BUILD_QT=OFF`. For a Qt build on a machine without a display,
set `QT_QPA_PLATFORM=offscreen` before starting Python.

The example uses a synthetic slalom and the bundled coilover car. Only the
front tire vertical rate changes. The output is the largest absolute
change in modeled front left wheel load, in kN.

```python
from solvcon.apps import suspension

session = suspension.SuspensionSession(suspension.load())
store = suspension.ResultStore()
car = "coilover_car"
log = "tests/data/multibody/racechrono_synthetic/session_v3.csv"
setup = session.vehicle_setup(car)
base = setup["front"]["tire_rate"]
for slot, rate in (("A", base), ("B", base + 20)):
    setup["front"]["tire_rate"] = rate
    run = session.run_log_replay(car, log, start=0, length=2, setups=setup)
    if not run["completed"]:
        raise ValueError(run["message"])
    store.put(car, run)
    store.pin(car, slot)

a, b, delta = store.responses(car)["load_fl"]
print(abs(delta.values).max(), delta.unit)
```

`pin` rejects a partial or clipped replay and checks that the CSV is
still present and unchanged. `pair` and `responses` check both saved inputs
and the current file revision. `store.summary(car, "A")` returns the
assumptions and warnings to check alongside the result.

### Acceptance and evidence

- In automated tests use synthetic CSVs and bundled vehicles only. Cover
  missing channels, duplicate timestamps, long gaps, questionable pressure,
  different lap lengths, sign and unit conversion, and a log lacking the
  accelerations needed for replay.
- Exercise the actual window, including background work, vehicle changes,
  stale inputs, a failed run, replacement of a slot and restoration of a
  setup. Check that changing the input window or samples blocks A/B.
- Locally inspect an MX-5 session at Lihpao. Repeat a short segment with a
  single change to front rebound, tire rate or bar rate. Verify the input
  arrays and report the size and units of response differences. Keep
  private logs and third-party vehicle assets out of the repository.
- With no roll/pitch gyro, suspension travel or tire temperature and
  pressure data, record the remaining validation gaps. A successful run
  verifies the workflow; it cannot validate those model outputs.

<!-- vim: set ft=markdown ff=unix fenc=utf8 et sw=2 ts=2 sts=2 tw=79: -->
