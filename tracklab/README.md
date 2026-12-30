# MX-5 dry asphalt study

This is a local research checkout based on solvcon `e6275ad`. The original
checkout and its driving logs are separate. No game installation, vehicle
package, network service, controller or actuator is needed for the synthetic
examples.

## Start in Pilot

Run these commands from this checkout. `tracklab/lab` changes to its root
before resolving arguments. Use absolute paths for files elsewhere. It uses
the existing user-space Python 3.13 toolchain when available, or the prefix
in `PREFIX`. The following command builds and starts this checkout's Qt
application:

```sh
tracklab/lab pilot
```

Choose **App > Vehicle suspension**. **Log replay > Calculate motion** uses
recorded accelerations and the selected vehicle. **Log replay > MX-5 A/B...**
drives two copies of the frozen Lihpao research model with the same CAN
commands. **MX-5 simulation** opens the separately configurable research
chassis. Neither MX-5 comparison changes the vehicle selected in Setup.
Setup and Log replay keep separate dock widths during a session. At narrow
widths the analysis panel occupies the bottom right corner to avoid covering
the properties. **Reset workspace** restores the default dock positions and
widths.

### Compare a CSV segment in Log replay

1. Choose **Open log...** and a local RaceChrono v3 CSV. A/B needs
   `timestamp`, `elapsed_time` (s) and CANbus `speed` (m/s),
   `steering_angle` (deg), `accelerator_pos`, `brake_pos`, `clutch_pos`
   (percent) and `gear`. GPS is optional. Select a lap or enter a start and
   duration. An active Shift+drag selection on a current replay takes
   precedence. After replacing the CSV, reselect the range.
2. Open **MX-5 A/B...** directly. Shift+drag either preview or edit **CAN
   from** and **For** (0.006 to 60 s). Check the reported duration and
   pre-roll. A rolling start requires a forward gear, clutch engaged,
   brakes released and nearly straight steering. Launch rpm comes from
   CAN speed, rear rolling radius and gearing. The model can use up to
   12 s of earlier commands. The displayed interval retains any separation
   accumulated during that time.
3. Set B's **Rates** and **Alignment** and click
   **Run A/B**. For an optional zero-difference check, try **Match A**
   on a short selection.
   Enter a percentage of A, e.g. `35` for 35% or `175.25` for 175.25%.
   Press Enter to apply each edit. Both cars use the last available command
   every 6 ms, held for two 3 ms frames. The summary reports any
   shorter tail omitted. A and B run in parallel and synchronize every
   3 ms. Progress includes only frames completed by both cars. Each run
   recomputes both cars, even when only B changed. The speedup depends
   on available CPU cores. For example, 1.2 s of pre-roll and a 3 s
   selection require 4.2 s of simulation per car. The solve can take much
   longer than playback. The remaining time estimate includes pre-roll.
   Use **Cancel** to stop without publishing a partial result.
4. In **Compare A/B**, click **Roll / pitch** below the path to overlay
   both cars' body angles at the current cursor. The absolute peaks for A
   and B can occur at different times. `Go to max |B-A|` finds the largest
   difference at a common time for that channel. **Plot B-A** shows the
   signed difference. Look for steering or braking in the input plots:
   a short, nearly straight run may show little roll even with much softer
   springs. The paths can also overlap at the scale of the whole segment.
5. Click a path or plot to seek. **Go to max gap** finds the largest
   simultaneous horizontal separation. **Inspect A wheels** or
   **Inspect B wheels** opens the same frame and CAN clock.
   **Tire model & curves** shows both axles'
   parameters. The steady one-contact bench leaves both cars unchanged.
   **Back to Log replay** restores the previous workspace.

In both A/B tools, **Alignment** shows design angles in degrees. Edit
**B - A** to change both sides of an axle symmetrically. Hybrid and Cup
start with 8 degrees of front caster, -2 degrees of camber on both axles
and 0.02 front and 0.09 rear toe-in per wheel. Enter -0.50 for front
camber to give B -2.50 degrees. Street retains its separate alignment.
Positive camber tips the wheel top outward (front and rear, +/-4 degrees).
Positive caster moves the top of the front steering axis rearward
(+/-3 degrees). Positive toe points each wheel inward (front and rear,
+/-1 degree per wheel). Enter up to two decimal places. Presets reset
all five deltas to zero.

These are model limits, not measured adjustment ranges. The model rotates
upright attachments around the wheel center and shifts the upper ball joint
to set caster. Chassis pivots stay fixed. Link lengths, rolling speeds and
static wheel loads can change. A and B retain the same launch speed, engine
rpm and driver commands. Older six-rate saves restore with zero deltas.

**Rates** takes finite percentages with up to two decimal places.
Springs must be positive (minimum entry 0.01%). Zero is valid for linear
damping and anti-roll bar stiffness. It sets that coefficient to zero and
keeps the hardware mass. The model recalculates spring preload to keep
the same initial ride height. Rate-only changes preserve initial wheel
loads, geometry and travel stops. Halving all six rates need not
double a peak angle or wheel travel. Large changes can reach a travel
stop, produce unrealistic motion or cause a numerical failure. Check the
result for each configuration before drawing conclusions.

To reproduce the synthetic screenshots, open `synthetic-slalom.csv` from
the local `log-ab-synthetic` folder. Select lap 1 and open **MX-5 A/B...**.
Set **CAN from** to `0.141268` s and **For** to `1.574931` s. Choose
**Rear bar +25%** and **Run A/B**. The last complete command ends at
1.572 s of segment time. Select **Body: roll** and **Tire forces: lat.
force FR**. Check **Plot B-A** on the force plot, then click
`Go to max |B-A|` below it. At 0.651 s the right front lateral force
changes by -0.01659 kN. **Inspect B wheels** opens that frame at CAN time
0.792268 s. Return to **Compare A/B** and click **Go to max gap**. The
cars are farthest apart at 1.572 s (0.331 mm). Scroll over the two end
markers to zoom in. Double-click the path to fit the whole segment again.

To see how the body moves, keep that same interval and set all six **B / A**
fields to `50`. Run again, click **Roll / pitch**, then click
`Go to max |B-A|` on the roll plot. At 0.666 s the roll difference is
+0.5644 degrees. The largest horizontal gap over the run is just 19.6 mm.
Both numbers come from the synthetic example.

`tracklab/calibrated.py` fixes the hybrid chassis, drive, steering, brakes
and axle curves for this comparison. Both cars use explicit wheel bodies,
a dense solve, 24 RK4 substeps per 3 ms frame and three contact stations
per tire. The 20 ms brake build and 80 ms release times are effective
model parameters. They do not measure the hydraulic response of the car.
The configurable simulation below has its own defaults.

The cars run open loop on flat dry pavement. GPS and measured responses
are overlays only. Recorded wheel speeds appear only as the mean, minimum
and maximum of all four. Individual wheel forces, slip, temperatures,
pressures and wear are simulated. The thermal coefficients remain research
assumptions. A smaller model response does not establish a faster lap.

On Linux, opening a CSV disables memory dumps and sets an owner-only file
mask in Pilot and its CSV reader. Protection lasts until the processes
exit. A/B requires Linux. Keep real logs, paths, captures and individual
segment results local.

### Use the configurable MX-5 simulation

Choose **MX-5 simulation** in the analysis dock. **Back to setup / log**
returns to the selected vehicle, map, analysis and paused CSV replay.

1. In **Fixed driver A/B**, select **Same as A** and **Run comparison**.
   Start with the synthetic example. All differences should be zero. Try
   **Rear bar +25%**, rerun and move the cursor. **Inspect A** or **Inspect B**
   opens **Wheel replay** at that sample.
2. The top row sets the profile, force law, contact sampling and **Tire
   heat** for both cars and **Drive**. Open **Model** for the other settings,
   including effective rolling radius, rim spring, brake bias, ABS, KPC,
   differential, elastic driveline, temperatures and cold tire pressure.
   A change invalidates results made with different settings.
3. **Tire curves** compares all four force laws at a single steady contact.
   Sweep longitudinal slip or slip angle at a prescribed load, speed and
   camber. With heat enabled, **Manual** holds the selected law at specified
   tread, carcass and gas temperatures and wear. **Reset** restores its
   initial state. These overrides apply only to this bench. The plotted
   lines connect 61 samples. The markers and force readouts use a fresh
   solve at the exact **Cursor** value. Near a force peak a marker can
   differ visibly from the line between samples.
4. **Vertical rig** compares a single point with three stations over a
   prescribed bump. It uses the chosen axle's nominal radius, stiffness and
   damping. The independent damper experiment is described below.
5. In **Drive**, pick A or the current B edits, RK4 step, scalar spin or
   explicit wheel bodies, and Schur or dense solve. **Maneuvers** offers
   19 synthetic cases. Each defines its own road and launch; `lock` turns
   ABS off and `kpc` turns KPC on. **Closed-loop lap** steers around a
   synthetic stadium. Its driver reacts to the car, so controls can differ
   between laps. Use A/B for identical inputs.
6. After a successful drive, inspect or save its capture. A cancellation
   or failed health check leaves no exportable drive. In **Wheel replay**,
   **Open local NPZ...** loads a saved capture in place. The original
   **Open simulation...** button still opens a separate preview.

## Run a lap from the command line

```sh
tracklab/lab build BUILD_QT=ON BUILD_PATH_EXT=_qt INSTALL_PUI=OFF NPROC=4
tracklab/lab lap --scalar --telemetry lap.npz --output lap.json
tracklab/lab view --check lap.npz
tracklab/lab view lap.npz
tracklab/lab run turn --scalar --law dry --stations 3 --thermal \
    --effective-radius --rim --telemetry turn-hot.npz
```

Each output path must be new. The NPZ contains the initial state and every
3 ms publication. The lap time in the JSON is measured between interpolated
gate crossings, so the file duration includes a short lead-in and run-out.
For a shorter run, use `tracklab/lab run turn --scalar --telemetry turn.npz`.
`tracklab/lab dashboard --duration 10` runs a synthetic closed loop. The
dashboard and viewer have no physical output.

The viewer accepts a numeric NPZ of up to 60 seconds (20,001 rows) and
32 MiB both on disk and uncompressed. It reports the start time separately.
Both Pilot NPZ buttons require Linux process protection before reading the
file, including for synthetic files. On Linux `view` and `view --check` use
the same protection. On other platforms use the command-line viewer only
with synthetic files. See **Local RaceChrono controls**.

* Space toggles playback. The arrow keys move by one publication. Click a
  plot to seek, drag across it to select an interval, or restore the full
  interval. The cursor, readouts and chassis share the same sample.
* Drag the chassis to rotate it. Double-click to reset. Hide the body to
  identify the wheels and read each load in kN. This schematic uses the
  published pose and wheel centers. It omits the legacy model's linkages.
* The suspension preset shows normal force, bump travel and friction use.
  The other presets cover tire forces, contact speeds, normalized elastic
  deflections, controls, powertrain and handling. Plot selectors show units.
* A heated capture adds **Tire thermal** (tread, carcass and gauge pressure)
  and **Gas, wear and grip**. Scroll the readings for all four wheels. The
  extra decimal places help resolve small numerical changes.
* `steer_rad` is the handwheel command. `heading_rad` is the heading of each
  wheel. `slip_x` and `slip_y` describe the elastic state. For contact slip
  speeds use `slip_vx_m_s` and `slip_vy_m_s`. Friction use is the magnitude of
  the force in the tire plane divided by the current capacity. A lifted
  wheel is marked separately. Each wheel array is ordered FL, FR, RL, RR.

## Tune the suspension with fixed controls

```sh
tracklab/lab tune
tracklab/lab tune --front-spring 1.20
tracklab/lab tune --front-camber -0.50 --rear-camber -0.25 --caster 0.5 \
    --front-toe -0.05 --rear-toe 0.05
tracklab/lab tune --profile hybrid --law dry --stations 3 --thermal \
    --effective-radius --rim --cold-kpa 200 --tire-c 25 --verify
tracklab/lab tune --rear-bar 1.12 --rear-damper 1.05 --verify \
    --save "$HOME/Documents/synthetic-pair"
tracklab/lab tune --resume "$HOME/Documents/synthetic-pair"
```

The first command opens a synthetic braking, turning and acceleration
example. A uses the selected profile's baseline suspension (default:
hybrid). With no factors, B has a 25 percent stiffer rear bar. Specifying
any factor resets all unspecified rates to A.
The GUI uses percent of A. Hover over a field to compare physical units.
The CLI uses multipliers: `--front-spring 0.35 --rear-bar 2.25` corresponds
to 35% and 225%. The same sign and finiteness rules apply. An initial
preload that cannot be represented numerically prevents the run.

1. Start with **Same as A** and **Run comparison**. All differences should
   vanish. Try **Rear bar +25%** and **Front spring +20%** separately.
   The rear load score rises for the first and falls for the second.
2. Pick one of 22 response channels, or 46 with tire heat enabled. The
   lower plot shows the shared throttle and brake in percent, plus signed
   handwheel angle in degrees. Click or drag in either plot, move the
   slider or use the arrow keys. Row zero is the
   launch; each later row shows the command held during the preceding 3 ms.
   Uncheck **Inputs** to give the response plot more space.
3. **Difference B - A** plots the signed change at each instant. The side
   table subtracts two independently computed RMS scores or peak travels.
   Both use samples from 0.501 to 3.996 s. The travel zero is the launch.
   For example, the default synthetic run at 0.125 ms changes the rear
   load RMS by +42.78 N. A single cursor value can differ in sign or size.
4. The quick preview uses a 1 ms scalar solve. **0.125 ms | Explicit**
   selects a single finer solve. **Verify | 3 step sizes** checks A and B
   separately at 1, 0.25 and 0.125 ms and shows the finest pair. A failed
   check remains visible. A new combination needs its own verification.
   Use **Status details...** to read the full message or copy a failure.
   **Cancel run** stops the active solve while keeping your control edits.
   Pending changes hide the previous curves and disable saving.
5. **Save A/B...** creates a new folder under your chosen private parent.
   `--save` takes a new directory path and skips Qt. Inspect `pair.json`
   for the applied factors, scores, separation and verification results.
   A null verification means the other resolutions were never run. A
   failed numerical comparison saves the diagnostics and returns code 1
   in headless mode. Open either NPZ in the wheel viewer for more channels.
6. **Restore...** or `--resume` takes the directory containing all three
   files. Both command streams, initial speed and rpm must match a unique
   window in the current source. Restore reads the suspension factors,
   method and model from the saved settings and runs a fresh comparison.
   Format `tracklab/fixed-pair/v2` records the shared vehicle and tire
   options. Legacy pairs without those options use the fixed-state hybrid.
   Restore ignores prior scores and verdicts. Only open folders you trust.
   The GUI supports four decimals per factor. To repeat a higher-precision
   CLI setting, use `--resume` together with `--save` and a new destination.

### Local RaceChrono controls

In Pilot, use **Fixed driver A/B > Load local controls...** to select the
private folder containing `commands.json` and `receipt.json`. Select the
local window from 1 through 22. **Synthetic demo** clears the comparison
and switches back to generated commands. For the CLI, set `INPUTS` to
that same folder. Use an absolute `PAIR` path in a private, existing
parent. The export contains
driving commands even when its file names are generic. Keep all three
files local. The following entry points require Linux. They disable memory
dumps for their process and set an owner-only file mask before loading data.

```sh
tracklab/lab tune --inputs "$INPUTS" --window 1
tracklab/lab tune --inputs "$INPUTS" --window 1 --front-spring 1.20 \
    --verify --save "$PAIR"
tracklab/lab tune --inputs "$INPUTS" --resume "$PAIR"
tracklab/lab py -m tracklab.tools.private_replay view "$PAIR/B.npz"
```

All 22 frozen starts extend to 3.996 s so each includes throttle, braking
and steering. Use the most recent exported row at each 6 ms release.
Hold that command for two publications. The steering sign and offset
come from the training laps. The model accepts pedal fractions directly.
The brake pressure channel sometimes resets and is excluded. Each window
must stay in one integer gear with zero clutch pedal (engagement 1).
Only initial speed and rpm come from the recorded vehicle state. Both
simulated cars start straight, with zero sideslip and hydraulic pressure.
The simulation does not steer back onto the measured path.

The local control loader, both Pilot NPZ buttons, pair restore and the Linux
viewer call `private_replay.protect()` first. Failure to disable process dumps
stops the read. The process keeps the protection and owner-only file mask
until it exits. This does not encrypt files or remove earlier dumps. Use a
fresh folder on local storage. Keep raw logs, routes, individual windows,
NPZ files and their metadata local. Only share anonymous aggregates.
An ordinary synthetic comparison needs no private input or saved folder.

The score uses the last 1,166 publications, from 0.501 to 3.996 s. Load
imbalance is the RMS of right minus left wheel load. Roll and pitch use
the change from the launch angle. Peak travel is the greatest absolute
change from launch across either wheel on the axle. Compute each score
per window, average within each lap, then weight the five laps equally.
This fixed-pedal study is separate from the neutral-gear regressions below.

### Repeat the fixed-input study locally

For a new collection, use the original `ARCHIVE`, `REPLAY` and `LOG`
identified below. Set `FIRST` and `REPEAT` to two new private directories.
Set `BUNDLE` to a new ZIP path. Use absolute paths for all six variables.
Each collection runs 22 windows, three setups and three step sizes. The
local checker requires a matching Release build and compares all 594
files in the two collections before exporting anonymous aggregates.

```sh
(
set -eu
for root in "$FIRST" "$REPEAT"; do
    tracklab/lab py -m tracklab.tools.private_replay freeze \
        --archive "$ARCHIVE" --replay "$REPLAY" --log "$LOG" "$root"
    tracklab/lab py -m tracklab.tools.private_replay collect \
        "$root" "$root/study" --jobs 8
done
tracklab/lab py -m tracklab.tools.private_replay report \
    "$REPEAT" "$REPEAT/study" "$REPEAT/paired-summary.json"
tracklab/lab py -m tracklab.tools.pack_paired "$FIRST" "$REPEAT" "$BUNDLE"
)
```

The original first collection used an earlier frontend. To compare those
archived runs, pass `--first-sources` with `paired-study-local-sources.zip`
to the packer. It checks that version's source digest and the same collector,
native build and environment. Use new destinations. Unpack the bundle and
run `python3 -B check_paired.py` or see `tracklab/tools/paired_results.md`.
The portable checker covers the aggregate; only the private packer checks
the recordings. Rebuilding and running new experiments can change the
binary identity. Preserve the original private receipts and source sets.

## Which model is running?

`tracklab/geometry.py` defines three synthetic profiles. The default hybrid
uses a 1,066 kg street mass, street tire assumptions and a candidate Cup
suspension. It uses a 2.31 m wheelbase, front double wishbones and rear
five-link geometry. The front/rear 500/300 spring markings are interpreted
as lbf/in. The corresponding rates are 87.56/52.54 N/mm at the springs.
Preload is set by virtual work at the design pose. The `cup` profile also
changes mass and tire parameters. Comparing whole profiles changes more
than suspension.

The engine uses the 2027 Taiwan 2.0 manual's 184 PS at 7,000 rpm and
20.9 kgf m at 4,000 rpm as anchors. `Powertrain.hpp` gives the interpolated
torque, overseas candidate ratios, idle and drag assumptions, clutch torque
cap, shaft spring and damper, and drive/coast differential caps. Full maps,
friction, inertias, suspension hardpoints, damper curves and tire behavior
need independent measurements. No production ABS or KPC calibration is
claimed. Gravel, dirt and snow remain future work. This application does
not drive a physical force-feedback motor.

`tracklab/vehicle.py` builds a fresh assembly per run. In the explicit model
the four spinning bodies share the original mass and inertia budget with the
uprights. `--scalar` keeps the four axial spin rates, their inertia and
reaction torques. `--dense` selects the native augmented solve. The default
Schur solve restores all unknowns, including constraint reactions.

`cpp/solvcon/multibody/track/Simulation.cpp` advances the vehicle and tire
states together. The ABS controller samples every 6 ms. The commanded inputs
can be updated at every 3 ms publication. Three 1 ms RK4 steps are the
default. Near a brake reversal, a discontinuous material change, a radius
or rim transition, or fast tire relaxation, the integrator can reject and
subdivide a trial. No extra controller ticks are inserted. A failed step
retains the last publication and requires a new runner.

### Tire choices and evidence

`--law brush` is the default saturating brush. `mf` uses the existing
Magic Formula tire. `dry` applies separate longitudinal and lateral peaks,
a shared slip norm, a rising contour and a post-peak falloff. `alternate`
adds cross-slip losses. The latter two use the research tire curves to
locate the peaks. Their shape, load gains, braking gain, speed dependence
and combined-slip projection are model choices. All laws retain a brush
near rest and the same unilateral contact and resultant force bounds.

The AC EVO comparison identified a rolling-radius relation, dry force
curve structure and vertical contact branches. The evidence comes from a
read-only comparison with the earlier static analysis and its isolated
numerical examples. It identifies where temperature, pressure and graining
can modify a curve. It leaves the state evolution, vehicle-specific
coefficients and complete game algorithm unknown. No game assets are
required.

**Dry curve.** The comparison found separate peak forces and a rising
factor `1 - (1 - r/L)^n` up to the peak at slip magnitude `r = L`. Beyond
it the factor tends toward a lower level. `DryCompound.hpp` sets the
post-peak factor to `f + (1-f)/(1 + (8*(r-L))^2)`. The defaults `n = 3`,
`f = 0.8`, slope scale 8 and power 2 are research settings. The default
`r` is the Euclidean norm of the longitudinal state and the lateral term
`sin(a)/max(0.2, cos(a))`, with restoring angle `a` in [-pi/2, pi/2].
Each axis has its own `L`. For a finite longitudinal Magic Formula peak
at `s`, the research curve starts from `L = s/(1+s)` in both directions.
Matching the peak location generally changes the small-slip slope.

**State feedback.** The earlier analysis placed pressure and temperature
factors on the inverse peak slip, with a separate speed dependence for
peak friction. In the research dry laws the pressure multiplier near
200 kPa is `1 + 0.002*(p_kPa - 200)` on both axes. The lateral multiplier
also includes `exp(0.25*(1 - tread_c/70))`. Wear broadens the lateral
limit by `1 + 0.5*wear`. These gains, the common grip function below and
the projection losses in **Dry cross-slip** are assumptions. This model
has no separate grain state.

**Contact and time stepping.** The vehicle advances wheel spin, shear and
heat together. The comparison's separate wheel update and backward
difference damper are step dependent. The latter is confined to the rig.
Schur and dense are two linear solves for the same dynamics. Neither
selection changes the RK4 scheme.

* `--stations 1`, `3` and `9` select a point, three stations across the
  tread, or a 3 by 3 patch. The vehicle uses weights 1/4, 1/2, 1/4 along
  each sampled direction and one pair of shear states per tire.
* `--effective-radius` uses `R - min(c, 0.00436 + 0.09*c)` in meters
  for nonnegative compression `c` from the loaded rolling arm. The slip
  velocity and launch spin use that radius. The slope changes at 4.79 mm.
  At 15 mm compression the effective radius is `R - 5.71 mm`. The
  geometric lever stays in the force moment; a spin-axis couple of
  `-(effective_radius - loaded_radius)*Fx` preserves contact power.
* `--rim` adds a unilateral 400,000 N/m spring beyond 25 percent of free
  radius in compression. The 75 percent rim radius is a synthetic choice.
* The **Vertical rig** uses a backward difference and a step-dependent
  damper `C*v*(1+x)/(1+x+x^2)`, with `x = C*dt/V` and compression rate
  `v`. The rig uses the observed fallback `V = 20`; its value for a
  particular car is unknown. The rig divides the station force sum by three
  only above 10 N. Mode 0 damps all three stations. Mode 2 triples the
  center damper contribution and omits damping at the outer stations.
  Enter load, shape, speed and reduction explicitly for mode 2. These
  four coefficients are unknown. The single-point reference uses mode 0.
  The rig plots both loaded and effective radii. **Hypothetical outer
  reduction** shortens one outer station's radius for the rim calculation.
  It defaults to zero and leaves the single-point reference unchanged.
  To see a rim contribution, try **Outer-only bump**, 50 mm bump height,
  35 mm reduction, 10 m/s and a 1 ms step. These are synthetic inputs.
  The reported rim force is its share at the peak equivalent load.
  A warning appears below four steps across the 1.2 m bump. Refine the
  step to check the peak even when no warning appears. These controls
  leave the vehicle's continuous contact law unchanged.

### Optional tire heat and feedback

With **Tire heat** or `--thermal`, each wheel integrates tread, carcass
and gas temperature plus wear in the same RK4 stages as motion and slip.
All wheels start at `--tire-c` (25 C), with zero wear. The air and road
defaults are 25 and 35 C. `--cold-kpa` specifies gauge pressure at air
temperature. A constant-volume ideal gas gives
`(cold_kpa + 101.325) * (gas_c + 273.15) / (ambient_c + 273.15) - 101.325`
in kPa, floored at zero. A warm start can already differ from cold pressure.

The heat source uses the nonnegative part of
`-slip_power - elastic_power` and the rolling loss. The elastic term uses
the bounded shear force before low-speed damping, multiplied componentwise
by relaxation length and deflection rate. It removes recoverable work for
the fixed-load, fixed-length single-axis brush. With changing load,
temperature, speed or combined slip this is a local estimate. It omits
changes in stored energy from varying parameters and contact loss. The
mechanical work channels retain signed contact power. There is no complete
thermomechanical energy balance.

`Thermal.hpp` assigns 90 percent of slip loss and 20 percent of rolling
loss to the tread, the rest to the carcass. Its illustrative heat capacities
are 12, 40 and 1 kJ/K for tread, carcass and gas. Conductance in W/K is
35 between tread and carcass, 8 between carcass and gas and 20 between
tread and road while loaded. Tread and carcass exchange heat with air at
`8 + 0.8*v` and `5 + 0.8*v` W/K, with speed `v` in m/s. Slip loss in
watts times `(1 - wear) / 1e8` gives the wear rate per second.

Grip multiplies three factors. The tread factor peaks at 1 at 80 C. It
drops by 0.003 per degree below that peak or 0.006 per degree above, down
to 0.65. The pressure factor drops by 0.001 per kPa away from 200 kPa
gauge, down to 0.75. The wear factor is `1 - 0.30*wear`. Relative to
launch, vertical stiffness scales by `1 + 0.001*dp - 0.0005*dT`, bounded
to [0.75, 1.25], where `dp` is the pressure change in kPa and `dT` the
carcass temperature change in C. The two dry curves also vary their slip
limits and speed response. All these coefficients are uncalibrated research
assumptions.

To isolate this feedback, enable **Tire heat** with the default hybrid
car, 25 C initial and air temperature and 200 kPa cold gauge pressure.
In **Tire curves**, use Front, Longitudinal, 2,050 N, 10 m/s, zero camber,
zero angle and **Cursor** 0.100. Under **Held heat**, select **Dry peak**
and check **Manual**. Keep the carcass at 25 C. Read the Dry peak row:

| Tread (C) | Gas (C) | Wear fraction | Gauge (kPa) | Grip | Fx (N) |
|---:|---:|---:|---:|---:|---:|
| 25 | 25 | 0 | 200.0 | 0.835 | 1764 |
| 80 | 25 | 0 | 200.0 | 1.000 | 2086 |
| 80 | 65 | 0 | 240.4 | 0.960 | 2024 |
| 80 | 65 | 0.20 | 240.4 | 0.902 | 1907 |

These are four separate held states. The first change isolates tread
temperature, the second changes gas pressure, and the last adds wear.
**Reset** returns to the first row. The bench holds the requested load;
on the car the same change in pressure can also change wheel load.

Heated captures add six arrays of shape `(samples, 4)`: `tread_c`,
`carcass_c`, `gas_c`, `tire_kpa`, `tire_wear` (fraction) and `grip_factor`.
`pressure_pa` is brake hydraulic pressure. Wheel replay displays wear in
percent; the A/B channel uses a fraction. Disabling heat restores the
fixed tire state and omits all six arrays.

## Reproduce the checks

```sh
tracklab/lab tests
tracklab/lab build lint BUILD_QT=ON BUILD_PATH_EXT=_qt INSTALL_PUI=OFF
tracklab/lab build gtest BUILD_QT=ON BUILD_PATH_EXT=_qt INSTALL_PUI=OFF
tracklab/lab build pytest-fast BUILD_QT=ON BUILD_PATH_EXT=_qt PYTEST_JOBS=1
xvfb-run -a -s '-screen 0 1920x1080x24' tracklab/lab build pytest-gui \
    BUILD_QT=ON BUILD_PATH_EXT=_qt PYTEST_JOBS=1
mkdir -m 700 checks
tracklab/lab suite --jobs 4 --output checks/suite.json
tracklab/lab convergence all --jobs 4 --output checks/convergence.json
tracklab/lab convergence stress --jobs 4 --output checks/stress.json
tracklab/lab lapcheck --jobs 4 --output checks/lapcheck.json
tracklab/lab lapcheck --thermal --jobs 6 --output checks/thermal-laps.json
tracklab/lab py -m tracklab.rigs checks/rigs --jobs 4
```

Check that `health_failures` is empty for each entry in `suite.json` under
`scenarios`. Inspect each candidate's `admitted` flag in the convergence
and default lap comparison reports. These commands can exit successfully
even when a numerical check fails. Convergence compares every publication.
The dense explicit references use 0.25 and 0.125 ms. Peak differences must be
below 0.05 deg/s yaw rate, 0.02 m/s planar speed, 25 N per force component,
0.25 rad/s wheel rate and 1 mm position. Lift, landing and ABS mode must
agree. A same-step dense/Schur pair must also agree within `1e-7` for all
state coordinates and `1e-5` N for the tire forces. These are engineering
screens. The outputs do not establish real-car accuracy.

For heated A/B runs, **Verify** also compares the three temperatures to
0.05 C, gauge pressure to 0.05 kPa, wear fraction to `1e-5` and grip factor
to `1e-4` at every sample on each wheel. The quick 1 ms run uses scalar
spin and Schur; the 0.25 and 0.125 ms references use explicit wheels and
the dense solve. This checks the combination of model reduction, linear
solver and integration step. A completed lap's health checks alone do not
test convergence. Earlier fixed-state timing and private A/B results do
not include the optional heat model.

The circuit uses two 80 m straights and two semicircles of radius 32 m.
The level initial pose is placed on a 1.5 percent cross slope. Expect a
brief wheel-load transient at the start. At 12.000 s in the supplied lap
the car is turning left. The expected loads are 2.23, 3.16, 2.08 and 2.94 kN.
`lapcheck` freezes a three-substep explicit lap's commands for comparisons.
Its separate feedback runs compute the next command from the latest state.
Two 1.5 ms steps fail the fixed lap's mode test and the sharp split-friction
case. Keep those results when comparing configurations.

### Check all four heated tire laws

`lapcheck --thermal` uses the hybrid car, three stations, effective rolling
radius, rim spring and tire heat. It generates a separate closed-loop lap
for each law using 1 ms scalar spin and Schur. Each law's six replays use
that law's own frozen commands, including the run-up and finish. The report
records the launch, command count and digest under `thermal_laws`. Do not
use these lap times to rank tires or as fixed-driver suspension comparisons.

For each law the 12 tests compare:

* The two dense explicit references (0.25 and 0.125 ms) to each other.
* Scalar and explicit wheels with Schur at 1 ms.
* Schur and dense at 1 ms for each wheel representation (two tests).
* All four 1 ms configurations against each reference (eight tests).

The same-step Schur/dense checks use stricter thermal limits: `1e-5` C
for each temperature, `1e-5` kPa for gauge pressure, `1e-9` for wear
fraction and `1e-8` for grip factor. Other comparisons use the heated A/B
limits above. The top-level `passed` requires all four source laps, all 24
replays and all 48 comparisons to succeed. A failed numerical check returns
exit code 1 after writing the report. Inspect `source`, `runs` and `tests`
for the failed law. Keep the separate `lapcheck.json` for the original
fixed-state timing checks.

### Integration results for this checkout

The heated synthetic lap check passed all four source laps, 24 replays and
48 comparisons. Across the 40 comparisons of step size or wheel model, the
largest tire force component difference was 0.392 N, position difference
0.0901 mm and tread temperature difference `5.25e-6` C. The eight paired
Schur/dense checks at the same step and wheel model gave a maximum absolute
state coordinate difference of `5.12e-11` (mixed units) and a force
difference of `3.16e-9` N. ABS modes, lift counts and landing counts matched.
The maxima can come from different samples. These checks measure numerical
agreement. They cannot establish real vehicle accuracy.

In the Pilot application, **Drive > Closed-loop lap** reproduced the
summary and command sequence of each of the four heated source laps.
Each exported lap contained all 54 telemetry fields. Reloading it into
**Wheel replay** preserved the six thermal channels for all four wheels.
The same export and replay checks passed for all 19 maneuvers with
**Dry peak** and B set to 110% front spring, 90% rear damper and 120%
rear bar. All other rates remained at 100%.

To check the solver controls, Pilot ran `spin_forward` with **Cup**,
**Dry cross-slip**, **9 pt**, **Tire heat**, effective radius, rim spring
and **Rear bar +25%** on B. Initial, air and road temperatures were 60,
20 and 37 C, with 190 kPa cold gauge pressure. All 12 combinations of
three step sizes, two wheel models and two linear solvers completed and
opened in **Wheel replay**. At each step size and wheel model, Schur and
dense forces agreed within `1e-5` N per component. All six heat channels
met the `THERMAL_SAME` limits in `tracklab/validation.py`. Turning off
heat restored the 48-field capture and the original seven replay presets.

For a reproducible suspension example choose **Hybrid**, **Dry peak**,
**3 pt**, **Tire heat**, **Effective rolling radius** and **Rim spring**.
Use **Synthetic demo** and **Verify | 3 step sizes**. The table gives
the change in RMS score (B minus A) at 0.125 ms. Each load score measures
the right minus left wheel load on one axle. All three comparisons passed
the step checks. With **Same as A** all 54 fields matched at all 1,333
samples, including launch.

| B setting | Front load (N) | Rear load (N) | Roll (deg) |
|---|---:|---:|---:|
| Same as A | 0 | 0 | 0 |
| Rear bar +25% | -40.95 | +42.88 | -0.01799 |
| Front spring +20% | +26.81 | -27.46 | -0.01792 |

Both changes reduce roll by a similar amount in this example. They shift
the imbalance toward opposite axles. This open-loop test cannot select a
faster real-car setup.

With the same model, Pilot also replayed 22 local frozen control windows
using **Rear bar +25%**. All 132 numerical comparisons passed (three
step-size pairs per car and window). Both wheel views opened for every
window and reproduced all six heated channels at the selected time.
This is an integration check on the recorded inputs. The vehicle response
comes from the model.

### Suspension effects with recorded controls and tire heat

A separate local check used the same frozen inputs and heated settings.
For each window and step size it ran the baseline once and each change
once. All 198 runs finished and all 198 comparisons across step sizes
passed (22 windows, three setups, three pairs of resolutions). The
baseline and both variants shared the initial state and every command
at a given resolution. No windows were excluded.

The values below are mean changes in RMS score at 0.125 ms, with the
sample standard deviation across the five lap means in parentheses.
Each lap has equal weight. The 22 windows are grouped observations.

| B setting | Front load (N) | Rear load (N) | Roll (deg) |
|---|---:|---:|---:|
| Rear bar +25% | -49.70 (3.59) | +58.03 (2.00) | -0.02190 (0.00145) |
| Front spring +20% | +33.43 (2.56) | -35.43 (3.27) | -0.02287 (0.00171) |

All 22 windows gave the signs shown. The rear bar passed the primary
screen in `tracklab/tools/paired_report.py`: all five lap means for rear
load imbalance increased, the mean exceeded 25 N, and the largest change
in that effect from 0.25 to 0.125 ms was `2.65e-6` N. Leaving out one lap
at a time gave means from +57.52 to +58.85 N. The other effects are
descriptive. With each suspension change, ABS mode differed from the
baseline in nine windows. Fixed pedals allow different controller
responses. Modes matched across resolutions within each setup.

To inspect a comparison locally, select the heated settings above, load
the frozen controls, choose a window and run **Verify | 3 step sizes**
for each B setting. Use the scoring and lap weights under **Local
RaceChrono controls**. The archived collection commands above use fixed
tire state. Neither study measures which setup is faster on a real car.

## Timing and privacy

The historical fixed-state timing repeat exceeded the backlog limit.
Neither collection met every step deadline. Those clocks exclude the
heated tire path. A 3 ms publication period specifies simulation time;
it does not guarantee wall-clock delivery.

Run timing alone on the designated machine after numerical admission. Keep
the existing power policy and scheduler. Stop other builds and benchmarks.
The timing directory is private and must be new.

```sh
taskset -c 6 tracklab/lab py -m tracklab.timing clocks --checks checks
tracklab/lab py -m tracklab.timing clocks --verify
```

For the optional frozen regression, `ARCHIVE`, `REPLAY` and `LOG` must
refer to the matching original private inputs. The first two contain the
original training/selection records and replay receipts respectively.
The adapter verifies their identity and recomputes the baselines. For
causal timing, pass the same three options to the timing collector above
after creating `checks/stream.json`.

```sh
tracklab/lab recording --archive "$ARCHIVE" --replay "$REPLAY" --log "$LOG" \
    --jobs 4 --output checks/regression.json
tracklab/lab recording --archive "$ARCHIVE" --replay "$REPLAY" --log "$LOG" \
    --stream --jobs 4 --output checks/stream.json
```

The historical 2 s regression scores yaw rate and speed from 0.5 to 2 s.
The 1.998 s stream consumes only samples available at each 6 ms release.
Both use the frozen steering and equivalent brake conversion with neutral
gear. A driving log, route, timestamp, individual window, input checksum
and raw clock files must stay local. Publish only anonymous aggregates.

Short runs suspend cyclic GC during timing. They include command generation,
the native step, the complete publication and coordinates. Each output is
compared with an untimed replay. The paired speed ratio is dense elapsed
time divided by Schur elapsed time. A material gain requires the lower
limit of a 95% paired bootstrap interval to exceed 1.10.

`all_on_time` requires every paced finish by its deadline. The separate
`passed` screen requires every free run to reach 1.25 times real time,
peak backlog at most 8.33 ms and final backlog at most 3 ms. The continuous
100,000-step test keeps GC enabled and performs health checks and snapshot
hashing between services. Its separate stop-on-miss run includes mock
polling, dummy force submission and the callback, and stops at or beyond a
deadline. None of these clocks includes real device or display latency.

For the archived measurements, `ROOT` is the private release directory
containing the admission reports, original `clocks`, independent `repeat`,
`rigs-projected` and `timing-local-sources.zip`. Verification uses the
stored clocks. Collecting a new repeat requires the original timed sources,
binary and host configuration. The version checks deliberately distinguish
the later drawing revision from the timed code.

```sh
tracklab/lab py -m tracklab.tools.confirm_timing "$ROOT/repeat" \
    --original "$ROOT/clocks" --verify
tracklab/lab py -m tracklab.tools.pack_results "$ROOT" "$ROOT/repeat" \
    "$ROOT/rigs-projected" "$ROOT/results.zip"
```

Unpack the report ZIP in a new directory, then run
`python3 -B check_results.py` there. The checker uses the standard library.
It keeps both successful and failed gates. See `tracklab/tools/results.md`
for the coverage and limits.

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
