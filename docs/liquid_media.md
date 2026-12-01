# Go2 DACT/SPH source footage

The media mode extends `liquid_collection.visualize` and uses its existing
`DACTAdapter`, frozen `go2-dact-8000` policy, saved controller contract, payload
validator, terrain generators, and actual particle-position markers. These are
source illustrations, not HardPACT performance evaluations.

Run from the repository root in the existing `genesis_lr` installation:

```bash
CUDA_VISIBLE_DEVICES=1 bash legged_gym/scripts/visualize_liquid_collection.sh \
  --capture runs/media/smoke-new --num-envs 1 --seed 100 --headless \
  --duration 1 --settle-seconds .5

CUDA_VISIBLE_DEVICES=1 bash legged_gym/scripts/collect_liquid_media.sh \
  runs/media/go2-water-new
```

The matrix contains 2/4/6 nominal litre presets, flat/rough/slope/descending-low-
stairs terrains, and two camera takes. Each job uses one environment, one second
of settling and eleven seconds of capture. A second explicitly seeded attempt
is allowed after failure; failed outputs are retained. Reinvoking the launcher
skips successful entries and never overwrites existing attempts. Each worker's
console log sits beside its output directory. Keep the shell running until the
matrix finishes; there is no scheduler submission or detached job service.

The existing presets retain their physical parameters, including their different
viscosity/surface tension coefficients. Nominal litres are names, not measured
volume. `actual_mass_kg` and `actual_volume_m3` come from solver particle masses
and rest densities. No particle trajectory is recorded. SPH settings remain
10 mm particles, four internal substeps, box contacts, analytic cavity coupling,
and 5 mm softness. Appearance and resolution changes are opt-in.

Commands are updated before observation construction. Heading mode is respected;
all commands are clipped to saved policy bounds. The schedule is settling, four
seconds forward (0.45 m/s on flat/rough, 0.5 m/s on slopes/stairs), three
seconds gentle turning, two seconds deceleration, then
stopping. Termination interrupts before reset, and a short clip is marked
`terminated_before_reset`, never successful. Terrain traversal must be checked
in the resulting frames/position history; terrain selection alone is not proof.

`--camera-preset wide|oblique`, `--camera-offset X Y Z`, `--resolution W H`,
`--fps`, `--wall-opacity`, `--payload-litres` and `--capture-terrain` are opt-in
controls. FPS must divide the actual policy rate; incompatible rates fail rather
than mislabel playback. Display-only Genesis environment offsets are retained.

Each directory contains `clip.mp4`, lossless `frame-*.png`, rectangular
`container-*.png` candidate crops, `contact-sheet.png`, and `manifest.json`.
Crops are fixed camera-relative candidates; inspect them before figure use.
Images have no arrows, labels, or numeric overlays. The manifest includes policy
identity, source commit/diff, capture-code digest, resolved configuration, seed,
payload, camera, simulation timestamps, commands, robot positions, liquid CoM,
and completion status. Wrench recording is not enabled by this lightweight mode.
No paper figure or slide is modified.

The installed Genesis/MoviePy encoder can omit the final frame because of
floating-point duration accumulation. Manifests distinguish rendered and encoded
frame counts and report actual playback duration (typically 10.98 s for an
11 s request at 50 FPS). The simulation-time sampling cadence remains 50 Hz.

## Recorded run: 2026-11-30

`runs/media/go2-water-2026-11-30` contains all 24 requested takes and two
retained initial low-volume slope attempts. Successful retries cover both.
The one-second smoke capture is in `runs/media/smoke-001`.

The matrix has 26 verified MP4s and 338 valid PNGs, including crops and contact
sheets. Every matrix MP4 is 1920×1080, 50 FPS, 549 frames (10.98 s). The smoke
MP4 is 50 frames / 1 s. Actual particle-derived water masses and volumes were
2.0544, 3.9624, and 6.0936 kg for the nominal 2/4/6 L presets; the corresponding
volumes in litres have the same numerical values at 1000 kg/m³.

See the output directory's `candidates.md`, `index.md`, `index.csv`,
`summary.json`, and `file_validation.json`. Representative frames from every
terrain and payload scale were inspected. The focused media/collection tests
passed (25 tests), as did Bash syntax and diff whitespace checks.

## Induced-disturbance figure captures

The optional induced matrix uses 4/6 L presets on rough ground, gentle slopes,
low stairs, and discrete obstacles (no flat-ground takes):

```bash
CUDA_VISIBLE_DEVICES=1 bash legged_gym/scripts/collect_induced_liquid_media.sh \
  runs/media/go2-induced-new
```

The `close` camera uses an elevated front three-quarter offset with a lower
look-at target to center the complete robot. `--camera-heading-relative` rotates
that offset with robot yaw, retaining Genesis display offsets. The new launcher
uses `--feature-platform 1.0` to avoid the old four-metre central plateau.
The induced launcher uses `--terrain-difficulty .5`, directly applying the
collection formulas in `Terrain.make_terrain`: slope `0.4*d` (rise/run), rough
height `0.02+0.10*d`, and stair/obstacle height `0.04+0.16*d` metres. Collection
samples `d` in `[0.1,1]`; the selected midpoint gives an 11.3-degree slope,
12 cm steps/obstacles, and rough height bounds ±7 cm. Obstacles retain the
collection generator's 1–2 m footprints and 20 rectangles. The saved policy
supports all four terrain categories. Being within this range does not guarantee
success; inspect the recorded traversal and termination status. Omit the
option to retain the earlier gentle media settings.
The actual support heights and traversal relief are recorded in each manifest.

Excitation is disabled by default. The modes are mutually exclusive:

- `--excitation torso_push --push-force 30 --push-duration .2` applies a 30 N
  horizontal pulse at the torso link COM. It is reapplied for each scene step
  during the pulse; Genesis clears external forces after each scene step. The
  hook also clears external forces on exit and records pulse start/removal.
- `--excitation liquid_kick --kick-speed .2` adds 0.2 m/s to existing particle
  velocities once, then resumes normal SPH evolution. It does not replace the
  existing motion or apply repeated velocity overrides.
- `--excitation none` preserves the original unperturbed capture behavior.

`--excitation-time 3` is relative to the beginning of video capture, after
settling. `--excitation-direction 0 1` selects a lateral body-frame direction;
it is rotated into the world horizontal plane at application time. Force vectors
are in N and kick vectors in m/s. The manifest records the actual applied world
vector and simulation event time. These captures are explicitly labeled
**DACT/SPH demonstration footage with induced disturbances**, not performance
or stability evaluations. No policy, payload, SPH, or training defaults change.

PNG candidates are saved every `--event-png-period .2` seconds within two seconds
of the event, plus the usual two-second samples outside that region. Videos
remain 1920×1080 at 50 FPS. A one-off alternative can be captured with:

```bash
CUDA_VISIBLE_DEVICES=1 bash legged_gym/scripts/visualize_liquid_collection.sh \
  --capture runs/media/go2-induced-new/6L-rough-kick \
  --num-envs 1 --seed 4600 --headless --payload-litres 6 \
  --capture-terrain rough --feature-platform 1.0 --terrain-difficulty .5 \
  --camera-preset close --camera-heading-relative \
  --excitation liquid_kick --kick-speed .2 --excitation-time 3 \
  --duration 11 --settle-seconds 1 --fps 50 --event-png-period .2
```

Inspect previews and contact sheets before deciding whether a kick alternative
is necessary. Both launchers retain unsuccessful attempts and permit only one
retry per matrix entry. Each output directory must be new.

## Induced capture results: 2026-11-30

`runs/media/go2-induced-d05-2026-11-30` contains eight completed torso-push
combinations at difficulty 0.5, one full-length 6 L rough-terrain kick alternative
(0.25 m/s), three short calibration previews, and one retained failed 4 L
obstacle attempt. The seeded obstacle retry completed. Both 4 L and 6 L presets
traversed the 11.3-degree slopes and 12 cm steps in the accepted takes.

Earlier gentle calibration footage is retained in
`runs/media/go2-induced-2026-12-01` (the folder label differs from the actual
2026-11-30 capture date recorded in the logs). The archive
`runs/media/go2_induced_sph_media_2026-11-30.zip` contains both directories:
18 verified MP4s, 840 verified PNGs, manifests, indices, and the reviewed
`candidates.md` with exact reproduction commands. ZIP integrity was checked.
The main full-length recordings are 1920×1080 at 50 FPS and 10.98 s playback.

Start with frame 170 from the 6 L stairs, obstacles, and slope push takes.
These show clear surface waves and identifiable terrain. The rough-terrain
kick alternative is also indexed. The tests cover the collection difficulty
formulas, unchanged opt-in defaults, one-time additive kicks, pulse timing,
and force removal; all 30 media/collection tests passed.

## Optional capture lighting

Add `--fill-light 2.5 --ambient-light .18` to a capture command for an additional
warm-white front/side directional fill light and a modest neutral ambient lift.
The fill shines in world direction `(-.85,.95,-.70)`, toward the side seen by the
close camera near its initial heading; it does not rotate with the robot.
The existing key light remains in place. Omitting these flags preserves the
original lighting (no additional fill, ambient intensity 0.1). These options only
change rendering, and the manifest records their values.

A five-second 6 L stair preview is in `runs/media/go2-light-demo-2026-11-30`.
It uses seed 3620, difficulty 0.5, the close heading-relative camera, a 30 N
0.2-second torso pulse at capture time 2 s, and 1080p/50 FPS output. It matches
the earlier unlit `go2-induced-d05-2026-11-30/preview-6L-stairs` trial settings.

For a ground-level, gimbal-locked follow view, omit
`--camera-heading-relative`. The camera then follows translation with a fixed
world-space offset and explicit world-up `(0,0,1)`; robot yaw, pitch and roll do
not rotate the camera. Heading-relative orbit remains an optional mode.

The revised six-second demo in `runs/media/go2-light-gimbal-demo-2026-11-30`
uses `--fill-light 5 --fill-light-direction -.4 1 -.25 --ambient-light .25`
and omits `--camera-heading-relative`. The lower-angle fill shines toward the
visible torso side to soften self-shadowing. Direction arguments specify the
world-space travel direction of light rays. It uses the same seed/payload/stairs
and excitation as the first lighting demo, with an extra second to show turning.
These previews do not rerun or replace the targeted collection.

## Reduced capture with synchronized telemetry

The four-take launcher captures one 6 L torso-push demonstration on each of
rough terrain, slope, stairs, and discrete obstacles. It uses difficulty 0.5,
a 1 m feature platform, the close camera with fixed world orientation, fill
intensity 5 directed along (-0.4, 1, -0.25), and ambient intensity 0.25.

```bash
CUDA_VISIBLE_DEVICES=1 bash legged_gym/scripts/collect_targeted_liquid_media.sh \
  runs/media/go2-targeted-telemetry-2026-11-30
```

Existing complete takes are skipped. Each combination permits one retry with a
new seed; failed attempts remain available. The launcher runs sequentially.

`--record-telemetry` is opt-in. `telemetry/liquid/` contains the standard
bounded 200 Hz NativeRecorder chunks, sparse events, boundaries, and validity
masks. Wrench is liquid-on-rigid coupling impulse divided by interval duration:
force in N and moment in N m, expressed in the endpoint base frame, with moment
about the fixed endpoint base origin. It is not an instantaneous acceleration
estimate. Invalid intervals remain recorded and flagged; they are not zeroed.
`telemetry/wrench.csv` is a compact view of the primary interval stream.

`telemetry/contacts/` contains policy-rate foot forces and positions in world
coordinates. Contact is defined as net force norm greater than 1 N, without
hysteresis. The manifest records foot ordering; `telemetry/contacts.csv` lists
one foot per row. These endpoint contact forces are not interval averages.

Telemetry time zero is recorder installation before settling. Each rendered
frame has its telemetry timestamp, frame index, and video timestamp in
`manifest.json` under `samples`. Use these explicit timestamps to align the
200 Hz wrench and 100 Hz contacts with 50 fps video; do not assume their first
samples coincide. The encoder may omit the final rendered frame; only frame
indices below `video_frames` exist in the MP4. Terminal records are saved before
capture stops, and reset teleports are never rendered. This is induced-disturbance
DACT/SPH demonstration footage, not a controller performance evaluation.
