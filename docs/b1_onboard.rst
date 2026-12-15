B1 onboard collection on unitree (x86_64)
==========================================

Local environment
-----------------

Use a fresh Bash shell. The activation helper clears inherited Python paths,
sets the native library path to the virtual environment's lib directory and
limits OpenBLAS to one thread. Exit the shell when finished::

    cd ~/PACT/HCR_Genesis_PACT_Development
    source ~/PACT/b1-local/activate.sh
    python -V
    python ~/PACT/b1-local/check.py

The local uv 0.8.22 executable and managed CPython 3.8.20 are under
``~/PACT/b1-local``. The b1-sysid environment contains NumPy 1.24.4,
pytest 8.3.5, cmaes 0.12.0 for regression tests and their dependencies.
The resolved versions are in ``~/PACT/b1-local/requirements.txt``.
Only the alignment test needs CPU PyTorch 2.4.1, isolated in test-only.

The SDK Python extension in site-packages and native library in lib match
the amd64 files from ``~/Unitree/sdk/unitree_legged_sdk_B1/lib`` and
Unitree v3.8.3 commit bf3af88f0cb3e61a39a968578ab1a4e78a240b62.
Verify against the downloaded reference files and rerun offline checks::

    cmp "$VIRTUAL_ENV"/lib/python3.8/site-packages/robot_interface*.so ~/PACT/b1-local/official.so
    cmp "$VIRTUAL_ENV/lib/libunitree_legged_sdk.so" ~/PACT/b1-local/libunitree_legged_sdk.so
    ldd "$VIRTUAL_ENV"/lib/python3.8/site-packages/robot_interface*.so
    PYTHONPATH="$HOME/PACT/b1-local/test-only" python -m pytest -q tests/test_*sysid*.py
    python -c 'exec(open("../b1-local/validate.py").read())'

The last command checks the original two sessions in
``~/PACT/b1-local/validation``. Use a different root for new dry runs.

Preflight and stop procedure
----------------------------

Confirm the installed controller and firmware meet the
`B1 release requirements <https://github.com/unitreerobotics/unitree_legged_sdk/releases/tag/v3.8.3>`_.
Use read-only checks before each run::

    ip -j route get 192.168.123.10
    python -c 'from sysid.adapters.b1_transport import check_route; check_route("eth0","192.168.123.10")'
    sudo ss -uanp | grep -E ':8080\b|192\.168\.123\.10:8007\b'
    ps -eo pid,user,comm | grep -Ei 'sport|legged|control|unitree|ros'
    test ! -e /tmp/b1-sysid.stop && echo "Stop file absent"

Expect eth0 with source 192.168.123.220 and local UDP 8080 unused.
At setup, local ports 8008 and 8093 both had UDP peers at the controller
and Legged_sport and keep_sport_alive.sh were present. Verify ownership,
low-level mode and exclusive command authority before proceeding. Connected
UDP sockets alone cannot establish who is sending. Do not proceed with
unresolved conflicts or a latched stop.

Rigidly support the torso with feet clear. Check all joint paths, mapping,
signs, offsets and home pose in sysid/configs/b1.json. Begin near home
with all joints inside the URDF limits. Every joint can move toward home.
Measured states use the manual ranges with one degree added on each side.
For all legs the resulting hip, thigh and calf intervals are respectively
[-46, 46], [-39, 171] and [-157, -47] degrees. Command
targets remain inside the URDF. A joint in the allowance can receive an
immediate correction to the nearest endpoint when PD starts.
The B1 collector records home error after the ramp and hold but will proceed
even with large tracking error inside the limits if other guards pass.
Allow up to 15 s for initial telemetry. A delayed first packet can start
the trial during this window. Keep an independent physical emergency stop ready. From another
onboard shell request a software stop with::

    touch /tmp/b1-sysid.stop

Ctrl-C in the collector and remote Select also request a stop. The collector
attempts zero gains and effort, so the robot cannot rely on active support.
A hang or lost link can prevent delivery. Use the physical stop in an emergency.
Leave the stop file in place until the cause is resolved and rearming is safe.

Manual collection
-----------------

In the activated shell, enter the actual robot serial. Keep the same dataset
root and serial across paired sessions. Review both previews before motion::

    read -r -p 'B1 serial> ' ROBOT_ID
    OUT="$HOME/PACT/b1-recordings"
    RUN=legged_gym/scripts/sysid/run_b1_sysid.py
    DIAG="fr-hip-$(date -u +%Y%m%dT%H%M%SZ)"
    python "$RUN" collect --preview --robot-id "$ROBOT_ID" --session "$DIAG" --trial fr-hip \
      --joints FR_hip_joint --out "$OUT/diagnostics/$DIAG.json"
    python "$RUN" collect --preview --mode hardware --robot-id "$ROBOT_ID" --out "$OUT"
    cat "$OUT/diagnostics/$DIAG.json" "$OUT/preview.json"

Only after preflight, run one position-only trial with the default 0.18 rad
front-right hip chirp. All twelve joints have PD control and can move during
the ramps. This is a 39-second trial with zero feedforward. The hip chirp
now has 3.6 times the original diagnostic amplitude. Recheck clearance::

    python "$RUN" collect --mode hardware --enable-hardware --fixture-confirmed \
      --robot-id "$ROBOT_ID" --interface eth0 --estop-file /tmp/b1-sysid.stop \
      --session "$DIAG" --trial fr-hip --joints FR_hip_joint --out "$OUT/diagnostics/$DIAG.npz"

Review motion, telemetry and journal. Repeat preflight before the paired run.
The paired feedforward trial now requests 5 N m peak per joint in addition
to PD, with a 67.2 N m/s waveform slew limit. The position-only diagnostic
does not test that disturbance. Check the new preview and trial order
before starting. Either condition can run first. The two 39-second trials
keep PD active between them::

    python "$RUN" collect --mode hardware --enable-hardware --fixture-confirmed \
      --robot-id "$ROBOT_ID" --interface eth0 --estop-file /tmp/b1-sysid.stop --out "$OUT"

After collection stops, pull the full tree including hidden ledgers and
journals from the workstation over Wi-Fi. Preserve the onboard originals::

    mkdir -p "$HOME/b1-recordings"
    rsync -av --partial unitree@192.168.8.110:/home/unitree/PACT/b1-recordings/ "$HOME/b1-recordings/"
    rsync -anvc unitree@192.168.8.110:/home/unitree/PACT/b1-recordings/ "$HOME/b1-recordings/"
