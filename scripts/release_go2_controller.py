#!/usr/bin/env python3
"""Release the Go2 motion controller before a separate low-level application.

Run only with the torso supported and an operator at the physical stop:
    ./sysid_local/python.sh scripts/release_go2_controller.py --interface eth0

This can remove posture support. It sends no joint commands, does not start
collection, and does not stop independent low-level SDK publishers.
"""

import argparse
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eth0", help="Robot DDS interface")
    args = parser.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
        MotionSwitcherClient,
    )

    print("Releasing posture control: keep the torso supported and stop available.", flush=True)
    ChannelFactoryInitialize(0, args.interface)
    client = MotionSwitcherClient()
    client.SetTimeout(5.0)
    client.Init()

    code, mode = client.CheckMode()
    if code != 0 or not isinstance(mode, dict) or not isinstance(mode.get("name"), str):
        raise SystemExit(f"Cannot check controller: {code}, {mode}")
    print("Current controller:", mode, flush=True)

    if mode["name"]:
        code, _ = client.ReleaseMode()
        if code != 0:
            raise SystemExit(f"ReleaseMode failed: {code}")

    # At most 20 checks, each bounded by the SDK's five-second RPC timeout.
    for attempt in range(20):
        code, mode = client.CheckMode()
        if code == 0 and isinstance(mode, dict) and mode.get("name") == "":
            print("Motion controller released. Ready for low-level collection.")
            return
        if attempt < 19:
            time.sleep(0.5)
    raise SystemExit(f"Controller release not confirmed: {code}, {mode}")


if __name__ == "__main__":
    main()
