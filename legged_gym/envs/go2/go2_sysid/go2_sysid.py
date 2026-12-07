"""Retired Genesis system-identification task.

Use ``python -m sysid --help`` or scripts/sysid/run_go2_sysid.py. Keeping this
explicit tombstone prevents accidental execution of the old Genesis API path.
"""


class GO2SysID:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "GO2SysID is now standalone: python -m sysid --help (IsaacLab replay)"
        )
