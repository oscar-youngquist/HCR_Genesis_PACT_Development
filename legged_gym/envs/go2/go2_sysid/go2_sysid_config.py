"""Legacy configuration redirect. Robot data now lives in sysid/configs/go2.json."""
from sysid.config import DEFAULT_CONFIG, load_config


def GO2SysIDCfg():
    raise RuntimeError(
        f"Legacy task retired; load standalone configuration at {DEFAULT_CONFIG}"
    )
