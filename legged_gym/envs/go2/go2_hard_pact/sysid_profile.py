"""Compatibility import; edit Go2 SysID settings in go2_hard_pact_config.py."""
from .go2_hard_pact_config import GO2HardPACTCfg

GO2_SYSID_PROFILE = GO2HardPACTCfg.domain_rand.sysid_joint_dynamics_profile
