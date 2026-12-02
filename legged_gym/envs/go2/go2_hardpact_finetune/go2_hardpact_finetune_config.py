"""Thin full HardPACT task; only the external load changes."""
from rsl_rl.liquid_surrogate import LiquidConfig
from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_rss_hard_pact_configs
BaseEnv, BasePPO = make_rss_hard_pact_configs('full')

# Explicit transfer allowlist: disable competing loading, keep joint mechanics,
# QP schedules, observations, rewards and attained curriculum progress intact.
LIQUID_DOMAIN_OVERRIDES = dict(randomize_base_mass=False, randomize_com_displacement=False,
    push_robots=False, persistent_disturbance=False, persistent_wrench_at_com=False)


class GO2HardPACTFinetuneCfg(BaseEnv):
    liquid = LiquidConfig()
    class domain_rand(BaseEnv.domain_rand):
        randomize_base_mass = False
        randomize_com_displacement = False
        push_robots = False
        persistent_disturbance = False
        persistent_wrench_at_com = False


class GO2HardPACTFinetuneCfgPPO(BasePPO):
    class runner(BasePPO.runner):
        experiment_name = 'go2_hardpact_finetune'
        run_name = 'go2_hardpact_finetune'
        max_iterations = 8000
