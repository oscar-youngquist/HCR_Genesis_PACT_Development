"""Stage-transfer/resume entrypoint; reuse HardPACT's trainer and contracts."""
import argparse
from dataclasses import fields, asdict
import json
from pathlib import Path
import sys
from train_hard_pact import prepare_solver_runtime


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--liquid-bundle')
    parser.add_argument('--liquid-warmup-iterations',type=int)
    parser.add_argument('--liquid-ramp-iterations',type=int)
    parser.add_argument('--liquid-total-iterations',type=int)
    parser.add_argument('--liquid-mass-step-iterations',type=int)
    parser.add_argument('--liquid-mass-increment-kg',type=float)
    parser.add_argument('--liquid-warmup-gain',type=float)
    parser.add_argument('--tcn-warmup-seconds',type=float)
    parser.add_argument('--liquid-fade-seconds',type=float)
    parser.add_argument('--liquid-smoke',action='store_true',help='Tiny accelerated test only; never a finetuning run')
    liquid_args,remaining=parser.parse_known_args()
    sys.argv=[sys.argv[0],*remaining]
    prepare_solver_runtime(remaining)
    import torch
    from legged_gym.envs import task_registry
    from legged_gym.utils import get_args, save_hard_pact_resolved_config
    from rsl_rl.liquid_surrogate import LiquidConfig, restore_configuration
    from rsl_rl.utils import training_checkpoint as tc
    from legged_gym.envs.go2.go2_hardpact_finetune.go2_hardpact_finetune_config import LIQUID_DOMAIN_OVERRIDES
    args=get_args()
    if args.task!='go2_hardpact_finetune':raise ValueError('Use --task go2_hardpact_finetune')
    env_cfg,train_cfg=task_registry.get_cfgs(args.task,args)
    config=LiquidConfig()
    if args.state_checkpoint:
        state=torch.load(args.state_checkpoint,map_location='cpu',weights_only=False)[tc.KEY]
        # Recreate the source policy/optimizer/mechanics configuration before
        # applying ONLY the named payload change. Ordinary strict validation
        # still runs in hard_pact_checkpoint.load before any learning state moves.
        restore_configuration(env_cfg,state['resolved_config'])
        restore_configuration(train_cfg,state['resolved_training'])
        if liquid_args.liquid_smoke:
            args.load_operation='weights_only'
        elif args.load_operation=='resume':config=LiquidConfig(**state['resolved_config']['liquid'])
        elif args.load_operation!='stage_transfer':raise ValueError('Use stage_transfer or resume to retain optimizer/progress')
    elif not liquid_args.liquid_smoke:
        raise ValueError('Finetuning requires --state-checkpoint (no implicit fresh policy training)')
    options={'bundle_path':liquid_args.liquid_bundle,'tcn_warmup_seconds':liquid_args.tcn_warmup_seconds}
    for field in fields(config):
        name='liquid_'+field.name
        if hasattr(liquid_args,name):options[field.name]=getattr(liquid_args,name)
    for key,value in options.items():
        if value is not None:setattr(config,key,value)
    if liquid_args.liquid_smoke:
        from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_rss_hard_pact_configs
        Env, Train = make_rss_hard_pact_configs('coupled_ppo')
        if not args.state_checkpoint:
            env_cfg, train_cfg = Env(), Train()
        env_cfg.seed = train_cfg.seed = args.seed
        from smoke_hardpact_finetune import configure, run
        configure(args,env_cfg,train_cfg,config)
    if args.max_iterations is not None and not liquid_args.liquid_smoke:
        raise ValueError('Use --liquid-total-iterations for the stage-local finetuning budget')
    if args.load_operation=='stage_transfer' and args.target_stage!='liquid':
        raise ValueError('Use --target-stage liquid')
    config.validate();env_cfg.liquid=config
    for key,value in LIQUID_DOMAIN_OVERRIDES.items():setattr(env_cfg.domain_rand,key,value)
    train_cfg.runner.experiment_name='go2_hardpact_finetune';train_cfg.runner.run_name='go2_hardpact_finetune'
    env,env_cfg=task_registry.make_env(name=args.task,args=args,env_cfg=env_cfg)
    runner,train_cfg=task_registry.make_alg_runner(env=env,name=args.task,args=args,train_cfg=train_cfg)
    save_hard_pact_resolved_config(runner.log_dir,args.task,env_cfg,train_cfg,effective_train_cfg=runner.train_cfg)
    if liquid_args.liquid_smoke:
        if args.state_checkpoint:
            from smoke_hardpact_finetune import run_checkpoint
            run_checkpoint(env,runner,state,args.state_checkpoint);return
        run(env,runner,config);return
    remaining_updates=max(0,config.total_iterations-(runner.current_learning_iteration-env.liquid.origin_iteration))
    if args.additional_iterations is not None:remaining_updates=min(remaining_updates,args.additional_iterations)
    Path(runner.log_dir,'liquid_contract.json').write_text(json.dumps(env.liquid.contract(),indent=2)+'\n')
    print('LIQUID_START '+json.dumps(dict(origin=env.liquid.origin_iteration,next_iteration=runner.current_learning_iteration,
        remaining_iterations=remaining_updates,config=asdict(config),minimum_supported_mass_kg=env.liquid.minimum_mass)),flush=True)
    runner.learn(num_learning_iterations=remaining_updates,init_at_random_ep_len=False)


if __name__=='__main__':main()
