import os

from legged_gym import *
from legged_gym.envs import *
from legged_gym.utils import (
    get_args, init_genesis, save_hard_pact_resolved_config, task_registry,
)
import shutil

def train(args):
    # Training-only default: saved-contract evaluation and other task families
    # continue through their existing paths. The selected task owns its ablations.
    if SIMULATOR == 'isaaclab_b1z1_pact':
        from legged_gym.envs.b1z1.b1z1_pact.training import registered_variant, run_registered
        if registered_variant(args.task) is not None:
            return run_registered(args)
    if "genesis" in SIMULATOR:
        init_genesis(args, gs)
    # Make environment and algorithm runner
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    
    # Copy env.py and env_config.py to log_dir for backup
    log_dir = ppo_runner.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    # Record physical label semantics independently of policy/checkpoint format.
    grf_semantics = getattr(getattr(env, "simulator", None), "grf_semantics", None)
    if grf_semantics is not None:
        import json
        with open(os.path.join(log_dir, "grf_semantics.json"), "w") as stream:
            json.dump(grf_semantics, stream, indent=2)
    if args.task.startswith("b1z1_pact_ab"):
        # Dynamic variants share source files rather than per-task copies.
        import inspect
        import json
        from dataclasses import asdict
        from legged_gym.utils.helpers import class_to_dict, _json_config_value
        from rsl_rl.b1z1_pact_ablations import B1Z1_PACT_ABLATIONS
        from legged_gym.envs.b1z1.b1z1_pact import ablation_configs
        from legged_gym.envs.b1z1.b1z1_pact import b1z1_pact_config
        import rsl_rl.b1z1_pact_ablations as feature_matrix
        # Archive inherited defaults as well as the small selector. The resolved
        # JSON below remains authoritative after command-line/runtime overrides.
        for source in (b1z1_pact_config, feature_matrix):
            shutil.copy(inspect.getfile(source), log_dir)
        robot_file_path = inspect.getfile(type(env))
        robot_config_path = inspect.getfile(ablation_configs)
        with open(os.path.join(log_dir, "b1z1_pact_resolved_config.json"), "w") as stream:
            json.dump(_json_config_value({"task": args.task,
                       "features": asdict(B1Z1_PACT_ABLATIONS[env_cfg.ablation_variant]),
                       "environment": class_to_dict(env_cfg),
                       "training": class_to_dict(train_cfg),
                       "effective_algorithm": ppo_runner.alg.cfg}), stream, indent=2)
    elif args.task.startswith("go2_hard_pact_"):
        # Ablation task names intentionally have no copied environment files;
        # archive the one shared implementation/config instead.
        robot_file_path = os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs", "go2", "go2_hard_pact", "go2_hard_pact.py")
        robot_config_path = os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs", "go2", "go2_hard_pact", "go2_hard_pact_config.py")
    elif env_cfg.asset.name == args.task:
        robot_file_path = os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs", env_cfg.asset.name, args.task+".py")
        robot_config_path = os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs", env_cfg.asset.name, args.task+"_config.py")
    else:
        robot_file_path = os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs", env_cfg.asset.name, args.task, args.task+".py")
        robot_config_path = os.path.join(LEGGED_GYM_ROOT_DIR, "legged_gym", "envs", env_cfg.asset.name, args.task, args.task+"_config.py")
    
    shutil.copy(robot_file_path, log_dir)
    shutil.copy(robot_config_path, log_dir)
    # HardPACT registrations use thin dynamic backend/ablation subclasses.
    # Persist one authoritative resolved snapshot so inherited PACT values,
    # command-line overrides, and the selected feature matrix are all present
    # without copying a chain of partially overlapping Python source files.
    save_hard_pact_resolved_config(
        log_dir, args.task, env_cfg, train_cfg,
        effective_train_cfg=getattr(ppo_runner, "train_cfg", None),
    )
    
    # Start training session
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == '__main__':
    args = get_args()
    if args.debug:
        args.num_envs = 1
    train(args)
