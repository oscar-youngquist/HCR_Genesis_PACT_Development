"""Four-control-step native decoder/transition smoke, without a PPO training run."""
import os
import sys
os.environ.setdefault('SIMULATOR','isaaclab')
import torch
from legged_gym.envs import task_registry
from legged_gym.utils import get_args
from rsl_rl.modules.hard_pact_physics import DeploymentPhysicsHeads, GRFSwingConfig

args=get_args()
cfg,_=task_registry.get_cfgs(args.task,args)
cfg.terrain.num_rows=cfg.terrain.num_cols=2
cfg.terrain.max_init_terrain_level=1
env,_=task_registry.make_env(args.task,args,env_cfg=cfg)
heads=DeploymentPhysicsHeads(latent_dim=16,explicit_dim=cfg.env.num_explicit_recon_obs,
    grf_hidden_layers=(16,),wrench_hidden_layers=(16,),
    grf_scale_n=list(cfg.sim.grf.prediction_scale_n)*4,
    wrench_scale=cfg.deployment_physics.wrench_scale,
    wrench_qp_clip=cfg.deployment_physics.wrench_qp_clip,
    grf_swing=GRFSwingConfig(True,.5,.1)).to(env.device)
try:
    for step in range(4):
        with torch.no_grad():
            env.step(torch.zeros_like(env.actions))
        packet=env.extras['hard_pact_transition']
        assert packet['interval_swing_mask'].shape==(env.num_envs,4)
        assert packet['interval_swing_mask'].dtype==torch.bool
        assert torch.isfinite(packet['nominal_torque']).all()
        z=torch.randn(env.num_envs,16,device=env.device,requires_grad=True)
        e=torch.randn(env.num_envs,cfg.env.num_explicit_recon_obs,device=env.device,requires_grad=True)
        previous=packet['previous_executed_torque'].detach().requires_grad_()
        nominal=packet['nominal_torque'].detach().requires_grad_()
        result=heads(z,e,previous,nominal)
        loss,stats=heads.swing_grf_auxiliary(z,e,previous,result.grf_normalized,
            packet['physics_valid_mask'],nominal,packet['interval_swing_mask'])
        heads.zero_grad();loss.backward()
        assert all(x.grad is None for x in (z,e,previous,nominal))
        assert all(x.grad is None for x in heads.wrench_head.parameters())
        assert torch.isfinite(loss)
        if step==1:
            env.reset_idx(torch.tensor([0],device=env.device))
            assert not env.grf_processor.interval_loaded[0].any()
        if step==2:
            assert packet['previous_executed_torque'][0].eq(0).all()
    print('PASS: 4 native control intervals; finite v3 heads, measured swing labels, GRF-only gradients, partial reset and zero previous torque',flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
