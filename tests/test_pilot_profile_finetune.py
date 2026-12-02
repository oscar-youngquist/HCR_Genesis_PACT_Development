"""CPU migration/replay/schedule tests; no simulator or diagnostic mechanics."""
import copy
import io
from types import SimpleNamespace as NS
import pytest
import torch
from rsl_rl.modules.actor_critic_b1z1_pact import ActorCriticB1Z1PACT
from rsl_rl.utils.pilot_profile_finetune import Schedule,migrate,FrozenColumns,WEIGHT,state_metadata,validate_resume,validate_execution
from legged_gym.envs.b1z1.pilot_profile_finetune import sample_poses,stratified_bins,TargetedInteractions


def model(profile=False):
    return ActorCriticB1Z1PACT(93,40,17,186,latent_dim=8,actor_layers=[32,16],critic_layers=[32],
        context_layers=[32,16],explicit_decoder_layers=[16],force_decoder_layers=[16],grf_decoder_layers=[16],
        film_hidden_dim=8,film_v02_enabled=True,film_profile_conditioning=profile)


def checkpoint(m):
    opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.01)
    sum(p.square().sum() for p in m.parameters()).backward();opt.step();opt.zero_grad()
    return dict(model_state_dict=copy.deepcopy(m.state_dict()),actor_optimizer=opt.state_dict(),iteration=23201,
        training_state={'contract':{'training':{'policy':dict(film_v02_enabled=True,film_history_steps=5,film_hidden_dim=8)},
            'ownership':{'actor_optimizer':[['actor.'+n for n,p in m.named_parameters()]]}}})


def test_migration_weights_moments_parity_and_replay():
    torch.manual_seed(4);a=model();s=checkpoint(a)
    # Exercise nonidentity trained modulation, not only zero-initialized heads.
    with torch.no_grad():a.film.network[-1].weight.normal_(std=.04)
    s['model_state_dict']=copy.deepcopy(a.state_dict());new=migrate(s)
    b=model(True);b.load_state_dict(new['model_state_dict'])
    torch.testing.assert_close(new['model_state_dict'][WEIGHT][:,:40],s['model_state_dict'][WEIGHT],rtol=0,atol=0)
    assert not new['model_state_dict'][WEIGHT][:,40:].any()
    for key,value in s['model_state_dict'].items():
        if key!=WEIGHT:torch.testing.assert_close(value,new['model_state_dict'][key],rtol=0,atol=0)
    optimizer=torch.optim.Adam(b.parameters(),lr=.001);optimizer.load_state_dict(new['actor_optimizer'])
    w=b.film.network[0].weight
    assert optimizer.state[w]['exp_avg'].shape==(8,52)
    assert not optimizer.state[w]['exp_avg'][:,40:].any()
    for step in range(7):
        obs=torch.randn(3,93);obs[:,-18:-6]=torch.rand(3,12);hist=torch.randn(3,186)
        rng=torch.get_rng_state();x=a.act(obs,hist);torch.set_rng_state(rng);y=b.act(obs,hist)
        torch.testing.assert_close(x,y,rtol=2e-5,atol=2e-6)
        saved=b.last_context;mean=b.action_mean.clone();lp=b.get_actions_log_prob(y).clone()
        history=b._film_history.clone()
        b.update_distribution(obs,hist,latent_noise=saved['latent_noise'],detach_context=True,
            film_tracking_history=saved['film_tracking_history'])
        torch.testing.assert_close(mean,b.action_mean)
        torch.testing.assert_close(lp,b.get_actions_log_prob(y))
        torch.testing.assert_close(history,b._film_history)
        if step==3:
            done=torch.tensor([True,False,True]);a.reset(done);b.reset(done)
    # Current profiles append AFTER the exact shared 40-feature preprocessing.
    captured=[]
    hook=b.film.network.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
    b.act_inference(obs,hist);hook.remove()
    torch.testing.assert_close(captured[-1][:,40:],obs[:,-18:-6])
    torch.testing.assert_close(captured[-1][:,:40],b.film.prepare_condition(b._film_history.flatten(1)))


def test_frozen_columns_moments_release_and_roundtrip():
    b=model(True);opt=torch.optim.Adam(b.parameters(),lr=.001,weight_decay=.1)
    frozen=FrozenColumns(b.film.network[0].weight,opt);s=Schedule(2,2,2)
    w=frozen.parameter;old=w[:,:40].detach().clone()
    for update in range(2):
        frozen.set_update(s,update);opt.zero_grad();w.sum().backward();opt.step()
        assert not w[:,40:].any()
        assert not opt.state[w]['exp_avg'][:,40:].any()
        assert not opt.state[w]['exp_avg_sq'][:,40:].any()
    assert not torch.equal(old,w[:,:40])
    frozen.set_update(s,2);opt.zero_grad();w.sum().backward()
    assert w.grad[:,40:].abs().sum()>0
    opt.step();assert w[:,40:].abs().sum()>0
    payload=dict(model_state_dict=b.state_dict(),actor_optimizer=opt.state_dict(),iteration=23204,
        training_state=dict(next_iteration=23204,contract=dict(training=dict(policy=dict(
            film_profile_conditioning=True,film_v02_enabled=True,film_history_steps=5,film_hidden_dim=8)),
            ownership={'actor_optimizer':[['actor.'+n for n,p in b.named_parameters()]]})),
        pilot_profile_finetune=state_metadata(23201,3,s))
    f=io.BytesIO();torch.save(payload,f);f.seek(0);restored=torch.load(f,weights_only=False)
    state,s2=validate_resume(restored);assert s2.at(state['completed_updates'])==s.at(3)
    c=model(True);c.load_state_dict(restored['model_state_dict']);opt2=torch.optim.Adam(c.parameters());opt2.load_state_dict(restored['actor_optimizer'])
    torch.testing.assert_close(c.film.network[0].weight,w)
    torch.testing.assert_close(opt2.state[c.film.network[0].weight]['exp_avg'],opt.state[w]['exp_avg'])


@pytest.mark.parametrize('i,phase,fraction,sigma',[(0,0,0,1),(999,0,0,1),(1000,1,0,1),
    (1500,1,.3,1),(1999,1,.5994,1),(2000,2,.6,1),(2750,2,.6,.75),(3500,3,.6,.5),(9999,3,.6,.5)])
def test_schedule_boundaries(i,phase,fraction,sigma):
    result=Schedule().at(i)
    assert result['phase']==phase and result['targeted_fraction']==pytest.approx(fraction)
    assert result['tracking_ee_sigma']==pytest.approx(sigma)


@pytest.mark.parametrize('completed',[0,999,1000,1999,2000,3499,3500,9999])
def test_fixed_production_budget_survives_resume(completed):
    meta=state_metadata(23201,completed,Schedule(),total_updates=10000)
    validate_execution(smoke=False,environments=10240,saved_environments=10240,
        updates=10000,schedule=Schedule(**meta['schedule']),previous=meta)
    assert meta['total_updates']-completed==10000-completed
    assert meta['origin_iteration']+meta['total_updates']==33201


@pytest.mark.parametrize('change',[dict(environments=4096),dict(saved_environments=4096),
    dict(updates=12000),dict(schedule=Schedule(1,2,2)),dict(previous={'total_updates':5000})])
def test_production_cannot_reduce_count_restart_budget_or_compress_schedule(change):
    args=dict(smoke=False,environments=10240,saved_environments=10240,updates=10000,schedule=Schedule())
    args.update(change)
    with pytest.raises(ValueError):validate_execution(**args)


def test_reduced_smoke_count_and_compressed_schedule_are_explicit():
    validate_execution(smoke=True,environments=64,saved_environments=10240,updates=12,schedule=Schedule(1,2,2))


def test_bins_balance_partial_calls_and_reproducibility():
    family=torch.arange(5).repeat_interleave(120);c=torch.zeros(5,dtype=torch.long)
    bins=torch.cat([stratified_bins(family[:177],c),stratified_bins(family[177:],c)])
    for f in range(5):assert torch.bincount(bins[family==f]).tolist()==[20]*6
    bounds=torch.tensor([[.4,.9],[-1.256,1.047],[-1.2,1.2]])
    torch.manual_seed(31);a=sample_poses(bins,bounds);torch.manual_seed(31);b=sample_poses(bins,bounds)
    torch.testing.assert_close(a,b)
    assert ((a>=bounds[:,0])&(a<=bounds[:,1])).all()
    assert torch.equal(((a[:,0]-.4)/.25).long(),bins%2)
    assert torch.equal(((a[:,1]+1.256)/((1.047+1.256)/3)).long(),bins//2)


def test_profile_condition_requires_explicit_layout():
    with pytest.raises(ValueError,match='93-D'):
        ActorCriticB1Z1PACT(81,40,17,162,film_profile_conditioning=True,film_v02_enabled=True)


def test_bad_resume_counter_rejected():
    with pytest.raises(ValueError,match='counters'):
        validate_resume(dict(iteration=10,pilot_profile_finetune=state_metadata(10,2,Schedule())))


def test_sampler_pairs_bins_signed_profiles_partial_reset_and_loading():
    from legged_gym.envs.b1z1.pilot_interactions import InteractionCfg
    n=1200
    e=NS(device='cpu',num_envs=n,dt=.02,max_episode_length=1000,
        cfg=NS(profile_finetune=dict(settling_timeout_s=10.,pose_attempts=8,smoke=False,onset_s=8.,settle_tolerance_m=.08,family_weights=[.3,.3,.2,.1,.1]),
               compliance=NS(ee_gain=[.005]*3),
               commands=NS(heading_command=False,apply_ee_external_forces=True)),
        finetune_schedule={'targeted_fraction':1.},commands=torch.zeros(n,6),
        ee_goal_sphere=torch.tensor([.55,0.,0.]).repeat(n,1),
        collision_lower_limits=torch.tensor([-.9,-.2,-.7]),collision_upper_limits=torch.tensor([.1,.2,-.05]),
        underground_limit=-.7,traj_total_timesteps=torch.ones(n),traj_timesteps=torch.ones(n),
        goal_timer=torch.ones(n)*100,episode_length_buf=torch.ones(n)*400,external_force_scale=1.)
    e.compliance=NS(profile=torch.zeros(n,12),bounds=torch.tensor([[.4,.9],[-1.256,1.047],[-1.2,1.2]]),coverage=NS(weights=None))
    e.collision_check=lambda ids:torch.zeros(len(ids),dtype=torch.bool)
    e.simulator=NS(ee_pos=torch.zeros(n,3),base_pos=torch.zeros(n,3),base_quat=torch.tensor([0.,0.,0.,1.]).repeat(n,1))
    e.compliance.nominal=lambda _: (e.simulator.ee_pos,None)
    native=NS(env=e,cfg=InteractionCfg(),controlled=torch.zeros(n,dtype=torch.bool),
        reset=lambda ids:None,keep_commands=lambda ids:None,apply=lambda output,ids,ee:None)
    torch.manual_seed(15);sampler=TargetedInteractions(native);ids=torch.arange(n);sampler.reset(ids)
    counts=torch.bincount(sampler.target_family,minlength=5).float()/n
    torch.testing.assert_close(counts,torch.tensor([.3,.3,.2,.1,.1]),atol=.04,rtol=0)
    assert (sampler.attempted>0).all()
    for j in range(0,n,2):
        f=sampler.target_family[j].item()
        if f in (0,1):
            assert set(sampler.target_family[j:j+2].tolist())=={0,1}
            torch.testing.assert_close(e.ee_goal_sphere[j],e.ee_goal_sphere[j+1])
            torch.testing.assert_close(sampler.direction[j],sampler.direction[j+1])
    assert not e.compliance.profile[sampler.target_family==1,:6].any()
    mixed=(sampler.target_family==3)&~sampler.rejected
    assert (sampler.direction[mixed].ne(0).sum(-1)==2).all()
    assert (e.compliance.profile[mixed,:6].gt(0).sum(-1)==1).all()
    out=torch.ones(n,3);sampler.apply(out,ids,True)
    e.episode_length_buf+=50;sampler.apply(out,ids,True)
    assert torch.isfinite(out).all()
    assert not out[sampler.target_family==4].any()
    eligible=~sampler.rejected&(sampler.target_family!=4)
    torch.testing.assert_close(out[eligible].norm(dim=-1),sampler.force[eligible])
    keep=e.ee_goal_sphere[12:].clone();profiles=e.compliance.profile[12:].clone()
    sampler.reset(ids[:12]);torch.testing.assert_close(e.ee_goal_sphere[12:],keep)
    torch.testing.assert_close(e.compliance.profile[12:],profiles)


def test_real_checkpoint_migration_parity_when_available():
    from pathlib import Path
    import inspect
    import os
    device=torch.device(os.environ.get('PILOT_TEST_GPU','cpu'))
    path=Path(__file__).resolve().parents[1]/'logs/b1z1/b1z1_pact_lab/Nov26_10-36-04_b1z1_pact_improved/model_23200.pt'
    if not path.exists():pytest.skip('Original local checkpoint unavailable')
    s=torch.load(path,map_location='cpu',weights_only=False);c=s['training_state']['contract'];p=c['training']['policy'];e=c['environment']['env']
    keys={k:v for k,v in p.items() if k in inspect.signature(ActorCriticB1Z1PACT).parameters}
    keys.update(latent_dim=p['cenet_latent_dim'],context_layers=p['cenet_enc_layers'],explicit_dim=e['num_explicit_recon_obs'])
    args=(e['num_observations'],e['num_privileged_obs']*e['num_priv_stack'],e['num_actions'],e['num_observations']*e['num_obs_hist'])
    a=ActorCriticB1Z1PACT(*args,**keys).to(device);a.load_state_dict(s['model_state_dict'])
    b=ActorCriticB1Z1PACT(*args,**keys,film_profile_conditioning=True).to(device);new=migrate(s);b.load_state_dict(new['model_state_dict'])
    obs=torch.randn(4,93,device=device);obs[:,-18:-6]=torch.rand(4,12,device=device);hist=torch.randn(4,93*32,device=device)
    with torch.no_grad():
        rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else torch.get_rng_state()
        x=a.act(obs,hist)
        if device.type=='cuda':torch.cuda.set_rng_state(rng,device)
        else:torch.set_rng_state(rng)
        y=b.act(obs,hist)
    torch.testing.assert_close(x,y,atol=2e-5,rtol=2e-5)
    for key,value in s['model_state_dict'].items():
        if key!=WEIGHT:torch.testing.assert_close(value,new['model_state_dict'][key],rtol=0,atol=0)
    names=c['ownership']['actor_optimizer']
    for ns,group in zip(names,s['actor_optimizer']['param_groups']):
        for name,index in zip(ns,group['params']):
            if name=='actor.'+WEIGHT:
                for key in ('exp_avg','exp_avg_sq'):
                    torch.testing.assert_close(new['actor_optimizer']['state'][index][key][:,:40],s['actor_optimizer']['state'][index][key],atol=0,rtol=0)


def test_final_checkpoint_publication_includes_metadata_atomically(tmp_path):
    # Exercise the actual nested launcher's save override without starting Lab.
    import ast
    import tempfile
    from pathlib import Path
    from rsl_rl.utils.b1z1_training_checkpoint import atomic_save
    source=Path(__file__).resolve().parents[1]/'legged_gym/scripts/train_pilot_profile_finetune.py'
    node=next(n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.ClassDef) and n.name=='Runner')
    class Native:
        def save(self,path,iteration=None):torch.save({'iteration':iteration},path)
    context=dict(B1Z1PACTRunner=Native,torch=torch,Path=Path,tempfile=tempfile,args=NS(output_dir=tmp_path,iterations=10000),
        atomic_save=atomic_save,state_metadata=state_metadata,origin=100,schedule=Schedule(),method=None,
        env=NS(interactions=NS(counters=torch.arange(5))))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),context)
    runner=context['Runner']();path=tmp_path/'final.pt';runner.save(path,102)
    saved=torch.load(path,weights_only=False)
    assert saved['pilot_profile_finetune']['completed_updates']==2
    original=path.read_bytes()
    def failed(*args):raise OSError('publication failed')
    context['atomic_save']=failed
    with pytest.raises(OSError):runner.save(path,103)
    assert path.read_bytes()==original
    assert list(tmp_path.iterdir())==[path]
