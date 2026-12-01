"""Capture configuration checks without initializing Genesis."""
import ast
from types import SimpleNamespace as NS
import pytest
from liquid_collection.media import configure
from liquid_collection.payload import PRESETS, validate_payload
from liquid_collection.visualize import parser


def test_opt_in():
    a=parser().parse_args([])
    assert a.capture is None and a.num_envs==2


def test_presets_valid_unmodified():
    names={'two_liters_water_default','four_liters_water_default','six_liters_water_default'}
    for n in ast.parse(PRESETS.read_text()).body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets):
            validate_payload(ast.literal_eval(n.value),.1,particle_size=.010)


def test_terrain_scope():
    cfg=NS(viewer=NS(),terrain=NS(terrain_proportions=[.1,.1,.25,.25,.2,.1]))
    configure(cfg,dict(resolution=(1920,1080),capture_terrain='stairs'))
    assert cfg.terrain.terrain_kwargs['step_height']==-.056
    assert cfg.terrain.terrain_kwargs['platform_size']==4.
    cfg.terrain.terrain_proportions[2]=0
    with pytest.raises(ValueError,match='outside saved'):
        configure(cfg,dict(resolution=(1920,1080),capture_terrain='stairs'))


def test_capture_disturbance_defaults():
    a=parser().parse_args([])
    assert a.excitation=='none' and not a.camera_heading_relative
    assert a.feature_platform is None


def test_obstacles_and_small_platform():
    cfg=NS(viewer=NS(),terrain=NS(terrain_proportions=[.1,.1,.25,.25,.2,.1]))
    configure(cfg,dict(resolution=(1920,1080),capture_terrain='obstacles',feature_platform=1.))
    assert cfg.terrain.terrain_kwargs['max_height']==.055
    assert cfg.terrain.terrain_kwargs['platform_size']==1.


@pytest.mark.parametrize('mode',['torso_push','liquid_kick'])
def test_single_excitation_and_force_removal(mode):
    import torch
    from liquid_collection.media import Excitation
    forces=[]; velocities=[]; cleared=[]
    robot=NS(get_pos=lambda:torch.zeros(1,3), get_quat=lambda:torch.tensor([[1.,0.,0.,0.]]),base_link=NS(idx=2))
    initial=torch.ones(1,8,3)
    liquid=NS(get_particles_vel=lambda:initial.clone(),set_particles_vel=lambda v:velocities.append(v))
    solver=NS(apply_links_external_force=lambda f,**kw:forces.append(f.clone()),clear_external_force=lambda:cleared.append(True))
    scene=NS(step=lambda:None,sim=NS(rigid_solver=solver))
    sim=NS(_robot=robot,_liquid=liquid,_scene=scene,_cfg=NS(sim=NS(dt=.01),control=NS(decimation=1)))
    args=NS(excitation=mode,excitation_time=.1,push_duration=.2,excitation_direction=(0.,1.),push_force=30.,kick_speed=.2)
    record={'events':[]}; hook=Excitation(sim,args,record)
    for i in range(50):
        hook.time=i*.01;scene.step()
    hook.close()
    assert sum(e['kind']=='trigger' for e in record['events'])==1
    if mode=='torso_push':
        assert 20 <= len(forces) <= 21
        assert record['force_cleared_on_exit'] and cleared
        assert sum(e['kind']=='force_removed' for e in record['events'])==1
    else:
        assert len(velocities)==1
        torch.testing.assert_close(velocities[0],initial+torch.tensor([0.,.2,0.]))


def test_collection_difficulty_formulas():
    cfg=NS(viewer=NS(),terrain=NS(terrain_proportions=[.1,.1,.25,.25,.2,.1]))
    for terrain,key,expected in [('slope','slope',.2),('stairs','step_height',-.12),('obstacles','max_height',.12),('rough','max_height',.07)]:
        configure(cfg,dict(resolution=(1920,1080),capture_terrain=terrain,terrain_difficulty=.5))
        assert cfg.terrain.terrain_kwargs[key]==pytest.approx(expected)


def test_fill_lighting_opt_in():
    a=parser().parse_args([])
    assert a.fill_light==0 and a.ambient_light is None
    cfg=NS(viewer=NS(),terrain=NS())
    configure(cfg,dict(resolution=(1920,1080),capture_terrain='flat'))
    assert not hasattr(cfg.viewer,'capture_fill_lights')
    configure(cfg,dict(resolution=(1920,1080),capture_terrain='flat',fill_light=2.5,ambient_light=.18))
    assert cfg.viewer.capture_fill_lights[0]['intensity']==2.5
    assert cfg.viewer.capture_ambient_light==(.18,)*3
