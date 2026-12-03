"""Evaluation bridge and receiving-link native impulse audit; no policy inputs."""
import torch
import genesis as gs
from genesis.utils.misc import ti_to_torch
from legged_gym.simulator.genesis_simulator_pact import GenesisSimulator_PACT
from legged_gym.simulator.genesis_simulator_pact_liquid import LiquidSceneMixin
from .physics import aggregates, rotate
from .rss_impulses import ParticleImpulseReduction, LinkImpulseAudit

class GenesisRSSSPH(LiquidSceneMixin, GenesisSimulator_PACT):
    def _check_base_pos_out_of_bound(self):
        # A robot-only teleport would manufacture liquid motion. Report geometry
        # crossing in telemetry, retaining the original position for termination.
        p=self._robot.get_pos()
        self._base_pos_out_of_bounds_buf.copy_((p[:,0]<=self._terrain_x_range[0])|
            (p[:,0]>=self._terrain_x_range[1])|(p[:,1]<=self._terrain_y_range[0])|
            (p[:,1]>=self._terrain_y_range[1]))

class LiquidImpulseCapture:
    def __init__(self,sim):
        self.sim=sim;self.native=sim._scene.sim;self.coupler=self.native.coupler
        self.rigid=self.native.rigid_solver;self.sph=self.native.sph_solver
        if type(self.coupler).__name__!='LegacyCoupler' or not self.coupler._rigid_sph:
            raise RuntimeError('Requires audited LegacyCoupler rigid-SPH path')
        if any(getattr(self.coupler,k,False) for k in ('_mpm_sph','_fem_sph')) or self.sph._ffs:
            raise RuntimeError('Other fluid couplings/force fields unsupported')
        self.device=sim._device; self.n=sim._num_envs
        links=set(range(sim._robot.link_start,sim._robot.link_start+sim._robot.n_links))
        for entity,_ in sim.liquid_attachment_targets:
            links.update(range(entity.link_start,entity.link_start+entity.n_links))
        self.links=torch.tensor(sorted(links),device=self.device,dtype=torch.long)
        self.mass=self.sph.particles_info.mass.to_torch(device=self.device)
        self.rho=self.sph.particles_info.rho.to_torch(device=self.device)
        self.impulse=torch.zeros(self.n,6,device=self.device)
        self.all_impulse=torch.zeros_like(self.impulse)
        self.closure=torch.zeros(self.n,3,device=self.device)
        self.native_fields=dict(position=self.sph.particles_reordered.pos,
            velocity=self.sph.particles_reordered.vel,mass=self.sph.particles_info_reordered.mass,
            active=self.sph.particles_ng_reordered.active,force=self.rigid.links_state.cfrc_coupling_vel,
            moment=self.rigid.links_state.cfrc_coupling_ang,origin=self.rigid.links_state.root_COM)
        # Use Genesis's own Torch interop (also used by its public readbacks),
        # not ad-hoc DLPack or a CPU round trip. Native buffers remain owned by
        # this scene. Only quantities mutated by couple() need a before copy.
        self.views=({k:ti_to_torch(v,copy=False) for k,v in self.native_fields.items()}
                    if gs.use_zerocopy else None)
        self.other_links=torch.tensor(sorted(set(range(self.read('force').shape[0]))-links),device=self.device,dtype=torch.long)
        self.reduction=ParticleImpulseReduction(self.read('position'))
        self.old_velocity=torch.empty_like(self.read('velocity'))
        self.audit=LinkImpulseAudit(self.read('force'),self.other_links)
        self.closure_delta=torch.empty_like(self.closure)
        from .payload import geometry
        g=geometry(sim.liquid_properties,sim._cfg.liquid.mount_height,sim._cfg.liquid.lid_overlap)
        self.outer_lower=torch.tensor(g['outer_lower_B'],device=self.device)
        self.outer_upper=torch.tensor(g['outer_upper_B'],device=self.device)
        self.original=self.coupler.couple;self.coupler.couple=self.couple
        self.dt=float(self.rigid.substep_dt);self.calls=0

    def begin(self):
        self.impulse.zero_();self.all_impulse.zero_();self.closure.zero_();self.calls=0

    def read(self,name):
        return self.views[name] if self.views is not None else ti_to_torch(self.native_fields[name],copy=True)

    def couple(self,f):
        self.audit.begin(self.read('force'),self.read('moment'))
        self.old_velocity.copy_(self.read('velocity'))
        old_x=self.read('position');mass=self.read('mass');active=self.read('active')
        self.original(f)
        # Genesis stores NEGATIVE applied coupling force, with moments about
        # root_COM (not each link origin). Convert to fixed world origin before
        # summing across native steps. Buffers are read before post-coupling clear.
        total_force,other_force,other_moment=self.audit.end(
            self.read('force'),self.read('moment'),self.read('origin'),self.dt)
        new_v=self.read('velocity')
        # The original collection method is authoritative: pre/post coupling
        # particle momentum changes, at the native operator-split positions.
        # Per-link buffers are only an audit and ground/other-body exclusion.
        impulse,world_moment=self.reduction(old_x,self.old_velocity,new_v,mass,active)
        # Subtract only actual other-body impulses (normally one ground link).
        # Avoid summing all robot links twice and cancellation of large equal
        # totals when the liquid never touches ground.
        self.all_impulse[:,:3].add_(impulse)
        self.all_impulse[:,3:].add_(world_moment)
        self.impulse[:,:3].add_(impulse).sub_(other_force)
        self.impulse[:,3:].add_(world_moment).sub_(other_moment)
        torch.sub(total_force,impulse,out=self.closure_delta)
        self.closure.add_(self.closure_delta)
        self.calls+=1

    def state(self):
        s=self.sim;pos=s._robot.get_pos();quat=s._robot.get_quat()
        x=s._liquid.get_particles_pos();vel=s._liquid.get_particles_vel()
        mass=self.mass[None].expand(self.n,-1)
        result=aggregates(x,vel,mass,pos,quat,s._robot.get_vel(),s._robot.get_ang())
        local=rotate(quat[:,None],x-pos[:,None],True)
        inside=((local>=self.outer_lower) & (local<=self.outer_upper)).all(-1)
        duration=self.calls*self.dt
        denom=max(duration,1e-12)
        moment=self.impulse[:,3:]-torch.cross(pos,self.impulse[:,:3],dim=-1)
        result.update(reaction_interval_world=torch.cat((self.impulse[:,:3],moment),-1)/denom,
            reaction_interval_body=torch.cat((rotate(quat,self.impulse[:,:3],True),rotate(quat,moment,True)),-1)/denom,
            other_body_impulse_world=self.all_impulse-self.impulse,
            coupling_closure_impulse=self.closure.clone(),
            contained_fraction=inside.float().mean(-1),active_fraction=s._liquid.get_particles_active().float().mean(-1),
            reaction_valid=torch.full((self.n,),duration>0,device=self.device,dtype=torch.bool),
            interval_s=torch.full((self.n,),duration,device=self.device))
        return result

    def close(self):self.coupler.couple=self.original
