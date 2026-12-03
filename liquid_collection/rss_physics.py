"""Evaluation bridge and receiving-link native impulse audit; no policy inputs."""
import torch
import time
import genesis as gs
from genesis.utils.misc import ti_to_torch
from legged_gym.simulator.genesis_simulator_pact import GenesisSimulator_PACT
from legged_gym.simulator.genesis_simulator_pact_liquid import LiquidSceneMixin
from .physics import aggregates, rotate
from .rss_impulses import ParticleImpulseReduction, LinkImpulseAudit

class GenesisRSSSPH(LiquidSceneMixin, GenesisSimulator_PACT):
    """Evaluation state refresh, deliberately no legacy Pinocchio workers."""
    def _create_async_pino_workers(self):
        raise RuntimeError('Pinocchio worker path is forbidden in RSS evaluation')

    def _get_pinn_wb_dynamics(self):
        raise RuntimeError('Unused training dynamics requested in RSS evaluation')

    def _create_sim(self):
        self.rss_startup_times={}
        start=time.perf_counter();super()._create_sim()
        self.rss_startup_times['terrain_scene_creation_s']=time.perf_counter()-start

    def _add_payload(self):
        start=time.perf_counter();super()._add_payload()
        self.rss_startup_times['liquid_tank_asset_creation_s']=time.perf_counter()-start

    def _create_envs(self):
        start=time.perf_counter();super()._create_envs()
        self.rss_startup_times['assets_build_and_rest_validation_s']=time.perf_counter()-start

    def init_ground_contacts(self):
        from .rss_contacts import NativeGroundContacts
        self.ground_contacts=NativeGroundContacts(self)
        original=self._scene.step
        def step(*a,**kw):
            self.ground_contacts.begin()
            result=original(*a,**kw)
            self.ground_contacts.finish()
            return result
        self._scene.step=step

    def hard_pact_foot_normal_forces_world(self):
        return self.ground_contacts.normal[:,[self._robot.link_start+i for i in self._feet_indices]]

    def hard_pact_foot_forces_world(self):
        mode=getattr(self._cfg.sim.grf,'force_mode','normal_only')
        if mode not in ('total','normal_only'):raise ValueError('Unknown saved GRF mode')
        values=self.ground_contacts.total if mode=='total' else self.ground_contacts.normal
        return values[:,[self._robot.link_start+i for i in self._feet_indices]]

    def post_physics_step(self,advance=True):
        from legged_gym.utils.math_utils import get_euler_xyz,quat_rotate_inverse
        if advance:self.common_step_counter+=1
        self._base_pos.copy_(self._robot.get_pos());self._check_base_pos_out_of_bound()
        self._base_quat_gs.copy_(self._robot.get_quat());self._base_quat.copy_(self.hard_pact_base_quat_xyzw())
        self._base_euler.copy_(get_euler_xyz(self._base_quat))
        self._base_world_lin_vel.copy_(self._robot.get_vel());self._base_world_ang_vel.copy_(self._robot.get_ang())
        self._base_lin_vel.copy_(quat_rotate_inverse(self._base_quat,self._base_world_lin_vel))
        self._base_ang_vel.copy_(quat_rotate_inverse(self._base_quat,self._base_world_ang_vel))
        self._projected_gravity=quat_rotate_inverse(self._base_quat,self._global_gravity)
        self._dof_pos.copy_(self._robot.get_dofs_position(self._dof_indices))
        self._dof_vel.copy_(self._robot.get_dofs_velocity(self._dof_indices))
        self._dof_tau.copy_(self._robot.get_dofs_control_force(self._dof_indices))
        if hasattr(self,'ground_contacts'):
            self._link_contact_forces.copy_(self.ground_contacts.total[:,self._robot.link_start:self._robot.link_end])
            self._grfs_buf.copy_(self.hard_pact_foot_forces_world().flatten(1))
        self._feet_pos.copy_(self._robot.get_links_pos()[:,self._feet_indices])
        self._feet_vel.copy_(self._robot.get_links_vel()[:,self._feet_indices])
        if self._cfg.asset.obtain_link_contact_states:
            self._link_contact_states=(self._link_contact_forces[:,self._contact_state_link_indices].norm(dim=-1)>1.).float()
        if self._cfg.terrain.measure_heights:
            self._update_surrounding_heights()
            if self._cfg.terrain.obtain_terrain_info_around_feet:self._calc_terrain_info_around_feet()

    def reset_idx(self,ids):
        if hasattr(self,'rss_reset_seeds') and ids.numel():
            import random
            import numpy as np
            # Reset-only, not physics hot path: each episode owns realized
            # property sampling regardless of worker capacity or failure order.
            for slot in ids.tolist():
                seed=self.rss_reset_seeds[slot]
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                super().reset_idx(ids.new_tensor([slot]))
        else:super().reset_idx(ids)
        if hasattr(self,'ground_contacts'):self.ground_contacts.reset(ids)
        if ids.numel():
            self._robot.control_dofs_force(torch.zeros(len(ids),12,device=self._device),self._dof_indices,envs_idx=ids)
            for name in ('_torques','_hard_pact_executed_torque'):
                value=getattr(self,name,None)
                if torch.is_tensor(value):value[ids]=0

    def _check_base_pos_out_of_bound(self):
        # A robot-only teleport would manufacture liquid motion. Report geometry
        # crossing in telemetry, retaining the original position for termination.
        p=self._robot.get_pos()
        self._base_pos_out_of_bounds_buf.copy_((p[:,0]<=self._terrain_x_range[0])|
            (p[:,0]>=self._terrain_x_range[1])|(p[:,1]<=self._terrain_y_range[0])|
            (p[:,1]>=self._terrain_y_range[1]))
        if hasattr(self,'assigned_tile_bounds'):
            lo,hi=self.assigned_tile_bounds
            self.assigned_tile_departed=((p[:,:2]<lo)|(p[:,:2]>=hi)).any(-1)
            self._base_pos_out_of_bounds_buf |= self.assigned_tile_departed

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
        from .rss_outcomes import active_liquid_aggregates
        result=active_liquid_aggregates(x,vel,mass,s._liquid.get_particles_active(),pos,quat,
            s._robot.get_vel(),s._robot.get_ang(),self.outer_lower,self.outer_upper)
        duration=self.calls*self.dt
        denom=max(duration,1e-12)
        moment=self.impulse[:,3:]-torch.cross(pos,self.impulse[:,:3],dim=-1)
        result.update(reaction_interval_world=torch.cat((self.impulse[:,:3],moment),-1)/denom,
            reaction_interval_body=torch.cat((rotate(quat,self.impulse[:,:3],True),rotate(quat,moment,True)),-1)/denom,
            other_body_impulse_world=self.all_impulse-self.impulse,
            coupling_closure_impulse=self.closure.clone(),
            reaction_valid=torch.full((self.n,),duration>0,device=self.device,dtype=torch.bool),
            interval_s=torch.full((self.n,),duration,device=self.device))
        return result

    def close(self):self.coupler.couple=self.original
