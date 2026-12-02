"""Liquid adapter composing with the existing HardPACT pre-substep callback."""
from copy import deepcopy
from pathlib import Path
import torch
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.go2.go2_hard_pact.go2_hard_pact import Go2HardPACT
from legged_gym.envs.go2.go2_hard_pact import training_state
from rsl_rl.liquid_surrogate import LiquidSurrogate
from .go2_hardpact_finetune_config import LIQUID_DOMAIN_OVERRIDES


class Go2HardPACTFinetune(Go2HardPACT):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        config=deepcopy(self.cfg.liquid)
        if not Path(config.bundle_path).is_absolute():
            config.bundle_path=str(Path(LEGGED_GYM_ROOT_DIR)/config.bundle_path)
        self.liquid=LiquidSurrogate(config,self.num_envs,self.device,self.cfg.sim.dt,self.dt,self.cfg.seed)
        self._liquid_interval_active=torch.zeros_like(self._current_sustained_active_mask)
        self._reset_liquid(torch.arange(self.num_envs,device=self.device))

    def _live_liquid_state(self):
        return self.simulator.hard_pact_base_quat_xyzw(),self.simulator.hard_pact_velocity_world()[:,:6]

    def _reset_liquid(self,ids):
        q,v=self._live_liquid_state()
        self.liquid.reset(ids,q[ids],v[ids])
        self._liquid_interval_active[ids]=False

    def reset_idx(self,env_ids):
        super().reset_idx(env_ids)
        if hasattr(self,'liquid'):self._reset_liquid(env_ids)

    def _begin_disturbance_interval(self):
        super()._begin_disturbance_interval()
        if hasattr(self,'liquid'):self._liquid_interval_active.zero_()

    def _hard_pact_pre_physics_substep(self):
        if hasattr(self,'liquid'):
            q,v=self._live_liquid_state()
            wrench=self.liquid.step(q,v)
            self._current_sustained_wrench_world.copy_(wrench)
            active=wrench.abs().any(-1,keepdim=True)
            self._current_sustained_active_mask.copy_(active)
            self._liquid_interval_active.logical_or_(active)
        # Exactly one application and label path, with the QP's existing learned
        # decoder untouched. persistent_wrench_at_com=False avoids a second arm.
        super()._hard_pact_pre_physics_substep()

    def _capture_bard_post_state(self):
        super()._capture_bard_post_state()
        if hasattr(self,'liquid'):
            self.liquid.complete_control(self.simulator.hard_pact_velocity_world()[:,:6])

    def _end_disturbance_interval(self):
        result=super()._end_disturbance_interval()
        if hasattr(self,'liquid'):
            result['sustained_wrench_active_mask']=self._liquid_interval_active.clone()
        return result

    def begin_finetune_iteration(self,iteration):
        self.liquid.begin_iteration(iteration)
        return {**{f'Liquid/{k}':v for k,v in self.liquid.schedule.items() if k!='phase'},
            'Liquid/phase':('warmup','loading','settling').index(self.liquid.schedule['phase']),
            'Liquid/valid_fraction':self.liquid.valid.float().mean().item(),
            'Liquid/applied_force_rms_N':self.liquid.last_wrench[:,:3].square().sum(-1).mean().sqrt().item(),
            'Liquid/applied_moment_rms_Nm':self.liquid.last_wrench[:,3:].square().sum(-1).mean().sqrt().item(),
            'Liquid/rejected_predictions':self.liquid.rejected.sum().item()}

    def training_environment_contract(self):
        result=training_state.environment_contract(self)
        result['adapter']='go2_hardpact_finetune';result['payload_model']='frozen_liquid_tcn'
        # Portable location is a runtime option; asset identity and all schedule
        # values remain part of the resume contract.
        result['settings']['liquid'].pop('bundle_path',None)
        result['liquid']=self.liquid.contract()
        return result

    def export_training_progress(self):
        result=training_state.export_progress(self)
        result['liquid']=self.liquid.state_dict()
        return result

    def validate_training_progress(self,state):
        training_state.validate_progress(self,state)
        self.liquid.validate_state(state['liquid'])

    def import_training_progress(self,state,*,transfer=False):
        training_state.import_progress(self,state,transfer=transfer)
        if not transfer:self.liquid.load_state_dict(state['liquid'])

    def validate_stage_transfer(self,state):
        source=deepcopy(state['contract']['environment'])
        target=self.training_environment_contract()
        if source.get('adapter')!='go2_hard_pact' or source.get('payload_model')!='persistent_wrench':
            raise ValueError('Liquid stage transfer requires the existing HardPACT persistent-wrench adapter')
        if source['simulator']!=target['simulator']:raise ValueError('Simulator differs')
        settings=source['settings'];current=deepcopy(target['settings']);current.pop('liquid')
        for key,value in LIQUID_DOMAIN_OVERRIDES.items():settings['domain_rand'][key]=value
        if settings!=current:raise ValueError('Non-liquid environment settings differ during stage transfer')
        training_state.validate_progress(self,state['transferable_progress'])

    def initialize_transferred_payload(self,stage):
        if stage['name']!='liquid' or stage['local_progress']!=0:
            raise ValueError('Liquid transfer starts at stage liquid, local progress zero')
        self.liquid.start_stage(stage['origin_iteration'])

    def training_stage_state(self):
        return dict(name='liquid',origin_iteration=self.liquid.origin_iteration,
                    local_iteration=self.liquid.local_iteration)
