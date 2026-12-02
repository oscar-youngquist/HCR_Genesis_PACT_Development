"""Opt-in PILOT profile-FiLM migration and continuation-relative schedules."""
from copy import deepcopy
from dataclasses import dataclass, asdict
import torch

WEIGHT = 'film.network.0.weight'
VERSION = 1


@dataclass
class Schedule:
    freeze_updates: int = 1000
    mixture_updates: int = 1000
    sigma_updates: int = 1500
    target_fraction: float = .60
    sigma_start: float = 1.
    sigma_final: float = .5

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in
               (self.freeze_updates, self.mixture_updates, self.sigma_updates)):
            raise ValueError('Schedule durations must be positive integer update counts')
        if not 0 <= self.target_fraction <= 1 or not 0 < self.sigma_final <= self.sigma_start:
            raise ValueError('Invalid mixture or reward-sigma schedule')

    @property
    def boundaries(self):
        return (self.freeze_updates, self.freeze_updates+self.mixture_updates,
                self.freeze_updates+self.mixture_updates+self.sigma_updates)

    def at(self, completed):
        if completed < 0:raise ValueError('Continuation counter cannot be negative')
        a,b,c = self.boundaries
        ramp = min(1., max(0., (completed-a)/self.mixture_updates))
        sigma = min(1., max(0., (completed-b)/self.sigma_updates))
        return dict(frozen=completed<a, targeted_fraction=self.target_fraction*ramp,
                    tracking_ee_sigma=self.sigma_start+(self.sigma_final-self.sigma_start)*sigma,
                    phase=0 if completed<a else 1 if completed<b else 2 if completed<c else 3)


def migrate(checkpoint):
    """Copy one weight/moment matrix only; preserve Adam step and all other state."""
    result=deepcopy(checkpoint)
    contract=result['training_state']['contract']
    policy=contract['training']['policy']
    if policy.get('film_profile_conditioning',False):
        raise ValueError('Already migrated; use continuation resume, not migration')
    if not policy.get('film_v02_enabled') or policy.get('film_history_steps') != 5:
        raise ValueError('Migration requires five-frame V02 FiLM')
    old=result['model_state_dict'][WEIGHT]
    if old.shape != (policy['film_hidden_dim'],40):
        raise ValueError('Expected verified 40-feature first FiLM linear')
    result['model_state_dict'][WEIGHT]=torch.nn.functional.pad(old,(0,12))
    found=0
    for key,groups in contract['ownership'].items():
        optimizer=result[key]
        for names,group in zip(groups,optimizer['param_groups']):
            for name,index in zip(names,group['params']):
                if name != 'actor.'+WEIGHT:continue
                found+=1
                for k,value in optimizer['state'].get(index,{}).items():
                    if torch.is_tensor(value) and k!='step':
                        if value.shape != old.shape:raise ValueError('Incompatible FiLM optimizer moment')
                        optimizer['state'][index][k]=torch.nn.functional.pad(value,(0,12))
    if found!=1:raise ValueError('Expected exclusive actor-optimizer ownership of FiLM')
    policy['film_profile_conditioning']=True
    return result


class FrozenColumns:
    """Mask after PCGrad too; zero moments/columns before and after every Adam step."""
    def __init__(self, parameter, optimizer):
        if parameter.shape[1]!=52:raise ValueError('Expected migrated FiLM')
        self.parameter=parameter;self.optimizer=optimizer;self.frozen=True
        self.gradient_norm=torch.zeros((),device=parameter.device)
        self.handles=[parameter.register_hook(self.gradient),
                      optimizer.register_step_pre_hook(self.before),
                      optimizer.register_step_post_hook(self.after)]

    def gradient(self, grad):
        self.gradient_norm.copy_(torch.maximum(self.gradient_norm,grad[:,40:].detach().norm()))
        if not self.frozen:return grad
        grad=grad.clone();grad[:,40:]=0
        return grad

    @torch.no_grad()
    def clear(self):
        self.parameter[:,40:]=0
        if self.parameter.grad is not None:self.parameter.grad[:,40:]=0
        for key,value in self.optimizer.state.get(self.parameter,{}).items():
            if torch.is_tensor(value) and key!='step' and value.shape==self.parameter.shape:value[:,40:]=0

    def before(self, optimizer, args, kwargs):
        if self.frozen:self.clear()

    def after(self, optimizer, args, kwargs):
        if self.frozen:self.clear()

    def set_update(self, schedule, completed):
        self.frozen=schedule.at(completed)['frozen']
        self.gradient_norm.zero_()
        if self.frozen:self.clear()


def state_metadata(origin, completed, schedule, method=None):
    result = dict(version=VERSION,origin_iteration=origin,completed_updates=completed,
                schedule=asdict(schedule),film_input='40 preprocessed tracking + 12 current profile',
                profile_order='EE[-x,+x,-y,+y,-z,+z], base[-x,+x,-y,+y,-yaw,+yaw]',
                observation_dim=93,history_frames=32,tracking_history_frames=5)
    if method is not None:
        result.update(method=deepcopy(method), observation_dim=method['observation_dim'],
                      history_frames=method['history_frames'], action_dim=method['action_dim'])
    return result


def validate_resume(checkpoint):
    state=checkpoint.get('pilot_profile_finetune')
    if not state or state.get('version')!=VERSION:raise ValueError('Missing/unsupported fine-tuning contract')
    if checkpoint['iteration']!=state['origin_iteration']+state['completed_updates']:
        raise ValueError('Continuation counters disagree')
    if checkpoint['model_state_dict'][WEIGHT].shape[1]!=52:raise ValueError('FiLM input contract differs')
    return state,Schedule(**state['schedule'])
