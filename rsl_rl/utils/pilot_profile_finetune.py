"""Opt-in PILOT profile-FiLM migration and continuation-relative schedules."""
from copy import deepcopy
from dataclasses import dataclass, asdict
import math
import torch

WEIGHT = 'film.network.0.weight'
VERSION = 1


def counter(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name+' must be a nonnegative integer')
    return value


def optimizer_entries(checkpoint, parameters=None):
    """Validate the whole ownership graph before any zip or moment migration.

    Parameter IDs are local to an optimizer; names are globally exclusive.
    An unused Adam state entry is corruption, not a state to silently discard.
    """
    owners=checkpoint['training_state']['contract']['ownership']
    keys={'actor_optimizer','auxiliary_optimizer','decoder_optimizer'}
    if not owners or set(owners) != keys.intersection(checkpoint):
        raise ValueError('Optimizer ownership keys differ')
    weights={'actor.'+k:v for k,v in checkpoint['model_state_dict'].items()}
    weights.update({'decoder.'+k:v for k,v in checkpoint.get('privileged_decoder_state_dict',{}).items()})
    known=weights if parameters is None else parameters
    entries=[];seen=set()
    for key,groups in owners.items():
        opt=checkpoint[key];indices=set()
        if len(groups)!=len(opt['param_groups']):raise ValueError('Optimizer group ownership differs: '+key)
        for names,group in zip(groups,opt['param_groups']):
            if len(names)!=len(group['params']):raise ValueError('Optimizer parameter ownership differs: '+key)
            for name,index in zip(names,group['params']):
                if name in seen or index in indices:raise ValueError('Duplicate optimizer ownership: '+str(name))
                if type(index) is not int or index<0 or name not in known:
                    raise ValueError('Unknown optimizer ownership: '+str(name))
                if name.startswith('actor.film.') and key!='actor_optimizer':
                    raise ValueError('FiLM must belong to the actor optimizer')
                seen.add(name);indices.add(index)
                moments=opt['state'].get(index,{})
                for moment,value in moments.items():
                    if torch.is_tensor(value) and moment!='step' and value.shape!=known[name].shape:
                        raise ValueError('Optimizer moment shape differs: '+name)
                entries.append((key,name,index,moments))
        if set(opt['state'])-indices:raise ValueError('Unowned optimizer state entries: '+key)
    if 'actor.'+WEIGHT not in seen:raise ValueError('Unowned FiLM weight')
    if parameters is not None and seen!=set(parameters):
        raise ValueError('Unowned model parameters: '+', '.join(sorted(set(parameters)-seen)))
    return entries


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
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in
               (self.target_fraction,self.sigma_start,self.sigma_final)):
            raise ValueError('Schedule settings must be finite numbers')
        if not 0 <= self.target_fraction <= 1 or not 0 < self.sigma_final <= self.sigma_start:
            raise ValueError('Invalid mixture or reward-sigma schedule')

    @property
    def boundaries(self):
        return (self.freeze_updates, self.freeze_updates+self.mixture_updates,
                self.freeze_updates+self.mixture_updates+self.sigma_updates)

    def at(self, completed):
        counter(completed,'Continuation counter')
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
    entries=optimizer_entries(result)
    result['model_state_dict'][WEIGHT]=torch.nn.functional.pad(old,(0,12))
    for key,name,index,moments in entries:
        if name!='actor.'+WEIGHT:continue
        for k,value in moments.items():
            if torch.is_tensor(value) and k!='step':
                result[key]['state'][index][k]=torch.nn.functional.pad(value,(0,12))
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


def validate_execution(*, smoke, environments, saved_environments, updates, schedule, previous=None):
    """Production preserves saved batch size and one fixed source-relative budget."""
    for name,value in (('Environment count',environments),('Saved environment count',saved_environments),('Budget',updates)):
        counter(value,name)
        if value==0:raise ValueError(name+' must be positive')
    if smoke:
        if updates>20 or not 64<=environments<=128 or environments>saved_environments:
            raise ValueError('Smoke requires <=20 updates and 64--128 robots, at most the saved count')
    else:
        if environments!=saved_environments:
            raise ValueError(f'Production environment count {environments} differs from saved {saved_environments}; reductions require smoke mode')
        if updates!=10000 or asdict(schedule)!=asdict(Schedule()):
            raise ValueError('Production requires 10000 source-relative updates and the 1000/1000/1500 schedule')
        if previous and previous.get('total_updates',10000)!=10000:
            raise ValueError('Resume budget differs from the saved production budget')


def state_metadata(origin, completed, schedule, method=None, total_updates=None):
    counter(origin,'Origin iteration');counter(completed,'Completed updates')
    result = dict(version=VERSION,origin_iteration=origin,completed_updates=completed,
                schedule=asdict(schedule),film_input='40 preprocessed tracking + 12 current profile',
                profile_order='EE[-x,+x,-y,+y,-z,+z], base[-x,+x,-y,+y,-yaw,+yaw]',
                observation_dim=93,history_frames=32,tracking_history_frames=5)
    if method is not None:
        result.update(method=deepcopy(method), observation_dim=method['observation_dim'],
                      history_frames=method['history_frames'], action_dim=method['action_dim'])
    if total_updates is not None:
        counter(total_updates,'Continuation budget')
        if total_updates<completed:raise ValueError('Completed updates exceed budget')
        result['total_updates']=total_updates
    return result


def validate_resume(checkpoint):
    state=checkpoint.get('pilot_profile_finetune')
    if not state or state.get('version')!=VERSION:raise ValueError('Missing/unsupported fine-tuning contract')
    for name,value in (('Origin iteration',state['origin_iteration']),('Completed updates',state['completed_updates']),
                       ('Checkpoint iteration',checkpoint['iteration'])):counter(value,name)
    if checkpoint['iteration']!=state['origin_iteration']+state['completed_updates']:
        raise ValueError('Continuation counters disagree')
    schedule=Schedule(**state['schedule'])
    if 'total_updates' in state:
        counter(state['total_updates'],'Continuation budget')
        if state['total_updates']<state['completed_updates']:raise ValueError('Completed updates exceed budget')
    training=checkpoint['training_state'];policy=training['contract']['training']['policy']
    counter(training['next_iteration'],'Next iteration')
    if training['next_iteration']!=checkpoint['iteration']:raise ValueError('Continuation counters disagree')
    weight=checkpoint['model_state_dict'][WEIGHT]
    if (policy.get('conditioning_mode','film')!='film'
            or not policy.get('film_profile_conditioning') or not policy.get('film_v02_enabled')
            or policy.get('film_history_steps')!=5 or weight.shape!=(policy['film_hidden_dim'],52)
            or not torch.isfinite(weight).all()):
        raise ValueError('FiLM input contract differs')
    entries=optimizer_entries(checkpoint)
    # Reject corrupted frozen checkpoints instead of silently clearing learned state.
    if state['completed_updates']<=schedule.freeze_updates:
        if weight[:,40:].count_nonzero():raise ValueError('Frozen FiLM columns are nonzero')
        for key,name,index,moments in entries:
            if name!='actor.'+WEIGHT:continue
            if any(torch.is_tensor(v) and k!='step' and v[:,40:].count_nonzero() for k,v in moments.items()):
                raise ValueError('Frozen FiLM optimizer moments are nonzero')
    return state,schedule
