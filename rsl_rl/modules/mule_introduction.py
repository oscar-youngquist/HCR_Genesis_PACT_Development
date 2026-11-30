"""Iteration-boundary adaptive introduction; independent of payload/QP state."""
from copy import deepcopy
import math


class AdaptiveIntroduction:
    version=1

    def __init__(self,config):
        self.warmup=config.nominal_warmup_iterations
        self.duration=config.adaptive_ramp_iterations
        self.start_iteration=None
        self.completion_iteration=None
        self.applied_iteration=-1
        self.alpha=0.
        self.progress=0.

    def start(self,iteration):
        if self.start_iteration is None: self.start_iteration=int(iteration)

    def prepare(self,iteration,phase,automatic=True):
        if self.start_iteration is None and (phase=='joint_adaptation' or (automatic and iteration>=self.warmup)):
            self.start(iteration)
        self.applied_iteration=int(iteration)
        self.finish(iteration)
        self.alpha=.5*(1-math.cos(math.pi*self.progress))
        return 'joint_adaptation' if self.start_iteration is not None else phase

    def finish(self,completed_iterations):
        if self.start_iteration is None: return
        elapsed=max(0,completed_iterations-self.start_iteration)
        self.progress=1. if self.duration==0 else min(1.,elapsed/self.duration)
        if self.progress==1. and self.completion_iteration is None:
            self.completion_iteration=self.start_iteration+self.duration
        # alpha deliberately remains the value used by the completed rollout.

    @property
    def complete(self): return self.completion_iteration is not None

    def state_dict(self): return dict(version=self.version,**deepcopy(vars(self)))

    def validate(self,state):
        if not isinstance(state,dict) or set(state)!=set(self.state_dict()) or state['version']!=self.version:
            raise ValueError('Missing/incompatible MULE adaptive introduction state; legacy resume requires explicit conversion')
        if state['warmup']!=self.warmup or state['duration']!=self.duration:
            raise ValueError('MULE introduction schedule differs')
        for key in ('start_iteration','completion_iteration'):
            x=state[key]
            if x is not None and (not isinstance(x,int) or x<0): raise ValueError('Invalid introduction '+key)
        if not isinstance(state['applied_iteration'],int) or state['applied_iteration']< -1: raise ValueError('Invalid applied iteration')
        for key in ('alpha','progress'):
            if not math.isfinite(state[key]) or not 0<=state[key]<=1: raise ValueError('Invalid introduction '+key)
        start=state['start_iteration'];done=state['completion_iteration']
        if done is not None and (start is None or done!=start+self.duration or state['progress']!=1.):
            raise ValueError('Inconsistent adaptive completion latch')
        elapsed=0 if start is None else max(0,state['applied_iteration']-start)
        p=0. if start is None else 1. if self.duration==0 else min(1.,elapsed/self.duration)
        if not math.isclose(state['alpha'],.5*(1-math.cos(math.pi*p)),abs_tol=1e-12):
            raise ValueError('Inconsistent applied alpha')

    def load_state_dict(self,state):
        self.validate(state)
        self.__dict__.update(deepcopy({k:v for k,v in state.items() if k!='version'}))
