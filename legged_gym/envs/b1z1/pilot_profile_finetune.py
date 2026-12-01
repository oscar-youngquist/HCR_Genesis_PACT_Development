"""Isolated stratified continuation sampler; production references are unchanged."""
import torch
from .directional_compliance import cartesian, spherical, rotate_yaw, heading, task_position

FAMILIES=('yielding','protected','recruitment','mixed','unloaded')


def stratified_bins(family, counters):
    """Cycle six bins independently within each family; reset RNG randomizes poses."""
    result=torch.zeros_like(family)
    for f in range(len(counters)):
        mask=family==f
        result[mask]=(counters[f]+mask.long().cumsum(0)[mask]-1)%6
        counters[f]+=mask.sum()
    return result


def sample_poses(bins, bounds):
    low=bounds[:,0];span=bounds[:,1]-low
    unit=torch.rand(len(bins),3,device=bounds.device)
    unit[:,0]=(bins%2+unit[:,0])/2
    unit[:,1]=(bins//2+unit[:,1])/3
    return low+unit*span


class TargetedInteractions:
    """Overlay a reset-time mixture; unselected rows retain the saved sampler."""
    def __init__(self, native):
        self.native=native;self.env=native.env;self.cfg=native.cfg
        e=self.env;dev=e.device;n=e.num_envs
        self.target_family=torch.full((n,),-1,device=dev,dtype=torch.long)
        self.bin=torch.full_like(self.target_family,-1)
        self.direction=torch.zeros(n,3,device=dev)
        self.force=torch.zeros(n,device=dev);self.plateau=self.force.clone()
        self.onset=torch.full_like(self.force,float('inf'))
        self.timed_out=torch.zeros(n,device=dev,dtype=torch.bool)
        self.rejected=self.timed_out.clone()
        self.counters=torch.zeros(5,device=dev,dtype=torch.long)
        self.accepted=torch.zeros(5,6,device=dev);self.attempted=self.accepted.clone()
        self.rejections=self.accepted.clone();self.loaded=self.accepted.clone()
        self.recovery=self.accepted.clone();self.timeouts=self.accepted.clone()
        self.invalid=self.accepted.clone();self.active_offset_sum=self.accepted.clone()
        self.settling_timeout=e.cfg.profile_finetune['settling_timeout_s']
        self.max_attempts=e.cfg.profile_finetune['pose_attempts']

    def __getattr__(self,name):return getattr(self.native,name)

    @property
    def targeted(self):return self.target_family>=0

    @property
    def controlled(self):return self.native.controlled|self.targeted

    def keep_commands(self,ids):
        self.native.keep_commands(ids)
        selected=ids[self.targeted[ids]]
        self.env.commands[selected,:3]=0
        if self.env.cfg.commands.heading_command:
            self.env.heading_commands[selected]=self.env.simulator.base_euler[selected,2]

    def reset(self,ids):
        self.native.reset(ids)
        self.target_family[ids]=-1;self.rejected[ids]=False;self.timed_out[ids]=False
        self.onset[ids]=float('inf')
        e=self.env
        fraction=getattr(e,'finetune_schedule',{}).get('targeted_fraction',0.)
        if fraction<=0 or len(ids)==0:return
        # Pairs share force/pose descriptors. Yield/protect and base on/off do
        # not determine force sign. Mechanics remain independently randomized.
        pairs=(len(ids)+1)//2;index=torch.arange(len(ids),device=e.device)//2
        selected=torch.rand(pairs,device=e.device)<fraction
        weights=e.cfg.profile_finetune['family_weights']
        if len(weights)!=5 or weights[0]!=weights[1] or min(weights)<0 or sum(weights)<=0:
            raise ValueError('Five nonnegative weights with matched yielding/protected proportions required')
        group=torch.multinomial(torch.tensor([weights[0]+weights[1],*weights[2:]],device=e.device),pairs,True)
        descriptor_family=torch.tensor([0,2,3,4],device=e.device)[group]
        bins=torch.zeros(pairs,device=e.device,dtype=torch.long)
        bins[selected]=stratified_bins(descriptor_family[selected],self.counters)
        # Protected counterparts inherit the yielding descriptor's stratum.
        self.counters[1]=self.counters[0]
        pose=sample_poses(bins,e.compliance.bounds)
        forces=torch.empty(pairs,device=e.device).uniform_(*self.cfg.force_range)
        plateaus=torch.empty(pairs,device=e.device).uniform_(*self.cfg.plateau_range)
        coefficient=torch.empty(pairs,device=e.device).uniform_(*self.cfg.coefficient_range)
        parity=(torch.arange(len(ids),device=e.device)%2)^torch.randint(2,(pairs,),device=e.device)[index]
        family=descriptor_family[index].clone()
        family[(group[index]==0)&parity.bool()]=1
        mask=selected[index];chosen=ids[mask];idx=index[mask];family=family[mask]
        if not len(chosen):return
        self.target_family[chosen]=family;self.bin[chosen]=bins[idx]
        self.force[chosen]=forces[idx];self.plateau[chosen]=plateaus[idx]
        self.attempted.index_put_((family,self.bin[chosen]),torch.ones(len(chosen),device=e.device),accumulate=True)
        old=e.ee_goal_sphere[chosen].clone()
        valid=torch.zeros(len(chosen),device=e.device,dtype=torch.bool)
        goals=pose[idx].clone();direction=torch.zeros(len(chosen),3,device=e.device)
        # Fixed-count, batched spherical/box path tests, not IK certification.
        axes=torch.cat((torch.eye(3,device=e.device),-torch.eye(3,device=e.device)))
        gains=torch.tensor(e.cfg.compliance.ee_gain,device=e.device)
        for attempt in range(self.max_attempts):
            if attempt:pose=sample_poses(bins,e.compliance.bounds)
            candidate=pose[idx];e.ee_goal_sphere[chosen]=candidate
            path_ok=~e.collision_check(chosen)
            start=cartesian(candidate)
            demand=forces[idx,None,None]*coefficient[idx,None,None]*gains*axes[None]
            points=start[:,None,None]+torch.linspace(0,1,5,device=e.device)[None,None,:,None]*demand[:,:,None]
            sphere=spherical(points)
            safe=((sphere>=e.compliance.bounds[:,0])&(sphere<=e.compliance.bounds[:,1])).all(-1)
            safe &= ~((points>e.collision_lower_limits)&(points<e.collision_upper_limits)).all(-1)
            safe &= points[...,2]>=e.underground_limit
            ample=safe.all(-1)
            restricted=~ample
            options=torch.where((family==2)[:,None],restricted,ample)
            # Shared random direction scores for corresponding pair members.
            scores=torch.rand(pairs,6,device=e.device)[idx].masked_fill(~options,-1)
            which=scores.argmax(-1);d=axes[which]
            mixed=family==3
            second=(which%3+1)%3
            d2=torch.nn.functional.one_hot(second,3).float()
            d=torch.where(mixed[:,None],(d+d2)/2**.5,d)
            end=start+d*forces[idx,None]*coefficient[idx,None]*gains
            end_s=spherical(end)
            mixed_ok=((end_s>=e.compliance.bounds[:,0])&(end_s<=e.compliance.bounds[:,1])).all(-1)
            ok=path_ok&options.any(-1)&(~mixed|mixed_ok)
            take=ok&~valid;goals[take]=candidate[take];direction[take]=d[take];valid|=ok
        self.rejected[chosen]=~valid
        # Rejected bins retain a safe native goal, but are explicitly setup
        # failures with no targeted force/exposure, never a zero-elevation fallback.
        e.ee_goal_sphere[chosen]=torch.where(valid[:,None],goals,old)
        self.direction[chosen]=direction
        self.accepted.index_put_((family,self.bin[chosen]),valid.float(),accumulate=True)
        self.rejections.index_put_((family,self.bin[chosen]),(~valid).float(),accumulate=True)
        p=e.compliance.profile;p[chosen]=0
        signs=(direction>0).long();active=direction.abs()>0
        value=active*coefficient[idx,None]
        value[family==1]=0
        # Diagonal forces with contrasting yielding/protected loaded axes.
        # Pair members swap which axis is protected, keeping the same force/pose.
        mixed=family==3
        first=active.long().argmax(-1)
        last=2-active.flip(-1).long().argmax(-1)
        protected_axis=torch.where(parity[mask].bool(),first,last)
        value[mixed,protected_axis[mixed]]=0
        p[chosen[:,None],2*torch.arange(3,device=e.device)[None]+signs]=value
        p[chosen,6:10]=self.cfg.base_coefficient
        p[chosen[(family==2)&parity[mask].bool()],6:]=0
        # The nominal trajectory completes before loading; no new goals during recovery.
        e.traj_total_timesteps[chosen]=e.max_episode_length+1
        if e.cfg.profile_finetune['smoke']:
            e.traj_timesteps[chosen]=1.25/e.dt  # Explicit test-only compressed approach.
        self.keep_commands(chosen)
        if e.compliance.coverage.weights is not None:e.compliance.coverage.ids[chosen]=2

    def apply(self,output,ids,ee):
        self.native.apply(output,ids,ee)
        selected=ids[self.targeted[ids]]
        if not len(selected):return
        if not ee:output[selected]=0;return
        e=self.env;age=e.episode_length_buf*e.dt
        measured=task_position(e.simulator.ee_pos,e.simulator.base_pos,heading(e.simulator.base_quat))
        nominal=e.compliance.nominal(0)[0]
        settled=((measured-nominal).norm(dim=-1)<e.cfg.profile_finetune['settle_tolerance_m'])&(e.goal_timer>=e.traj_timesteps)
        pending=self.targeted&torch.isinf(self.onset)&~self.rejected
        ready=pending&(age>=e.cfg.profile_finetune['onset_s'])&settled
        timeout=pending&(age>=self.settling_timeout)&~ready
        self.onset[ready]=age[ready]
        self.timed_out|=timeout
        timed=timeout.nonzero().flatten()
        self.timeouts.index_put_((self.target_family[timed],self.bin[timed]),
                                torch.ones(len(timed),device=e.device),accumulate=True)
        # Timeout reports lack of setup evidence; it does not force-load a bad approach.
        self.rejected|=timeout
        t=age-self.onset
        envelope=torch.minimum((t/self.cfg.ramp_s).clamp(0,1),
            ((2*self.cfg.ramp_s+self.plateau-t)/self.cfg.ramp_s).clamp(0,1))
        amplitude=self.force*envelope*e.external_force_scale
        amplitude[(self.target_family==4)|self.rejected]=0
        force=rotate_yaw(self.direction*amplitude[:,None],heading(e.simulator.base_quat))
        output[selected]=force[selected] if e.cfg.commands.apply_ee_external_forces else 0

    def record(self):
        self.native.record()
        e=self.env;ids=self.targeted.nonzero().flatten()
        if not len(ids):return
        key=(self.target_family[ids],self.bin[ids])
        active=e.ee_force_ext_world[ids].norm(dim=-1)>.5
        released=(e.episode_length_buf[ids]*e.dt>self.onset[ids]+2*self.cfg.ramp_s+self.plateau[ids])&~self.rejected[ids]
        invalid=e.compliance.reference.constraint_invalid[ids]
        for dest,value in ((self.loaded,active),(self.recovery,released),(self.invalid,invalid)):
            dest.index_put_(key,value.float(),accumulate=True)
        self.active_offset_sum.index_put_(key,active*e.compliance.reference.delta[ids].norm(dim=-1),accumulate=True)

    def summary(self):
        return dict(families=FAMILIES,bins='elevation index=floor(bin/2), radius index=bin%2',
            attempted=self.attempted.tolist(),accepted=self.accepted.tolist(),pose_rejected=self.rejections.tolist(),
            loaded_samples=self.loaded.tolist(),recovery_samples=self.recovery.tolist(),
            invalid_reference_samples=self.invalid.tolist(),active_offset_sum_m=self.active_offset_sum.tolist(),
            settling_timeouts=self.timeouts.tolist(),settling_timeout_count=int(self.timeouts.sum()),control_dt=self.env.dt,
            legacy_grouping=self.native.summary(),
            legacy_grouping_note='Legacy counters include overlaid rows; use target-family/bin tables above for the new population.')


def environment_class(parent):
    class ProfileFineTuneEnv(parent):
        def __init__(self,*args,**kwargs):
            self.finetune_schedule={}
            super().__init__(*args,**kwargs)
            self.interactions=TargetedInteractions(self.interactions)

        def set_training_iteration(self,iteration):
            super().set_training_iteration(iteration)
            callback=getattr(self,'finetune_callback',None)
            if callback is not None:callback(iteration)
    return ProfileFineTuneEnv
