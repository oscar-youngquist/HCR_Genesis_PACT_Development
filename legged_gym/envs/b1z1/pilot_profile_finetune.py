"""Isolated stratified continuation sampler; production references are unchanged."""
import torch
from .directional_compliance import cartesian, spherical, rotate_yaw, heading, task_position

FAMILIES=('yielding','protected','recruitment','mixed','unloaded')


def force_directions(device='cpu'):
    """Six axes, then all four sign combinations in XY/XZ/YZ, unit resultant."""
    eye=torch.eye(3,device=device)
    diagonal=torch.stack([sx*eye[a]+sy*eye[b] for a,b in ((0,1),(0,2),(1,2))
                          for sx in (-1,1) for sy in (-1,1)])/2**.5
    return torch.cat((eye,-eye,diagonal))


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


def pair_all(values, pair_index, pair_count):
    """Every present counterpart must pass; odd-sized resets have one singleton."""
    failures=torch.zeros((pair_count,*values.shape[1:]),device=values.device,dtype=torch.long)
    index=pair_index.reshape(-1,*([1]*(values.ndim-1))).expand_as(values)
    failures.scatter_add_(0,index,(~values).long())
    return failures[pair_index]==0


def permitted_coefficients(direction, family, parity, coefficient):
    """The exact signed coefficients assigned below, also used for pose checks."""
    active=direction.abs()>0
    value=active*coefficient[...,None]*(family!=1)[...,None]
    first=active.long().argmax(-1);last=2-active.flip(-1).long().argmax(-1)
    protected=torch.where(parity.bool(),first,last)
    mask=(family==3)[...,None]&(torch.arange(3,device=direction.device)==protected[...,None])
    return value.masked_fill(mask,0)


def displacement_feasible(start, displacement, env):
    """Reuse bounded spherical path probes and exact segment/box intersection.

    Geometry/headroom only, not articulated IK certification. Ground is a half
    space; checking endpoints is sufficient and included in the probes.
    """
    points=start[:,None,None]+torch.linspace(0,1,5,device=start.device)[None,None,:,None]*displacement[:,:,None]
    sphere=spherical(points)
    safe=((sphere>=env.compliance.bounds[:,0])&(sphere<=env.compliance.bounds[:,1])).all(-1).all(-1)
    safe &= (points[...,2]>=env.underground_limit).all(-1)
    # A thin forbidden box must not fall between the fixed spherical probes.
    lo=env.collision_lower_limits-start[:,None];hi=env.collision_upper_limits-start[:,None]
    moving=displacement.abs()>1e-12
    denom=torch.where(moving,displacement,torch.ones_like(displacement))
    a=lo/denom;b=hi/denom
    inside=(lo<0)&(hi>0)
    enter=torch.where(moving,torch.minimum(a,b),torch.where(inside,-torch.inf,torch.inf))
    leave=torch.where(moving,torch.maximum(a,b),torch.where(inside,torch.inf,-torch.inf))
    hit=enter.amax(-1).clamp_min(0)<leave.amin(-1).clamp_max(1)
    # Include a stationary point inside the forbidden volume.
    hit |= inside.all(-1)
    return safe&~hit


class TargetedInteractions:
    """Overlay a reset-time mixture; unselected rows retain the saved sampler."""
    def __init__(self, native):
        self.native=native;self.env=native.env;self.cfg=native.cfg
        e=self.env;dev=e.device;n=e.num_envs
        self.target_family=torch.full((n,),-1,device=dev,dtype=torch.long)
        self._targeted_rows=None
        self.bin=torch.full_like(self.target_family,-1)
        self.direction=torch.zeros(n,3,device=dev)
        self.force=torch.zeros(n,device=dev);self.plateau=self.force.clone()
        self.ramp=torch.full_like(self.force,self.cfg.ramp_s)
        self.partner=torch.arange(n,device=dev)
        self.retry_count=torch.zeros(n,device=dev,dtype=torch.long)
        self.load_age=torch.zeros(n,3,device=dev)
        self.load_sign=torch.zeros_like(self.load_age)
        self.transient=torch.zeros(n,3,device=dev,dtype=torch.bool)
        self.base_load_age=torch.zeros(n,6,device=dev)
        self.base_load_sign=torch.zeros_like(self.base_load_age)
        self.base_transient=torch.zeros(n,device=dev,dtype=torch.bool)
        self.transient_errors=torch.zeros(2,6,3,device=dev)  # count, position^2, velocity^2
        self.retry_statistics=torch.zeros(6,device=dev)
        self.onset=torch.full_like(self.force,float('inf'))
        self.timed_out=torch.zeros(n,device=dev,dtype=torch.bool)
        self.rejected=self.timed_out.clone()
        self.counters=torch.zeros(5,device=dev,dtype=torch.long)
        self.accepted=torch.zeros(5,6,device=dev);self.attempted=self.accepted.clone()
        self.rejections=self.accepted.clone();self.loaded=self.accepted.clone()
        self.recovery=self.accepted.clone();self.timeouts=self.accepted.clone()
        self.invalid=self.accepted.clone();self.active_offset_sum=self.accepted.clone()
        self.loaded_episodes=self.accepted.clone()
        self.ever_loaded=self.timed_out.clone()
        self.settling_timeout=e.cfg.profile_finetune['settling_timeout_s']
        self.max_attempts=e.cfg.profile_finetune['pose_attempts']
        self.fresh=e.cfg.profile_finetune.get('version',1)>=2
        if self.fresh:
            self.direction_id=torch.zeros(n,device=dev,dtype=torch.long)
            self.coefficient=torch.zeros(n,device=dev)
            self.base_enabled=torch.zeros(n,device=dev,dtype=torch.bool)
            self.exposure=torch.zeros(5,6,18,2,device=dev)
            self.pose_acceptance=torch.zeros_like(self.exposure)
            self.qualification=torch.zeros(n,4,device=dev)
            self.qualification_failed=torch.zeros_like(self.accepted)
            self.qualification_causes=torch.zeros(5,6,4,device=dev)
            self.proposal_counts=torch.zeros(5,6,3,device=dev)
            self.nominal_quality=torch.zeros(2,device=dev)
            self.conditional=torch.zeros(5,3,10,device=dev)
            self.estimator_sums=torch.zeros(5,3,19,device=dev)
            self.reference_health=torch.zeros(8,device=dev)

    def __getattr__(self,name):return getattr(self.native,name)

    @property
    def targeted(self):return self.target_family>=0

    @property
    def targeted_indices(self):
        # Family membership changes only on reset, unlike load/validity masks.
        if self._targeted_rows is None:self._targeted_rows=self.targeted.nonzero().flatten()
        return self._targeted_rows

    @property
    def controlled(self):return self.native.controlled|self.targeted

    def keep_commands(self,ids):
        self.native.keep_commands(ids)
        selected=ids[self.targeted[ids]]
        self.env.commands[selected,:3]=0
        if self.env.cfg.commands.heading_command:
            self.env.heading_commands[selected]=self.env.simulator.base_euler[selected,2]

    def reset(self,ids):
        self._targeted_rows=None
        self.native.reset(ids)
        self.target_family[ids]=-1;self.rejected[ids]=False;self.timed_out[ids]=False
        self.ever_loaded[ids]=False
        self.onset[ids]=float('inf')
        self.load_age[ids]=0;self.load_sign[ids]=0;self.transient[ids]=False
        self.base_load_age[ids]=0;self.base_load_sign[ids]=0;self.base_transient[ids]=False
        self.retry_count[ids]=0;self.partner[ids]=ids
        e=self.env
        fraction=getattr(e,'finetune_schedule',{}).get('targeted_fraction',0.)
        if fraction<=0 or len(ids)==0:return
        # Pairs share force/pose descriptors. Yield/protect and base on/off do
        # not determine force sign. Mechanics remain independently randomized.
        pairs=(len(ids)+1)//2;index=torch.arange(len(ids),device=e.device)//2
        self.partner[ids]=ids[(torch.arange(len(ids),device=e.device)^1).clamp_max(len(ids)-1)]
        selected=torch.rand(pairs,device=e.device)<fraction
        weights=e.cfg.profile_finetune['family_weights']
        if len(weights)!=5 or weights[0]!=weights[1] or min(weights)<0 or sum(weights)<=0:
            raise ValueError('Five nonnegative weights with matched yielding/protected proportions required')
        group=torch.multinomial(torch.tensor([weights[0]+weights[1],*weights[2:]],device=e.device),pairs,True)
        descriptor_family=torch.tensor([0,2,3,4],device=e.device)[group]
        bins=torch.zeros(pairs,device=e.device,dtype=torch.long)
        bins[selected]=stratified_bins(descriptor_family[selected],self.counters)
        if self.fresh:
            # Exposure-conditioned proposals with bounded weights. Impossible
            # strata remain reported, not silently replaced by easy poses.
            seconds=self.exposure.sum((-1,-2))*e.dt
            weights_bin=(1+seconds[descriptor_family]).rsqrt()
            bins=torch.multinomial(weights_bin,1).squeeze(-1)
        # Protected counterparts inherit the yielding descriptor's stratum.
        self.counters[1]=self.counters[0]
        pose=sample_poses(bins,e.compliance.bounds)
        forces=torch.empty(pairs,device=e.device).uniform_(*self.cfg.force_range)
        plateaus=torch.empty(pairs,device=e.device).uniform_(*self.cfg.plateau_range)
        ramps=(torch.empty(pairs,device=e.device).uniform_(*e.cfg.profile_finetune['ramp_range_s'])
               if e.cfg.profile_finetune.get('random_ramps_enabled',False)
               else torch.full((pairs,),self.cfg.ramp_s,device=e.device))
        coefficient=torch.empty(pairs,device=e.device).uniform_(*e.cfg.profile_finetune.get('coefficient_range',self.cfg.coefficient_range))
        parity=(torch.arange(len(ids),device=e.device)%2)^torch.randint(2,(pairs,),device=e.device)[index]
        family=descriptor_family[index].clone()
        family[(group[index]==0)&parity.bool()]=1
        mask=selected[index];chosen=ids[mask];idx=index[mask];family=family[mask]
        if not len(chosen):return
        self.target_family[chosen]=family;self.bin[chosen]=bins[idx]
        self.force[chosen]=forces[idx];self.plateau[chosen]=plateaus[idx]
        self.ramp[chosen]=ramps[idx]
        if self.fresh:self.coefficient[chosen]=coefficient[idx]
        self.attempted.index_put_((family,self.bin[chosen]),torch.ones(len(chosen),device=e.device),accumulate=True)
        old=e.ee_goal_sphere[chosen].clone()
        valid=torch.zeros(len(chosen),device=e.device,dtype=torch.bool)
        goals=pose[idx].clone();direction=torch.zeros(len(chosen),3,device=e.device)
        # Fixed-count, batched spherical/box path tests, not IK certification.
        axes=torch.cat((torch.eye(3,device=e.device),-torch.eye(3,device=e.device)))
        second=(torch.arange(6,device=e.device)%3+1)%3
        diagonals=(axes+torch.nn.functional.one_hot(second,3))/2**.5
        if self.fresh:
            axes=force_directions(e.device)
            diagonals=axes
        base_enabled=None
        if self.fresh:
            base_exposure=self.exposure.sum(2)[descriptor_family,bins]*e.dt
            base_enabled=torch.multinomial((1+base_exposure).rsqrt(),1).squeeze(-1).bool()
        gains=torch.tensor(e.cfg.compliance.ee_gain,device=e.device)
        demand=forces[idx,None,None]*coefficient[idx,None,None]*gains*axes[None]
        mixed_coeff=permitted_coefficients(diagonals[None],family[:,None],parity[mask,None],coefficient[idx,None])
        mixed_demand=diagonals[None]*mixed_coeff*forces[idx,None,None]*gains
        direction_ids=torch.arange(len(axes),device=e.device)
        if self.fresh:
            direction_weight=self.direction_weights()[family,self.bin[chosen]]
        for attempt in range(self.max_attempts):
            if attempt:pose=sample_poses(bins,e.compliance.bounds)
            # Consume every proposal/score draw as before, including resolved
            # pairs. Only the deterministic geometry work uses unresolved rows.
            pending=(~valid).nonzero().flatten()
            candidate=pose[idx[pending]];e.ee_goal_sphere[chosen[pending]]=candidate
            scores=torch.rand(pairs,len(axes),device=e.device)[idx]
            if not len(pending):continue
            path_ok=~e.collision_check(chosen[pending])
            start=cartesian(candidate)
            ample=displacement_feasible(start,demand[pending],e)
            restricted=~ample
            options=torch.where((family[pending]==2)[:,None],restricted,ample)
            # Each mixed member yields along a different axis. Test its actual
            # permitted displacement, not the full diagonal applied-force vector.
            mixed_ok=displacement_feasible(start,mixed_demand[pending],e)
            options=torch.where((family[pending]==3)[:,None],mixed_ok,options)
            if self.fresh:
                options &= (family[pending]!=3)[:,None] | (direction_ids[None]>=6)
            options=pair_all(options,idx[pending],pairs)
            # Shared random direction scores for corresponding pair members.
            if self.fresh:
                scores=scores.pow(1/direction_weight)
                # Pair members use one score vector, even when their previous
                # exposure differs, so accepted descriptors remain matched.
                shared=torch.zeros(pairs,len(axes),device=e.device)
                shared.index_add_(0,idx,scores)
                scores=shared[idx]
            scores=scores[pending].masked_fill(~options,-1)
            if self.fresh and e.cfg.profile_finetune.get('recruitment_proposals_enabled',False):
                from .directional_compliance import workspace_gate
                # Prefer a local outward restriction, not merely an infeasible
                # distant endpoint. Realized joint/collision checks still decide.
                near=workspace_gate(start[:,None],axes[None]*e.cfg.compliance.probe_distance,
                    torch.zeros_like(start[:,None]),e.compliance.bounds,e.cfg.compliance.workspace_margin)>.5
                preferred=pair_all(near,idx[pending],pairs)&options
                prefer=(family[pending]==2)&preferred.any(-1)
                scores=scores.masked_fill(prefer[:,None]&~preferred,-1)
            which=scores.argmax(-1);d=axes[which]
            mixed=family[pending]==3
            d=torch.where(mixed[:,None],diagonals[which],d)
            ok=pair_all(path_ok&options.any(-1),idx[pending],pairs)
            if self.fresh and e.cfg.profile_finetune.get('diagnostics_enabled',False):
                values=torch.stack((torch.ones_like(path_ok,dtype=torch.float32),path_ok.float(),ok.float()),-1)
                self.proposal_counts.index_put_((family[pending],self.bin[chosen[pending]]),values,accumulate=True)
            take=pending[ok];goals[take]=candidate[ok];direction[take]=d[ok];valid[take]=True
        self.rejected[chosen]=~valid
        # Rejected bins retain a safe native goal, but are explicitly setup
        # failures with no targeted force/exposure, never a zero-elevation fallback.
        e.ee_goal_sphere[chosen]=torch.where(valid[:,None],goals,old)
        self.direction[chosen]=direction
        if self.fresh:
            self.direction_id[chosen]=(direction[:,None]-axes[None]).square().sum(-1).argmin(-1)
        self.accepted.index_put_((family,self.bin[chosen]),valid.float(),accumulate=True)
        self.rejections.index_put_((family,self.bin[chosen]),(~valid).float(),accumulate=True)
        p=e.compliance.profile;p[chosen]=0
        signs=(direction>0).long()
        # Diagonal forces with contrasting yielding/protected loaded axes.
        # Pair members swap which axis is protected, keeping the same force/pose.
        value=permitted_coefficients(direction,family,parity[mask],coefficient[idx])
        p[chosen[:,None],2*torch.arange(3,device=e.device)[None]+signs]=value
        p[chosen,6:10]=self.cfg.base_coefficient
        p[chosen[(family==2)&parity[mask].bool()],6:]=0
        if self.fresh:
            enabled=torch.where(family==2,~parity[mask].bool(),base_enabled[idx])
            p[chosen[~enabled],6:]=0
            self.base_enabled[chosen]=enabled
            self.pose_acceptance.index_put_((family,self.bin[chosen],self.direction_id[chosen],enabled.long()),valid.float(),accumulate=True)
        # The nominal trajectory completes before loading; no new goals during recovery.
        e.traj_total_timesteps[chosen]=e.max_episode_length+1
        if e.cfg.profile_finetune['smoke']:
            e.traj_timesteps[chosen]=1.25/e.dt  # Explicit test-only compressed approach.
        self.keep_commands(chosen)
        if e.compliance.coverage.weights is not None:e.compliance.coverage.ids[chosen]=2

    def direction_weights(self):
        seconds=self.exposure.sum(-1)*self.env.dt
        options=self.env.cfg.profile_finetune
        if options.get('relative_exposure_enabled',False):
            from rsl_rl.b1z1_training_supervision import relative_exposure_weights
            return relative_exposure_weights(seconds,options['exposure_smoothing_s'],options['exposure_weight_bounds'])
        return (1+seconds).rsqrt().clamp_min(.05)

    @torch.no_grad()
    def capture_load_phase(self):
        e=self.env
        options=e.cfg.profile_finetune
        if not any(options.get(key,False) for key in ('protected_transient_enabled',
            'reconstruction_balance_enabled','reconstruction_cartesian_enabled','diagnostics_enabled')):return
        force=rotate_yaw(e.ee_force_ext_world,heading(e.simulator.base_quat),True)
        active=force.abs()>.5
        same=force.sign()==self.load_sign
        self.load_age.copy_(torch.where(active,torch.where(same,self.load_age,0.)+e.dt,0.))
        self.load_sign.copy_(force.sign())
        self.transient.copy_(active&(self.load_age<=self.ramp[:,None]+e.cfg.profile_finetune.get('transient_tail_s',.25)))
        wrench=torch.cat((e.base_force_ext_world,e.base_torque_ext_world),-1)
        active=wrench.abs()>wrench.new_tensor([.5]*3+[.05]*3)
        self.base_load_age.copy_(torch.where(active,torch.where(wrench.sign()==self.base_load_sign,self.base_load_age,0.)+e.dt,0.))
        self.base_load_sign.copy_(wrench.sign())
        self.base_transient.copy_((active&(self.base_load_age<=self.cfg.ramp_s+options.get('transient_tail_s',.25))).any(-1))

    def retry_recruitment(self,failed,ready):
        """Bounded paired direction search at realized states, no IK or new poses.

        Never change a descriptor after either counterpart has started loading.
        Use one batched geometry evaluation for all direction candidates.
        """
        e=self.env;budget=e.cfg.profile_finetune.get('recruitment_retry_rounds',0)
        if not budget or not len(failed):return failed
        eligible=(self.target_family[failed]==2)&(self.retry_count[failed]<budget)
        peers=self.partner[failed]
        eligible &= torch.isinf(self.onset[peers])&~self.rejected[peers]&ready[peers]
        eligible &= self.partner[peers]==failed
        roots=torch.minimum(failed[eligible],peers[eligible]).unique()
        if not len(roots):return failed
        maximum=e.cfg.profile_finetune.get('recruitment_retry_max_pairs',64)
        if len(roots)>maximum:
            self.retry_statistics[4]+=2*(len(roots)-maximum)
            roots=roots[torch.randperm(len(roots),device=e.device)[:maximum]]
        members=torch.stack((roots,self.partner[roots]),-1).flatten()
        from .b1z1_pact.capability import qualify
        directions=force_directions(e.device)
        n=len(directions)
        ids=members.repeat_interleave(n)
        d=directions.repeat(len(members),1)
        adequate,components=qualify(e,ids,d,self.force[ids],self.target_family[ids],self.coefficient[ids])
        adequate=adequate.reshape(len(roots),2,n).all(1)
        # Require both native nominal paths valid; never replace a rejected pose.
        scores=self.direction_weights()[2,self.bin[roots]].masked_fill(~adequate,-1)
        choice=scores.argmax(-1);success=adequate.any(-1)
        selected=members.reshape(-1,2)[success].flatten()
        picked=choice[success].repeat_interleave(2)
        self.retry_count[members]+=1
        self.retry_statistics[0]+=len(members)
        self.retry_statistics[1]+=len(selected)
        self.direction[selected]=directions[picked]
        self.direction_id[selected]=picked
        selected_components=components.reshape(len(roots),2,n,4)[success]
        self.qualification[selected]=selected_components.gather(2,
            choice[success,None,None,None].expand(-1,2,1,4)).reshape(-1,4)
        profile=e.compliance.profile
        profile[selected,:6]=0
        signs=2*torch.arange(3,device=e.device)[None]+(self.direction[selected]>0).long()
        profile[selected[:,None],signs]=(self.direction[selected].abs()>0)*self.coefficient[selected,None]
        recovered=torch.zeros(e.num_envs,dtype=torch.bool,device=e.device);recovered[selected]=True
        return failed[~recovered[failed]]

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
        if self.fresh:
            candidates=ready.nonzero().flatten()
            if len(candidates):
                from .b1z1_pact.capability import qualify
                adequate,components=qualify(e,candidates,self.direction[candidates],self.force[candidates],self.target_family[candidates],self.coefficient[candidates])
                self.qualification[candidates]=components
                failed=candidates[~adequate]
                if e.cfg.profile_finetune.get('diagnostics_enabled',False):
                    restricted=self.target_family[candidates]==2
                    causes=torch.cat((components[:,:3]>=.1,
                        (components[:,3:]>e.cfg.compliance.full_travel_tolerance)),1)
                    # For recruitment failure, no required gate crossed .5;
                    # other families fail any ample criterion. Multiple causes count.
                    causes=torch.where(restricted[:,None],components.new_tensor([0,0,0,1]).bool()[None],causes)
                    causes &= (~adequate)[:,None]
                    self.qualification_causes.index_put_((self.target_family[candidates],self.bin[candidates]),causes.float(),accumulate=True)
                if e.cfg.profile_finetune.get('recruitment_proposals_enabled',False):
                    self.retry_statistics[2]+=len(candidates)
                    self.retry_statistics[3]+=(~adequate).sum()
                    failed=self.retry_recruitment(failed,ready)
                self.qualification_failed.index_put_((self.target_family[failed],self.bin[failed]),torch.ones(len(failed),device=e.device),accumulate=True)
                self.rejected[failed]=True
                ready[failed]=False
        timeout=pending&(age>=self.settling_timeout)&~ready
        self.onset[ready]=age[ready]
        self.timed_out|=timeout
        timed=timeout.nonzero().flatten()
        self.timeouts.index_put_((self.target_family[timed],self.bin[timed]),
                                torch.ones(len(timed),device=e.device),accumulate=True)
        # Timeout reports lack of setup evidence; it does not force-load a bad approach.
        self.rejected|=timeout
        t=age-self.onset
        # Guarantee requested recovery duration even after delayed settling.
        if e.cfg.profile_finetune.get('random_ramps_enabled',False):
            room=age+2*self.ramp+self.plateau+e.cfg.profile_finetune.get('recovery_s',3.)<=e.max_episode_length*e.dt
            late=ready&~room
            self.rejected|=late;self.onset[late]=float('inf')
            self.retry_statistics[5]+=late.sum()
        envelope=torch.minimum((t/self.ramp).clamp(0,1),
            ((2*self.ramp+self.plateau-t)/self.ramp).clamp(0,1))
        amplitude=self.force*envelope*e.external_force_scale
        amplitude[(self.target_family==4)|self.rejected]=0
        force=rotate_yaw(self.direction*amplitude[:,None],heading(e.simulator.base_quat))
        output[selected]=force[selected] if e.cfg.commands.apply_ee_external_forces else 0

    def record(self):
        self.native.record()
        e=self.env
        if self.fresh:
            measured=task_position(e.simulator.ee_pos,e.simulator.base_pos,heading(e.simulator.base_quat))
            unloaded=(e.ee_force_ext_world.norm(dim=-1)<.5)&(e.base_force_ext_world.norm(dim=-1)<.5)
            quality=torch.exp(-2*(measured-e.compliance.nominal(0)[0]).abs().sum(-1))
            self.nominal_quality+=torch.stack(((quality*unloaded).sum(),unloaded.sum()))
            reference=e.compliance.reference
            offset=reference.delta.norm(dim=-1)
            self.reference_health[:4]+=torch.stack((offset.new_tensor(len(offset)),
                reference.constraint_invalid.sum(),(offset>.30001).sum(),(~torch.isfinite(offset)).sum()))
            self.reference_health[4]=torch.maximum(self.reference_health[4],offset.max())
            valid=~reference.constraint_invalid&~e.compliance.recovery_failed
            self.reference_health[5]+=(valid&(offset>.30001)).sum()
            self.reference_health[6]=torch.maximum(self.reference_health[6],torch.where(valid,offset,0.).max())
            self.reference_health[7]+=e.compliance.recovery_failed.sum()
        ids=self.targeted_indices
        if not len(ids):return
        key=(self.target_family[ids],self.bin[ids])
        active=e.ee_force_ext_world[ids].norm(dim=-1)>.5
        first_load=active&~self.ever_loaded[ids]
        self.loaded_episodes.index_put_(key,first_load.float(),accumulate=True)
        self.ever_loaded[ids]|=active
        released=(e.episode_length_buf[ids]*e.dt>self.onset[ids]+2*self.ramp[ids]+self.plateau[ids])&~self.rejected[ids]
        invalid=e.compliance.reference.constraint_invalid[ids]
        for dest,value in ((self.loaded,active),(self.recovery,released),(self.invalid,invalid)):
            dest.index_put_(key,value.float(),accumulate=True)
        self.active_offset_sum.index_put_(key,active*e.compliance.reference.delta[ids].norm(dim=-1),accumulate=True)
        if self.fresh:
            self.exposure.index_put_((self.target_family[ids],self.bin[ids],self.direction_id[ids],self.base_enabled[ids].long()),active.float(),accumulate=True)
            phase=torch.where(released,2,active.long())
            target=e.compliance.target
            error=(measured[ids]-target.position[ids]).norm(dim=-1)
            base=e.simulator.base_lin_vel[ids,:2].norm(dim=-1)
            values=torch.stack((torch.ones_like(error),error,error.square(),
                e.compliance.reference.delta[ids].norm(dim=-1),target.gates[ids].amax(-1),
                target.base[ids,:2].norm(dim=-1),base,target.joint[ids].amax(-1),
                target.workspace[ids].amax(-1),target.collision[ids].amax(-1)),-1)
            self.conditional.index_put_((self.target_family[ids],phase),values,accumulate=True)
            if e.cfg.profile_finetune.get('diagnostics_enabled',False):
                force=rotate_yaw(e.ee_force_ext_world[ids],heading(e.simulator.base_quat[ids]),True)
                loaded=force.abs()>.5
                signed=2*torch.arange(3,device=e.device)[None]+(force>0).long()
                pos=(measured[ids]-target.position[ids]).square()
                vel=(e.compliance.measured_velocity()[ids]-target.velocity[ids]).square()
                data=torch.stack((loaded.float(),pos*loaded,vel*loaded),-1)
                self.transient_errors.index_put_((self.transient[ids].long().flatten(),signed.flatten()),data.flatten(0,1),accumulate=True)

    def summary(self):
        accepted=self.accepted.tolist();loaded=self.loaded_episodes.tolist()
        result=dict(families=FAMILIES,bins='elevation index=floor(bin/2), radius index=bin%2',
            attempted=self.attempted.tolist(),accepted=self.accepted.tolist(),pose_rejected=self.rejections.tolist(),
            loaded_samples=self.loaded.tolist(),recovery_samples=self.recovery.tolist(),
            invalid_reference_samples=self.invalid.tolist(),active_offset_sum_m=self.active_offset_sum.tolist(),
            settling_timeouts=self.timeouts.tolist(),settling_timeout_count=int(self.timeouts.sum()),control_dt=self.env.dt,
            loaded_episodes=loaded,
            loaded_episode_fraction_of_pose_accepted=[[v/n if n else None for v,n in zip(row,denom)]
                                                      for row,denom in zip(loaded,accepted)],
            coverage_definition='Pose acceptance is paired; force onset/settling is independent per robot. '
                'Loaded episodes count once at actual EE force norm >0.5 N; denominator is pose-accepted episodes per family/bin, including settling timeouts. Empty bins are null.',
            legacy_grouping=self.native.summary(),
            legacy_grouping_note='Legacy counters include overlaid rows; use target-family/bin tables above for the new population.')
        if self.fresh:
            result.update(directions=force_directions().tolist(),
                exposure_axes=['family','pose_bin','direction','base_enabled'],
                accepted_by_condition=self.pose_acceptance.tolist(),
                loaded_seconds_by_condition=(self.exposure*self.env.dt).tolist(),
                direction_sampling_weights=self.direction_weights().tolist(),
                retry_statistics=self.retry_statistics.tolist(),
                retry_columns=['candidate_rows','recovered_rows','qualification_rows','first_failures','budget_skipped_rows','insufficient_recovery_time'],
                transient_errors=self.transient_errors.tolist(),
                qualification_failed=self.qualification_failed.tolist(),
                qualification_causes=self.qualification_causes.tolist(),
                proposal_counts=self.proposal_counts.tolist(),
                proposal_columns=['candidate_rows','native_path_pass','paired_displacement_pass'],
                qualification_cause_columns=['joint_not_ample','workspace_not_ample','collision_not_ample','travel_not_ample_or_missing_restriction'],
                conditional_sums=self.conditional.tolist(),
                estimator_sums=self.estimator_sums.tolist(),
                reference_health=dict(zip(('samples','constraint_invalid','over_30cm_including_invalid','nonfinite',
                    'maximum_offset_including_invalid_m','valid_over_30cm','maximum_valid_offset_m','terminal_recovery_failures'),self.reference_health.tolist())),
                estimator_columns='count, absolute errors then squared errors for base [vx,vy,yaw_rate], Cartesian EE [x,y,z] in arm command frame, EE force [x,y,z] in heading frame; units m/s,m/s,rad/s,m,m,m,N,N,N',
                conditional_axes=['family','phase:preload/loading/recovery','count,EE_norm_error_m,EE_squared_norm_error_m2,offset_m,gate,base_reference_mps,base_measured_mps,joint_gate,workspace_gate,collision_gate'],
                qualification_columns=['joint_gate','workspace_gate','collision_gate','finite_travel_error_m'])
        return result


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
