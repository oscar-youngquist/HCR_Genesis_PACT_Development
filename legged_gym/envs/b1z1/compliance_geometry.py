"""URDF FK and EE-only sphere guidance against torso/link primitives.

Not full-arm collision protection: only pairs containing the EE are evaluated.
"""
import math
import xml.etree.ElementTree as ET

import torch
from .ee_collision import point_segment, segment_segment, point_box, segment_box


def skew(v):
    x,y,z=v.unbind(-1); o=torch.zeros_like(x)
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(*v.shape[:-1],3,3)


def rotation(axis,angle):
    k=skew(axis)
    return torch.eye(3,device=axis.device,dtype=axis.dtype)+angle.sin()[...,None,None]*k+(1-angle.cos())[...,None,None]*(k@k)


def stable_batch(kernel):
    """Normalize pure row-independent kernel inputs; discard duplicate padding.

    Small row counts otherwise specialize singleton/shape-equality signatures.
    No reductions in these kernels couple different environment rows.
    """
    def call(*args):
        count=len(args[0])
        if count==0:return kernel(*args)
        ids=(torch.arange(32,device=args[0].device).clamp_max(count-1)
             if count<32 else None)
        inference=torch.is_inference_mode_enabled()
        def normalize(x):
            if not torch.is_tensor(x):return x
            value=x.index_select(0,ids) if ids is not None else x.contiguous()
            # Simulator views and freshly gathered qualification rows otherwise
            # have different dispatch keys during the same inference rollout.
            return value.clone() if value.is_inference()!=inference else value
        rows=tuple(normalize(x) for x in args)
        result=kernel(*rows)
        return tuple(x[:count] for x in result) if isinstance(result,tuple) else result[:count]
    return call


def prewarm_handoff(kernel):
    """Warm the single-demand qualification signature in each execution mode."""
    warmed=set()
    def call(*args):
        mode=torch.is_inference_mode_enabled()
        if mode not in warmed:
            # Qualification checks one direction; reference generation checks
            # three axes plus their combined demand. Neither query changes state.
            if args[0].shape[1]!=1:
                rows=(args[0][:32,:1],)+tuple(x[:32] if torch.is_tensor(x) else x for x in args[1:])
                kernel(*rows)
            warmed.add(mode)
        return kernel(*args)
    return call


class RobotGeometry:
    def __init__(self,path,joint_names,arm_indices,base_name,ee_name,feet,cfg,device):
        self.cfg=cfg
        self.graph_target_checks=(cfg.compile_geometry and torch.device(device).type=='cuda'
                                  and cfg.collision_compact_refinement)
        self.names=list(joint_names)
        self.arm_ids=torch.as_tensor(arm_indices,device=device,dtype=torch.long)
        self.arm_names=[self.names[i] for i in self.arm_ids.tolist()]
        self.base,self.ee,self.feet=base_name,ee_name,list(feet)
        root=ET.parse(path).getroot()
        self.joints=[]
        children={j.find('child').get('link'):j for j in root.findall('joint')}
        needed=set()
        roots={j.find('parent').get('link') for j in root.findall('joint')}-set(children)
        if len(roots)!=1:raise ValueError('Compliance requires one URDF root')
        self.root=roots.pop()
        for link in [base_name,ee_name]+list(feet):
            while link != self.root:
                j=children[link]; needed.add(j.get('name')); link=j.find('parent').get('link')
        known={self.root}
        remaining=[j for j in root.findall('joint') if j.get('name') in needed]
        self.parents={}
        self.arm_links=[]
        tensor=lambda a:torch.tensor(a,device=device,dtype=torch.float32)
        while remaining:
            ready=[j for j in remaining if j.find('parent').get('link') in known]
            if not ready: raise ValueError('Disconnected compliance URDF chain')
            for j in ready:
                origin=j.find('origin')
                xyz=tensor([float(x) for x in origin.get('xyz','0 0 0').split()] if origin is not None else [0,0,0])
                rpy=[float(x) for x in origin.get('rpy','0 0 0').split()] if origin is not None else [0,0,0]
                r=torch.eye(3,device=device)
                for a,angle in reversed(list(zip(torch.eye(3,device=device),rpy))):
                    r=r@rotation(a,tensor(angle))
                axis=j.find('axis')
                a=tensor([float(x) for x in axis.get('xyz').split()] if axis is not None else [1,0,0])
                a=a/a.norm().clamp_min(1e-8)
                parent,child=j.find('parent').get('link'),j.find('child').get('link')
                name=j.get('name'); kind=j.get('type')
                if kind != 'fixed' and name not in self.names:
                    raise ValueError('Missing compliance joint state: '+name)
                index=self.names.index(name) if name in self.names else None
                self.joints.append((name,parent,child,xyz,r,a,index,kind))
                self.parents[child]=parent
                if name in self.arm_names:self.arm_links.append(child)
                known.add(child); remaining.remove(j)
        # Use named foot chains, excluding torso and proximal hip mounting links.
        self.leg_segments=[]
        for foot in feet:
            chain=[foot]
            while chain[-1] != base_name:chain.append(self.parents[chain[-1]])
            chain.reverse()
            self.leg_segments.extend(zip(chain[1:-1],chain[2:]))
        trunk=root.find(f"link[@name='{base_name}']/collision")
        box=trunk.find('geometry/box')
        if box is None:raise ValueError('Compliance requires an explicit torso collision box')
        self.half_size=tensor([float(x)/2 for x in box.get('size').split()])
        o=trunk.find('origin')
        self.box_center=tensor([float(x) for x in o.get('xyz','0 0 0').split()] if o is not None else [0,0,0])
        if o is not None and any(float(x)!=0 for x in o.get('rpy','0 0 0').split()):
            raise ValueError('Rotated torso collision boxes need an explicit transform')
        # Compile fixed mounts once. Probes change only arm joints, so they
        # need neither leg FK nor Jacobians. Keep forward() as a parity oracle.
        by_child={j[2]:j for j in self.joints}
        def chain(link):
            result=[]
            while link!=self.root:
                result.append(by_child[link]);link=by_child[link][1]
            return list(reversed(result))
        p=tensor([0,0,0]);r=torch.eye(3,device=device)
        for name,_,_,offset,fixed,_,_,kind in chain(base_name):
            if kind!='fixed':raise ValueError('Compliance torso mount must be fixed')
            p=p+r@offset;r=r@fixed
        p=-(r.T@p);r=r.T
        self.arm_steps=[];order=[]
        for name,_,_,offset,fixed,a,_,kind in chain(ee_name):
            p=p+r@offset;r=r@fixed
            if kind!='fixed':
                if name not in self.arm_names or kind not in ('revolute','continuous'):
                    raise ValueError('Compliance EE chain must contain only configured revolute arm joints')
                k=skew(a)
                self.arm_steps.append((p,r,k,k@k,self.arm_names.index(name)))
                order.append(name);p=tensor([0,0,0]);r=torch.eye(3,device=device)
        if order!=self.arm_names:raise ValueError('Arm indices must follow URDF chain order')
        self.arm_tail=p
        excluded=set(cfg.ee_excluded_arm_segments)
        if any(i<0 or i>=len(self.arm_names) for i in excluded):
            raise ValueError('Invalid EE attachment-neighbour segment exclusion')
        # Segments 4/5 are the wrist attachment and own EE segment on Z1.
        # Exclusions are explicit, not inferred from distances or current pose.
        self.ee_obstacle_segments=[i for i in range(len(self.arm_names)) if i not in excluded]
        self.probe_fractions=torch.linspace(1/cfg.collision_probe_steps,1,cfg.collision_probe_steps,device=device)
        if cfg.compile_geometry and torch.device(device).type=='cuda':
            # No reference state, simulator calls or RNG enters these kernels.
            # Dynamic batch dimensions share code across bounded probe batches.
            self.forward=stable_batch(torch.compile(self.forward,dynamic=True,fullgraph=True))
            self._probe_clearance=torch.compile(self._probe_clearance,dynamic=True,fullgraph=True)
            self.path_clearance=torch.compile(self.path_clearance,dynamic=True,fullgraph=True)
            self.point_clearance=torch.compile(self.point_clearance,dynamic=True,fullgraph=True)
            self._recovery_clearance=stable_batch(self.point_clearance)
            # Full-batch refinements prefer predictable latency over graph-tree
            # capture. Keep the previous bucketed graph path as an opt-in mode.
            mode='reduce-overhead' if self.graph_target_checks else 'default'
            self._target_path_allowed=torch.compile(self._target_path_allowed,dynamic=True,fullgraph=True,mode=mode)
            self.handoff_paths=prewarm_handoff(stable_batch(torch.compile(self.handoff_paths,dynamic=True,fullgraph=True)))
            # Separate entry points leave FK used inside fused collision graphs
            # untouched. No result is cached across configurations or targets.
            self._travel_kernels={name:stable_batch(torch.compile(getattr(self,name),dynamic=True,fullgraph=True))
                for name in ('arm_points','arm_position_jacobian','_travel_step','_refine_masked')}

    def travel_kernel(self,name,*args):
        kernels=getattr(self,'_travel_kernels',None)
        return (kernels[name] if kernels is not None else getattr(self,name))(*args)

    def recovery_clearance(self,*args):
        return getattr(self,'_recovery_clearance',self.point_clearance)(*args)

    @staticmethod
    def task_to_body(point,base_pos,base_quat,yaw):
        """Heading-relative x/y and world-z [m] to the measured torso frame."""
        from .directional_compliance import world_position
        from legged_gym.utils.math_utils import quat_rotate_inverse
        if point.ndim==2:
            return quat_rotate_inverse(base_quat,world_position(point,base_pos,yaw)-base_pos)
        world=world_position(point,base_pos[:,None],yaw[:,None])-base_pos[:,None]
        quat=base_quat[:,None].expand(*point.shape[:-1],4)
        return quat_rotate_inverse(quat.reshape(-1,4),world.reshape(-1,3)).reshape_as(point)

    def handoff_paths(self,directions,previous,measured,arm,legs,base_pos,base_quat,yaw,margin):
        from .directional_compliance import collision_approach
        result=torch.zeros(directions.shape[:2],device=directions.device,dtype=directions.dtype)
        for origin in (measured,previous):
            start=origin[:,None].expand_as(directions)
            p=self.task_to_body(start,base_pos,base_quat,yaw)
            end=self.task_to_body(start+directions,base_pos,base_quat,yaw)
            clearance=self.point_clearance(p,arm[:,None],legs[:,None])
            path=self.path_clearance(p,end,arm[:,None],legs[:,None])
            result=torch.maximum(result,collision_approach(clearance,path,margin))
        return result

    def target_path_allowed(self,*rows,lower,upper,underground,witness=None):
        # Bound target candidates separately from clearance scratch. Keeping a
        # 4096-env first check together amortizes launches; all probes remain.
        size=4096
        results=[]
        for start in range(0,len(rows[0]),size):
            part=tuple(x[start:start+size] for x in rows)
            count=len(part[0])
            supplied=None if witness is None else tuple(x[start:start+size] for x in witness)
            if self.cfg.compile_geometry and part[0].is_cuda:
                # CUDA graphs otherwise record a graph for every unsafe-row
                # count. Power-of-two buckets bound that cache; pad only by
                # duplicating the final selected row, never by adding safe rows.
                bucket=min(size,max(32,1<<(count-1).bit_length()))
                ids=torch.arange(bucket,device=part[0].device).clamp_max(count-1)
                part=tuple(x.index_select(0,ids) for x in part)
                if supplied is not None:supplied=tuple(x.index_select(0,ids) for x in supplied)
            # Own the small boolean output before another replay reuses storage.
            if supplied is None and getattr(self.cfg,'full_travel_check',False):
                candidate,_,q,j,limits,measured,_,_,_,base_pos,base_quat,yaw,_=part
                dq,ok,_=self.travel_witness(candidate,q,j,limits,measured,base_pos,base_quat,yaw)
                supplied=(dq,ok)
            results.append(self._target_path_allowed(*part,lower,upper,underground,supplied)[:count].clone())
        return torch.cat(results)

    def _target_path_allowed(self,candidate,previous,q,j,limits,measured,start_clear,arm,legs,
                             base_pos,base_quat,yaw,center,lower,upper,underground,witness=None):
        """Fuse the existing predicate, not a cheaper geometric approximation.

        Joint probes and both full Cartesian sweeps keep their original frames,
        exclusions and approach/retreat tests. Inputs are frozen for this interval.
        """
        from .directional_compliance import directional_probe
        if witness is not None:
            dq,travel_ok=witness
        else:
            dq,_,_=directional_probe(j,q,limits,candidate-measured,self.cfg)
            travel_ok=torch.ones(len(q),device=q.device,dtype=torch.bool)
        probe=q[:,None]+dq[:,None]*self.probe_fractions[None,:,None]
        leg_probe=legs[:,None].expand(-1,self.cfg.collision_probe_steps,-1,-1,-1)
        minimum=self._probe_clearance(probe.flatten(0,1),leg_probe.flatten(0,1)).reshape(
            len(q),self.cfg.collision_probe_steps,-1).amin(1)
        allowed=((minimum>=0)|(minimum>start_clear+1e-6)).all(-1)
        start=torch.stack((measured,previous),1)
        p=self.task_to_body(start,base_pos,base_quat,yaw)
        end=self.task_to_body(candidate,base_pos,base_quat,yaw)
        clearance=self.point_clearance(p,arm[:,None],legs[:,None])
        path=self.path_clearance(p,end[:,None].expand_as(p),arm[:,None],legs[:,None])
        end_clearance=self.point_clearance(end,arm,legs)[:,None]
        allowed &= ((path>=0)|((clearance<0)&(path>=clearance-1e-6)&(end_clearance>clearance+1e-6))).all(-1).all(-1)
        local=candidate-center
        allowed &= ~((local>lower)&(local<upper)).all(-1) & (local[:,2]>=underground)
        swept=segment_box(previous-center,local,(lower+upper)/2,(upper-lower)/2)
        return allowed & (swept>=0) & travel_ok

    def _travel_step(self,q,j,limits,demand):
        # The local probe supplies directional headroom weighting; recompute
        # the finite displacement without its 4-cm / dq probe-size restriction.
        seed=torch.linalg.solve(j@j.transpose(-1,-2)+self.cfg.dls_damping**2*
            torch.eye(3,device=j.device,dtype=j.dtype),demand.unsqueeze(-1))
        raw=(j.transpose(-1,-2)@seed).squeeze(-1)
        margin=self.cfg.joint_margin
        headroom=torch.where(raw>=0,limits[...,1]-q-margin,q-limits[...,0]-margin).clamp_min(0)
        weights=(headroom/self.cfg.joint_headroom).clamp(0,1).square()
        jw=j*weights[:,None]
        dq=(jw.transpose(-1,-2)@torch.linalg.solve(jw@j.transpose(-1,-2)+
            self.cfg.dls_damping**2*torch.eye(3,device=j.device,dtype=j.dtype),demand.unsqueeze(-1))).squeeze(-1)
        return dq

    def arm_position_jacobian(self,q):
        """Analytic body-frame FK/Jacobian using the same fixed URDF mounts."""
        p=q.new_zeros(len(q),3)
        eye=torch.eye(3,device=q.device,dtype=q.dtype)
        r=eye.expand(len(q),3,3)
        origins=[];axes=[]
        for offset,fixed,k,k2,index in self.arm_steps:
            p=p+(r@offset).squeeze(-1)
            r=r@fixed
            axis=torch.stack((k[2,1],k[0,2],k[1,0]))
            origins.append(p);axes.append(r@axis)
            angle=q[:,index,None,None]
            r=r@(eye+angle.sin()*k+(1-angle.cos())*k2)
        end=p+r@self.arm_tail
        jac=torch.stack([torch.cross(a,end-o,dim=-1) for a,o in zip(axes,origins)],-1)
        return end,jac

    @torch.no_grad()
    def travel_witness(self,candidate,q,j,limits,measured,base_pos,base_quat,yaw):
        # Keep data-dependent compaction outside compiled collision kernels.
        limits=limits.expand(*q.shape,2)
        lo,hi=limits[...,0]+self.cfg.joint_margin,limits[...,1]-self.cfg.joint_margin
        end=torch.maximum(torch.minimum(q+self.travel_kernel('_travel_step',q,j,limits,candidate-measured),hi),lo)
        desired=self.task_to_body(candidate,base_pos,base_quat,yaw)
        error=(self.travel_kernel('arm_points',end)[:,-1]-desired).norm(dim=-1)
        initial_error=error.clone()
        # Compact once, then freeze converged rows inside the fused loop instead
        # of synchronizing/gathering a new subset at every opportunity.
        ids=(error>self.cfg.full_travel_tolerance).nonzero().flatten()
        if len(ids):
            refined,residual=self.travel_kernel('_refine_masked',end[ids],error[ids],
                limits[ids],desired[ids],lo[ids],hi[ids])
            end[ids]=refined
            error[ids]=residual
        joint_ok=((end>=lo)&(end<=hi)).all(-1)
        finite=torch.isfinite(end).all(-1)&torch.isfinite(error)
        ok=(error<=self.cfg.full_travel_tolerance)&joint_ok&finite
        # Detached last-call rows for offline diagnostics. Path checks remain
        # separate; numerical nonconvergence is not proven unreachability.
        self.last_travel_diagnostics=dict(initial_residual=initial_error, residual=error.clone(),
            recovered=(initial_error>self.cfg.full_travel_tolerance)&ok,
            no_witness=~ok, joint_margin=joint_ok, nonfinite=~finite,
            residual_above_tolerance=error>self.cfg.full_travel_tolerance)
        return end-q,ok,error

    def _refine_masked(self,end,error,limits,desired,lo,hi):
        # Fixed opportunities, with converged rows frozen entirely on device.
        for _ in range(self.cfg.full_travel_refinements):
            active=error>self.cfg.full_travel_tolerance
            pose,jac=self.arm_position_jacobian(end)
            delta=self._travel_step(end,jac,limits,desired-pose)
            delta=delta*(self.cfg.full_travel_refinement_step/delta.abs().amax(-1).clamp_min(1e-12)).clamp_max(1)[:,None]
            proposal=torch.maximum(torch.minimum(end+delta,hi),lo)
            residual=(self.arm_points(proposal)[:,-1]-desired).norm(dim=-1)
            better=active&(residual<error)
            end=torch.where(better[:,None],proposal,end)
            error=torch.where(active,torch.minimum(error,residual),error)
        return end,error

    def forward(self,q):
        n=len(q); eye=torch.eye(3,device=q.device,dtype=q.dtype).expand(n,3,3)
        pos={self.root:q.new_zeros(n,3)}; rot={self.root:eye}; origins={}; axes={}
        for name,parent,child,offset,r,a,index,kind in self.joints:
            p=pos[parent]+torch.einsum('bij,j->bi',rot[parent],offset)
            rr=rot[parent]@r
            origins[name]=p; axes[name]=torch.einsum('bij,j->bi',rr,a)
            if kind in ('revolute','continuous'):rr=rr@rotation(a,q[:,index])
            elif kind=='prismatic':p=p+axes[name]*q[:,index,None]
            pos[child],rot[child]=p,rr
        arm=torch.stack([origins[name] for name in self.arm_names]+[pos[self.ee]],1)
        jac=torch.stack([torch.cross(axes[name],pos[self.ee]-origins[name],dim=-1) for name in self.arm_names],-1)
        legs=torch.stack([torch.stack((pos[a],pos[b]),1) for a,b in self.leg_segments],1)
        # Z1 and trunk are siblings under the fixed URDF root. Express every
        # output in the measured torso frame, including nonidentity fixed mounts.
        inverse=rot[self.base].transpose(1,2)
        ee=torch.einsum('bij,bj->bi',inverse,pos[self.ee]-pos[self.base])
        arm=torch.einsum('bij,bkj->bki',inverse,arm-pos[self.base][:,None])
        legs=torch.einsum('bij,bklj->bkli',inverse,legs-pos[self.base][:,None,None])
        return ee,inverse@jac,arm,legs

    def arm_points(self,q):
        eye=torch.eye(3,device=q.device,dtype=q.dtype)
        p=q.new_zeros(len(q),3);r=eye.expand(len(q),3,3);points=[]
        for offset,fixed,k,k2,index in self.arm_steps:
            p=p+torch.einsum('bij,j->bi',r,offset);points.append(p)
            rr=eye+q[:,index].sin()[:,None,None]*k+(1-q[:,index].cos())[:,None,None]*k2
            r=r@fixed@rr
        points.append(p+torch.einsum('bij,j->bi',r,self.arm_tail))
        return torch.stack(points,1)

    def clearance(self,q,full_q,legs=None):
        return self.clearance_pairs(q,full_q,legs).amin(-1)

    def clearance_pairs(self,q,full_q,legs=None):
        shape=q.shape[:-1]
        if legs is None:legs=self.forward(full_q)[3]
        legs=legs.reshape(len(full_q),*([1]*(q.ndim-2)),*legs.shape[1:]).expand(*shape,*legs.shape[1:])
        # Probe count grows with environments; bound geometry scratch memory while
        # keeping all per-contact arithmetic on device (no per-robot CPU loop).
        flat=q.reshape(-1,q.shape[-1]);legs=legs.reshape(len(flat),*legs.shape[-3:])
        size=self.cfg.collision_batch_size
        return torch.cat([self._probe_clearance(part,leg)
                          for part,leg in zip(flat.split(size),legs.split(size))]).reshape(*shape,-1)

    def _probe_clearance(self,q,legs):
        return self._clearance_points(self.arm_points(q),legs)

    def _clearance_flat(self,full):
        # Unoptimized reference path retained for focused numerical-parity tests.
        _,_,arm,legs=self.forward(full)
        return self._clearance_points(arm,legs).amin(-1)

    def _clearance_points(self,arm,legs):
        return self.point_clearance(arm[...,-1,:],arm,legs)

    def point_clearance(self,ee,arm,legs):
        box=point_box(ee,self.box_center,self.half_size)-self.cfg.ee_radius
        leg=point_segment(ee[...,None,:],legs[...,0,:],legs[...,1,:])-self.cfg.ee_radius-self.cfg.leg_radius
        ids=self.ee_obstacle_segments
        other=point_segment(ee[...,None,:],arm[...,:-1,:][...,ids,:],arm[...,1:,:][...,ids,:])-self.cfg.ee_radius-self.cfg.arm_radius
        return torch.cat((box[...,None],leg,other),-1)

    def path_clearance(self,start,end,arm,legs):
        """Swept EE sphere over the full requested Cartesian segment.

        Obstacle primitives are frozen at the supplied probe/measurement pose;
        configuration probes separately check their motion. No IK certificate.
        """
        box=segment_box(start,end,self.box_center,self.half_size)-self.cfg.ee_radius
        ids=self.ee_obstacle_segments
        leg=segment_segment(start[...,None,:],end[...,None,:],legs[...,0,:],legs[...,1,:])-self.cfg.ee_radius-self.cfg.leg_radius
        other=segment_segment(start[...,None,:],end[...,None,:],arm[...,:-1,:][...,ids,:],arm[...,1:,:][...,ids,:])-self.cfg.ee_radius-self.cfg.arm_radius
        swept=torch.cat((box[...,None],leg,other),-1)
        return torch.minimum(swept,torch.minimum(self.point_clearance(start,arm,legs),self.point_clearance(end,arm,legs)))
