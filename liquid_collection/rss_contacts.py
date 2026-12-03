"""Evaluation-only native rigid contact integration, world N, no SPH forces.

Audited Genesis func_update_contact_force: contact_data.force acts ON link_b;
link_a receives its negative. Projection onto the actual contact normal splits
normal/friction forces. Each native force is integrated once over substep_dt.
"""
import torch
import warp as wp

@wp.kernel
def _contacts(a:wp.array2d(dtype=wp.int32),b:wp.array2d(dtype=wp.int32),
              f:wp.array3d(dtype=wp.float32),n:wp.array3d(dtype=wp.float32),
              counts:wp.array(dtype=wp.int32),ground:wp.array(dtype=wp.int32),dt:float,
              total:wp.array3d(dtype=wp.float32),normal:wp.array3d(dtype=wp.float32),
              invalid:wp.array(dtype=wp.int32)):
    env=wp.tid()
    count=counts[env]
    if count<0 or count>=a.shape[0]:invalid[env]=1
    for i in range(wp.min(wp.max(count,0),a.shape[0])):
        la=a[i,env];lb=b[i,env]
        if la<0 or lb<0 or la>=ground.shape[0] or lb>=ground.shape[0]:
            invalid[env]=1
        else:
            ga=ground[la]!=0;gb=ground[lb]!=0
            if ga!=gb:
                link=la
                sign=float(-1.0)
                if ga:link=lb;sign=1.0
                force=wp.vec3(f[i,env,0],f[i,env,1],f[i,env,2])*sign
                direction=wp.vec3(n[i,env,0],n[i,env,1],n[i,env,2])
                length=wp.dot(direction,direction)
                if not wp.isfinite(force[0]) or not wp.isfinite(force[1]) or not wp.isfinite(force[2]) or not wp.isfinite(length) or length<0.5:
                    invalid[env]=1
                else:
                    nf=direction*(wp.dot(force,direction)/length)
                    for axis in range(3):
                        total[env,link,axis]+=dt*force[axis]
                        normal[env,link,axis]+=dt*nf[axis]

class NativeGroundContacts:
    def __init__(self,sim):
        from genesis.utils.misc import ti_to_torch
        self.sim=sim;self.rigid=sim._scene.sim.rigid_solver
        state=self.rigid.collider._collider_state
        self.views=[ti_to_torch(getattr(state.contact_data,k),copy=False) for k in ('link_a','link_b','force','normal')]
        self.counts=ti_to_torch(state.n_contacts,copy=False)
        self.errno=ti_to_torch(self.rigid._errno,copy=False)
        device=sim._device
        self.total=torch.zeros(sim._num_envs,self.rigid.n_links,3,device=device)
        self.normal=torch.zeros_like(self.total);self.invalid=torch.zeros(sim._num_envs,dtype=torch.int32,device=device)
        ground=torch.zeros(self.rigid.n_links,dtype=torch.int32,device=device)
        entity=sim._gs_terrain;ground[entity.link_start:entity.link_end]=1
        self.ground=ground;self.calls=0;self.dt=float(self.rigid.substep_dt)
        wp.init()
        self.inputs=[wp.from_torch(v) for v in (*self.views,self.counts,self.ground)]
        self.outputs=[wp.from_torch(v) for v in (self.total,self.normal,self.invalid)]
        self.original=self.rigid.substep
        def substep(f):
            self.original(f)
            wp.launch(_contacts,dim=sim._num_envs,inputs=[*self.inputs,self.dt,*self.outputs],
                      device=str(device),stream=wp.stream_from_torch(self.total.device))
            self.calls+=1
        self.rigid.substep=substep

    def begin(self):
        self.total.zero_();self.normal.zero_();self.invalid.zero_();self.calls=0

    def finish(self):
        dt=self.calls*self.dt
        if dt<=0:raise RuntimeError('No native contact intervals captured')
        self.total.div_(dt);self.normal.div_(dt)
        # Native broad/narrow-phase overflow bits are scene-wide: invalidate
        # every row rather than silently reporting incomplete support forces.
        self.invalid.bitwise_or_(((self.errno.reshape(-1)[0].to(torch.int64)&3)!=0).to(torch.int32))

    def reset(self,ids):
        self.total[ids]=0;self.normal[ids]=0;self.invalid[ids]=0

    def close(self):self.rigid.substep=self.original
