"""Privileged joint mechanics in configured B1Z1 joint order (19 joints).

Installed Isaac Sim 5.x exposes static/dynamic friction *efforts* and viscous
friction separately. Static friction is set-valued at rest: it is NOT mu*sign(v).
This continuous-time model includes slip friction, but does not claim to reproduce
PhysX's implicit stiction/contact/drive solver near zero velocity.
"""
import torch

FIELDS=('armature','damping','stiffness','position_target','velocity_target',
        'static_friction','dynamic_friction','viscous_friction')
WIDTH=19*len(FIELDS)


def correct(mass, bias, q, velocity, packet):
    if packet.shape[-1]!=WIDTH or q.shape[-1]!=19 or velocity.shape[-1]!=25:
        raise ValueError('Invalid B1Z1 joint mechanics packet')
    a,d,k,qt,vt,fs,fd,fv=packet.split(19,-1)
    result=mass.clone();h=bias.clone()
    result[:,6:,6:]+=torch.diag_embed(a)
    v=velocity[:,6:]
    # Passive drive is distinct from the explicit controller's executed PD/FF
    # effort, which is already on the RHS. Never add that effort here again.
    h[:,6:]+=d*(v-vt)+k*(q-qt)+fv*v+fd*torch.sign(v)
    return result,h


def stiction_uncertain(packet,velocity,epsilon=1e-3):
    return (packet[:,5*19:6*19]>0)&(velocity[:,6:].abs()<=epsilon)
