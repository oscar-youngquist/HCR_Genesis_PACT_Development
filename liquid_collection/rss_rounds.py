"""Episode ownership only; a fixed payload scene survives slot reassignment."""
from collections import deque

def sync_command_observations(env):
    """Update the current timestamp in all three owned observation views."""
    value=env.commands[:,:3]*env.commands_scale
    env.obs_buf[:,:3]=value
    env.obs_history_deque[-1][:,:3]=value
    env.obs_history[:,-env.num_obs:-env.num_obs+3]=value

class EpisodeQueue:
    def __init__(self,episodes,capacity,skip=()):
        if capacity<1:raise ValueError('Positive capacity required')
        self.pending=deque(e for e in episodes if e['episode_id'] not in skip)
        self.slots=[None]*capacity;self.completed=[]
        self.assign(range(capacity))
    def assign(self,slots):
        changed=[]
        for slot in slots:
            if self.slots[slot] is not None:raise ValueError('Cannot overwrite active episode')
            if self.pending:
                self.slots[slot]=self.pending.popleft();changed.append(slot)
        return changed
    def finish(self,slots):
        for slot in slots:
            episode=self.slots[slot]
            if episode is None:raise ValueError('Unassigned/duplicate terminal')
            self.completed.append(episode['episode_id']);self.slots[slot]=None
        return self.assign(slots)
    @property
    def active(self):return any(e is not None for e in self.slots)
