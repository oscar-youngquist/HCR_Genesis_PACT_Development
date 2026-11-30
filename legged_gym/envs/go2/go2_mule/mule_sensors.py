"""MULE's cached noisy, clipped features; BR keeps its raw-unit cache."""
from rsl_rl.beyond_robustness_sensors import BRActorObservationCache


class MULEActorObservationCache(BRActorObservationCache):
    def refresh(self, clean, ids=None, *, redraw=True):
        super().refresh(clean, ids, redraw=redraw)
        rows=slice(None) if ids is None else ids
        self.values[rows]=self.values[rows].clamp(-self.clip,self.clip)
