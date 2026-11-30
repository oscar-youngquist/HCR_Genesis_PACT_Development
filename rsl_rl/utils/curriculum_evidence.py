"""Generic completed-window tracking and failure-rate evidence gate."""
import math
from copy import deepcopy

class TrackingSurvivalGate:
    """Intervention readiness latch, settling and best-window survival gate.

    Uses the DR tracking EMA/quantile convention, but references only improve
    after initialization. Decisions affect subsequent rollouts; no reset clock.
    """
    WAIT_READY, SETTLING, EVIDENCE, TRACKING, FAILURE, OPEN, WARMUP, INTERVAL, COMPLETE = range(9)

    def __init__(self, cfg):
        self.settling = int(cfg.disturbance_settling_iterations)
        self.window = int(cfg.disturbance_gate_window_iterations)
        self.min_exposure = float(cfg.disturbance_gate_min_env_seconds)
        self.tracking_ratio = float(cfg.recovery_ratio)
        self.min_tracking = float(cfg.min_reward_to_step)
        self.quantile = float(cfg.best_reward_quantile)
        self.failure_ratio = float(cfg.disturbance_survival_ratio)
        self.failure_allowance = float(cfg.disturbance_failure_allowance)
        if (self.settling != cfg.disturbance_settling_iterations or self.settling < 0
                or self.window != cfg.disturbance_gate_window_iterations or self.window < 1
                or not math.isfinite(self.min_exposure) or self.min_exposure <= 0
                or not 0 < self.tracking_ratio <= 1 or not 0 <= self.quantile <= 1
                or not math.isfinite(self.min_tracking) or self.min_tracking < 0
                or not math.isfinite(self.failure_ratio) or self.failure_ratio < 1
                or not math.isfinite(self.failure_allowance) or self.failure_allowance < 0):
            raise ValueError('Invalid tracking/survival gate configuration')
        self.completion_iteration = None
        self.last_iteration = -1
        self.tracking_reference = self.failure_reference = None
        self.tracking_threshold = self.failure_threshold = None
        self.failure_rate = None
        self.history = []
        self.window_iterations = 0
        self.failures = self.exposure = 0.
        self.window_valid = True
        self.gate = False
        self.reason = self.WAIT_READY

    def finish(self, iteration, ready_event, ema, count, failures, exposure):
        consecutive = self.last_iteration < 0 or iteration == self.last_iteration + 1
        self.last_iteration = iteration
        if self.completion_iteration is None:
            if not ready_event:
                self.reason = self.WAIT_READY
                return False
            self.completion_iteration = iteration
            self.reason = self.SETTLING
            return False  # evidence starts AFTER the completing rollout
        valid = (consecutive and all(v is not None and math.isfinite(v)
                 for v in (ema, count, failures, exposure))
                 and count > 0 and exposure > 0 and failures >= 0)
        # Use the previous complete-window gate, never this iteration's decision.
        ready = (valid and self.gate and iteration-self.completion_iteration >= self.settling)
        if self.gate:
            self.reason = self.OPEN
        self.window_iterations += 1
        self.window_valid &= valid
        if valid:
            self.history.append(ema)
            self.failures += failures
            self.exposure += exposure
        else:
            self.gate = False
            self.reason = self.EVIDENCE
        if self.window_iterations >= self.window:
            if self.window_valid and self.exposure >= self.min_exposure:
                reference = sorted(self.history)[int(self.quantile*(len(self.history)-1))]
                self.tracking_reference = (reference if self.tracking_reference is None
                                           else max(self.tracking_reference, reference))
                self.failure_rate = self.failures/self.exposure
                self.failure_reference = (self.failure_rate if self.failure_reference is None
                                          else min(self.failure_reference, self.failure_rate))
                self.tracking_threshold = max(self.min_tracking, self.tracking_ratio*self.tracking_reference)
                self.failure_threshold = self.failure_ratio*self.failure_reference+self.failure_allowance
                good_tracking = ema >= self.tracking_threshold
                good_failure = self.failure_rate <= self.failure_threshold
                self.gate = good_tracking and good_failure
                self.reason = self.TRACKING if not good_tracking else self.FAILURE if not good_failure else self.OPEN
            else:
                self.gate = False
                self.reason = self.EVIDENCE
            self.history = []
            self.window_iterations = 0
            self.failures = self.exposure = 0.
            self.window_valid = True
        if iteration-self.completion_iteration < self.settling:
            self.reason = self.SETTLING
        return ready

    def metrics(self, iteration):
        available = lambda v: float('nan') if v is None else v
        elapsed = 0 if self.completion_iteration is None else max(0,iteration-self.completion_iteration)
        return dict(settling_iterations=min(elapsed,self.settling), gate_open=int(self.gate),
            pause_reason=self.reason, tracking_reference=available(self.tracking_reference),
            tracking_threshold=available(self.tracking_threshold), failure_reference=available(self.failure_reference),
            failure_threshold=available(self.failure_threshold), failures_per_env_second=available(self.failure_rate))

    def state_dict(self):
        return dict(version=1, **deepcopy(vars(self)))

    def load_state_dict(self, state):
        if state.get('version') != 1 or set(state) != {'version', *vars(self)}:
            raise ValueError('Incompatible tracking/survival gate state')
        self.__dict__.update(deepcopy({k:v for k,v in state.items() if k != 'version'}))



class ReadinessSurvivalGate(TrackingSurvivalGate):
    """Intervention readiness event, no QP dependency; reject duplicates and bad windows.

    The generic HardPACT wrapper deliberately retains its previous-window timing.
    The readiness gate also closes immediately on a newly completed bad/insufficient window.
    """
    reasons=('waiting_readiness','settling','incomplete_or_invalid_evidence','tracking_below_floor',
             'failure_rate_too_high','open','warmup','step_interval','complete')

    def finish(self,iteration,ready_event,ema,count,failures,exposure):
        if iteration<=self.last_iteration: return False
        ready=super().finish(iteration,ready_event,ema,count,failures,exposure)
        return ready and self.gate

    @property
    def hold_reason(self): return self.reasons[self.reason]
