"""Simulator-neutral MULE learning; physical stage scheduling belongs to the adapter."""
from dataclasses import asdict
from pathlib import Path
import json
import math
import random
import time
import numpy as np
import torch
from legged_gym.envs.go2.go2_mule.go2_mule import Go2MULE, MULEObservation
from legged_gym.envs.go2.go2_mule.mule_schema import MULEHistory
from rsl_rl.modules.actor_critic_mule import ActorCriticMULE
from rsl_rl.algorithms.ppo_mule import PPOMULE
from rsl_rl.utils.learning_diagnostics import (LearningEpisodeDiagnostics, policy_diagnostics,
    compatible_training_metrics, format_training_summary)
from rsl_rl.utils.training_checkpoint import atomic_save
from rsl_rl.utils import training_checkpoint as checkpoint
from copy import deepcopy


def training_cuda_rng(data, target_device, *, exact=False, device_count=None):
    """Select, never mutate, CUDA RNG restoration. Fresh maps the training GPU
    only; unrelated visible GPUs need not match. CPU/CUDA algorithm differences
    preclude bitwise continuation across device types, reported by the caller.
    """
    states=data.get('cuda_rng'); target=torch.device(target_device)
    if states is None: return []
    count=torch.cuda.device_count() if device_count is None else device_count
    if exact:
        if states is not None and len(states)!=count: raise ValueError('Exact CUDA RNG device count differs')
        return [] if states is None else list(enumerate(states))
    source=torch.device(data['device'])
    if target.type!='cuda' or source.type!='cuda' or states is None: return []
    source_index=data.get('training_cuda_index',source.index if source.index is not None else 0)
    target_index=target.index if target.index is not None else torch.cuda.current_device()
    if source_index>=len(states) or target_index>=count: raise ValueError('Missing training-device CUDA RNG')
    return [(target_index,states[source_index])]


class MULERunner:
    def __init__(self, env, config, device='cpu', log_dir=None, writer=None, phase_transition_hook=None, console=True):
        if not isinstance(env, Go2MULE): raise TypeError('Expected the Go2MULE adapter interface')
        if env.input_schema != config.schema or env.num_envs != config.num_envs:
            raise ValueError('Environment/learning schema or environment count differs')
        for key in ('control_dt', 'action_scale', 'clip_actions'):
            if getattr(env.cfg, key) != getattr(config, key): raise ValueError(f'Environment {key} differs')
        self.env, self.config, self.device = env, config, torch.device(device)
        self.cfg=self.train_cfg=config
        random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
        self.alg = PPOMULE(ActorCriticMULE(config), config, self.device)
        self.history = MULEHistory(config.schema, config.num_envs, self.device)
        self._curriculum_tracking_sum=0.; self._curriculum_tracking_count=0
        self._curriculum_failures=0.; self._curriculum_exposure=0.; self._curriculum_complete=True
        self.standing_position = torch.tensor(env.cfg.standing_position, device=self.device)
        self.current = None
        self.interactions, self.control_steps = 0, 0
        self.episode_returns = torch.zeros(config.num_envs, 2, device=self.device)
        self.episode_lengths = torch.zeros(config.num_envs, dtype=torch.long, device=self.device)
        self.episode_diagnostics=LearningEpisodeDiagnostics(config.num_envs,self.device,config.control_dt,
            getattr(env,'max_episode_length_s',None),streams=('nominal','adaptive'))
        self.console,self.total_time,self.last_logged_metrics=console,0.,{}
        self.log_dir = None if log_dir is None else Path(log_dir)
        self.writer = writer
        self._owns_writer=False
        # Optional future curriculum callback returns an optimization phase, not a payload schedule.
        self.phase_transition_hook = phase_transition_hook
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            if writer is None:
                from torch.utils.tensorboard import SummaryWriter
                self.writer=SummaryWriter(str(self.log_dir)); self._owns_writer=True
            manifest = dict(environment=asdict(env.cfg), training=config.resolved(), model_contract=config.contract())
            if hasattr(env,'physical_contract'): manifest['physical_contract']=env.physical_contract()
            if hasattr(env,'resolved'): manifest['inheritance']=env.resolved.manifest
            (self.log_dir/'mule_configuration.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))

    def _validate_observation(self, observation, *, terminal=False):
        if not isinstance(observation, MULEObservation): raise TypeError('Expected MULEObservation')
        n, s = self.config.num_envs, self.config.schema
        for key, width in (('actor', 45), ('critic', s.critic_dim), ('velocity_b', 3)):
            x = getattr(observation, key)
            if x.shape != (n, width) or x.dtype != torch.float32 or x.device != self.device:
                raise ValueError(f'Invalid {key} observation')
            if not terminal and key != 'velocity_b' and not torch.isfinite(x).all():
                raise ValueError(f'Nonfinite live {key}')
        for key, dtype in (('episode_id', torch.long), ('supervision_valid', torch.bool)):
            x = getattr(observation, key)
            if x.shape != (n,) or x.dtype != dtype or x.device != self.device: raise ValueError(f'Invalid {key}')
        f = observation.foot_force_estimate
        if (f.force_b.shape != (n, 4, 3) or f.valid.shape != (n, 4) or f.valid.dtype != torch.bool
                or f.force_b.device != self.device or f.valid.device != self.device):
            raise ValueError('Invalid deployable force estimate')
        if not terminal and not torch.isfinite(torch.where(f.valid[..., None], f.force_b, 0.)).all():
            raise ValueError('Nonfinite valid force estimate')
        if not isinstance(observation.timestamp, int): raise ValueError('Expected integer control timestamp')

    def _fresh_environment(self):
        self.current = self.env.reset().snapshot()
        self._validate_observation(self.current)
        self.history = MULEHistory(self.config.schema, self.config.num_envs, self.device)
        self.episode_returns.zero_(); self.episode_lengths.zero_()
        self.episode_diagnostics.clear_episodes()

    def transition_to_joint_adaptation(self):
        """Explicit clean-boundary hook; does not change physical environment stage."""
        self.alg.transition_to_joint_adaptation()

    @torch.no_grad()
    def collect_step(self):
        """Collect one timestamp, also exposed for bounded/debug collectors."""
        if self.alg.pending is not None or self.alg.storage.full: raise RuntimeError('Consume pending rollout first')
        if self.current is None: self._fresh_environment()
        o = self.current.snapshot()
        self.history.append(o.actor, o.foot_force_estimate, o.episode_id, o.timestamp)
        h, ah = self.history.snapshot()
        command = self.alg.act(o, h, ah, self.standing_position)
        step = self.env.step(command)
        next_o = step.observation.snapshot()
        self._validate_observation(next_o)
        n = self.config.num_envs
        for key in ('terminated', 'timed_out', 'terminal_valid'):
            value = getattr(step, key)
            if value.shape != (n,) or value.dtype != torch.bool or value.device != self.device:
                raise ValueError(f'Invalid {key}')
        done = step.terminated | step.timed_out
        timeout = step.timed_out & ~step.terminated
        if next_o.timestamp != o.timestamp+1: raise ValueError('Expected exactly one control timestamp per action')
        if not torch.equal(next_o.episode_id != o.episode_id, done):
            raise ValueError('Auto-reset episode IDs must change exactly on termination/timeout')
        terminal = None if step.terminal is None else step.terminal.snapshot()
        terminal_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        if terminal is not None:
            self._validate_observation(terminal, terminal=True)
            if terminal.timestamp != next_o.timestamp: raise ValueError('Misaligned terminal timestamp')
            terminal_valid = done & step.terminal_valid & (terminal.episode_id == o.episode_id)
        if torch.any(timeout & ~terminal_valid): raise ValueError('Timeout requires same-episode terminal observation')
        terminal_values = torch.zeros(n, 2, device=self.device)
        if torch.any(timeout):
            critic = terminal.critic[timeout]
            if not torch.isfinite(critic).all(): raise ValueError('Nonfinite timeout critic inputs')
            terminal_values[timeout] = torch.stack(self.alg.model.values(critic), -1)
        # Auxiliary pair: history/velocity at t and same-episode observation at t+1.
        target = next_o.actor.clone()
        target_episode = next_o.episode_id.clone()
        target_valid = next_o.supervision_valid & ~done
        if terminal is not None:
            target[terminal_valid] = terminal.actor[terminal_valid]
            target_episode[terminal_valid] = terminal.episode_id[terminal_valid]
            target_valid[terminal_valid] = terminal.supervision_valid[terminal_valid]
        auxiliary_valid = o.supervision_valid & target_valid & (target_episode == o.episode_id)
        rewards = torch.stack((step.nominal_reward, step.adaptive_reward), -1)
        if rewards.shape != (n, 2) or not torch.isfinite(rewards).all(): raise ValueError('Invalid reward streams')
        ex = step.execution
        self.alg.record_outcome(rewards=rewards, terminal_values=terminal_values,
            terminated=step.terminated, timed_out=step.timed_out, terminal_valid=terminal_valid,
            auxiliary_valid=auxiliary_valid, next_observation=target, next_episode_id=target_episode,
            next_timestamp=torch.full_like(o.episode_id, next_o.timestamp),
            executed_target=ex.position_target, applied_torque=ex.applied_torque_nm,
            executed_source_id=ex.source_transition_id)
        tracking=step.curriculum_tracking
        self._curriculum_exposure+=n*self.config.control_dt
        non_failure=step.non_failure_resets
        if non_failure is None: non_failure=torch.zeros_like(step.terminated)
        if non_failure.shape!=step.terminated.shape or non_failure.dtype!=torch.bool:
            raise ValueError('Invalid non-failure reset mask')
        self._curriculum_failures+=int((step.terminated & ~non_failure).sum())
        if tracking is None:
            self._curriculum_complete=False
        else:
            if tracking.shape!=(n,) or tracking.device!=self.device: raise ValueError('Invalid raw tracking evidence')
            valid=torch.isfinite(tracking)
            self._curriculum_complete &= bool(valid.all())
            self._curriculum_tracking_sum+=float(tracking[valid].sum())
            self._curriculum_tracking_count+=int(valid.sum())
        self.current = next_o
        self.interactions += n; self.control_steps += 1
        self.episode_returns += rewards; self.episode_lengths += 1
        terms=step.reward_terms or {}
        if set(terms)-{'nominal','adaptive'}: raise ValueError('Diagnostic terms require named MULE reward streams')
        terms={owner+'/'+name:value for owner in self.alg.active_owners for name,value in terms.get(owner,{}).items()}
        self.episode_diagnostics.record(done,timeout,self.episode_lengths,failure=step.terminated,
            reasons=step.failure_reasons,reward_terms=terms,raw_timeout=step.timed_out,returns=self.episode_returns)
        completed_returns = self.episode_returns[done].clone()
        completed_lengths = self.episode_lengths[done].clone()
        self.episode_returns[done] = 0.; self.episode_lengths[done] = 0
        self.history.observations[done] = 0.; self.history.adaptive[done] = 0.
        self.history.episode_ids[done] = -1
        return rewards, completed_returns, completed_lengths, step.performance_metrics

    def collect_rollout(self):
        self.alg.require_boundary()
        self.episode_diagnostics.begin_iteration()
        self._curriculum_tracking_sum=0.; self._curriculum_tracking_count=0
        self._curriculum_failures=0.; self._curriculum_exposure=0.; self._curriculum_complete=True
        if self.phase_transition_hook is not None:
            phase = self.phase_transition_hook(self.alg.iteration, self.env)
            if phase == 'joint_adaptation': self.transition_to_joint_adaptation()
            elif phase not in (None, self.alg.model.phase): raise ValueError('Phase hook cannot reverse optimization')
        shared=getattr(self.env,'shared',None)
        automatic=self.phase_transition_hook is None and (shared is None or shared.mule.auto_joint_adaptation)
        self.alg.begin_iteration(automatic=automatic)
        if hasattr(self.env,'set_adaptive_introduction'):
            self.env.set_adaptive_introduction(self.alg.introduction.state_dict())
        if hasattr(self.env, 'begin_iteration'): self.env.begin_iteration(self.alg.iteration)
        if self.current is not None:
            refreshed = self.env.observe().snapshot()
            self._validate_observation(refreshed)
            if refreshed.timestamp != self.current.timestamp or not torch.equal(refreshed.episode_id, self.current.episode_id):
                raise ValueError('observe() advanced physics/reset/history')
            self.current = refreshed
        rewards, returns, lengths, performance = [], [], [], []
        for _ in range(self.config.num_steps_per_env):
            r, er, el, evidence = self.collect_step()
            rewards.append(r); returns.append(er); lengths.append(el)
            keys = ('lin_vel_tracking', 'ang_vel_tracking', 'terrain_level')
            if evidence is not None and all(k in evidence and math.isfinite(float(evidence[k])) for k in keys):
                count=float(evidence.get('valid_count',self.config.num_envs))
                if math.isfinite(count) and count>0:
                    performance.append({**{k: float(evidence[k]) for k in keys},'valid_count':count})
        self.alg.compute_returns(self.current.critic)  # Critic only: no history append or action/context sampling.
        reward = torch.stack(rewards).mean((0, 1))
        completed = torch.cat(lengths)
        episode = torch.cat(returns)
        metrics = dict(nominal_reward=float(reward[0]), adaptive_reward=float(reward[1]), episodes=len(completed))
        if len(completed):
            metrics.update(episode_length_steps=float(completed.float().mean()),
                nominal_episode_return=float(episode[:, 0].mean()), adaptive_episode_return=float(episode[:, 1].mean()))
        # Count-weighted finite rollout evidence; no completed-episode bias.
        count=sum(p['valid_count'] for p in performance)
        evidence = ({**{k:sum(p[k]*p['valid_count'] for p in performance)/count for k in keys},'valid_count':count}
                    if count>0 else None)
        evidence=dict(evidence or {},tracking_sum=self._curriculum_tracking_sum,
            tracking_count=self._curriculum_tracking_count,failures=self._curriculum_failures,
            exposure=self._curriculum_exposure,evidence_complete=self._curriculum_complete)
        return metrics, evidence

    @property
    def current_learning_iteration(self): return self.alg.iteration

    def learn(self, iterations=None, *, save_interval=None, final_checkpoint=True):
        """iterations is ADDITIONAL; None runs to the configured absolute budget."""
        if iterations is None: iterations = max(0, self.config.max_iterations-self.alg.iteration)
        if not isinstance(iterations, int) or iterations < 0: raise ValueError('Expected nonnegative iteration count')
        logs = []
        save_interval=self.config.save_interval if save_interval is None else save_interval
        for _ in range(iterations):
            started = time.perf_counter()
            collection, performance = self.collect_rollout()
            collected = time.perf_counter()
            losses = self.alg.update()
            updated = time.perf_counter()
            self.alg.update_entropy(performance)
            if hasattr(self.env,'set_adaptive_introduction'):
                self.env.set_adaptive_introduction(self.alg.introduction.state_dict())
            if hasattr(self.env, 'end_iteration'): self.env.end_iteration(self.alg.iteration-1, performance)
            metrics = {f'loss/{k}': v for k, v in losses.items()}
            metrics.update({f'train/{k}': v for k, v in collection.items()})
            metrics.update({'train/iteration': self.alg.iteration, 'train/interactions': self.interactions,
                'train/joint_adaptation': int(self.alg.model.phase == 'joint_adaptation'),
                'train/collection_s': collected-started, 'train/update_s': updated-collected})
            for owner in self.alg.active_owners:
                for key, value in self.alg.schedulers[owner].items(): metrics[f'train/{owner}/{key}'] = value
            self.total_time+=updated-started
            published=compatible_training_metrics(metrics,collected-started,updated-collected,
                self.config.num_envs*self.config.num_steps_per_env,streams=self.alg.active_owners)
            published.update(self.episode_diagnostics.metrics(active_streams=self.alg.active_owners))
            stds=[]
            for owner in self.alg.active_owners:
                std=getattr(self.alg.model,owner+'_actor').std
                stds.append(std.detach())
                published.update(policy_diagnostics(std,self.config.schema.joint_order,prefix='Policy/'+owner))
            published.update(policy_diagnostics(torch.stack(stds).mean(0),self.config.schema.joint_order))
            published.update({'Perf/total_time':self.total_time,'Perf/total_timesteps':self.interactions,
                'Train/phase_joint_adaptation':int(self.alg.model.phase=='joint_adaptation')})
            if hasattr(self.env,'iteration_metrics'): published.update(self.env.iteration_metrics())
            published.update({'MULE/adaptive_alpha':losses['adaptive_alpha'],
                'MULE/adaptive_raw_std':losses['adaptive_raw_std'],
                'MULE/adaptive_effective_std':losses['adaptive_effective_std'],
                'MULE/adaptive_correction_rms':losses['adaptive_correction_rms'],
                'MULE/ramp_progress':self.alg.introduction.progress})
            self.last_logged_metrics=published
            if self.writer is not None:
                for key, value in published.items(): self.writer.add_scalar(key, value, self.alg.iteration-1)
                if hasattr(self.writer,'add_text'):
                    gate=getattr(getattr(self.env,'domain_rand_curriculum',None),'sequence',None)
                    if gate is not None:
                        reason=gate.hold_reason if self.alg.introduction.complete else 'nominal_warmup' if self.alg.introduction.start_iteration is None else 'adaptive_ramp'
                        self.writer.add_text('Curriculum/disturbance_hold_reason',reason,self.alg.iteration-1)
                self.writer.flush()
            if self.console:
                print(format_training_summary('MULE',self.alg.iteration,self.alg.model.phase,published,self.config.max_iterations),flush=True)
            logs.append(metrics)
            if self.log_dir is not None and save_interval and self.alg.iteration % save_interval == 0:
                self.save(self.log_dir/f'model_{self.alg.iteration}.pt')
        if final_checkpoint and self.log_dir is not None:
            self.save(self.log_dir/f'model_{self.alg.iteration}.pt',stage_end=True)
        return logs

    def get_inference_policy(self): return self.alg.model.inference

    def close(self):
        if self._owns_writer: self.writer.close()

    def save(self, path, *, stage_end=False):
        algorithm = self.alg.state_dict()
        exact = bool(getattr(self.env, 'supports_exact_resume', False) and self.current is not None)
        if exact and not all(hasattr(self.env, name) for name in ('state_dict', 'validate_state_dict', 'load_state_dict')):
            raise ValueError('Exact environments must implement state validation/restoration')
        curriculum = self.env.curriculum_state_dict() if hasattr(self.env, 'curriculum_state_dict') else None
        state=checkpoint.envelope(self,stage_end=stage_end)
        # One tensor payload, two public views for legacy algorithm tooling.
        state['models']['model']=algorithm['model']; state['optimizers']=algorithm['optimizers']
        state['extra']['schedulers']=algorithm['schedulers']
        data=dict(version=3, device=str(self.device), algorithm=algorithm, environment_contract=asdict(self.env.cfg),
            physical_contract=self.env.physical_contract() if hasattr(self.env,'physical_contract') else None,
            training_cuda_index=(self.device.index if self.device.index is not None else torch.cuda.current_device()) if self.device.type=='cuda' else None,
            environment_state=self.env.state_dict() if exact else None, exact_environment=exact,
            curriculum=curriculum, interactions=self.interactions, control_steps=self.control_steps,
            episode_returns=self.episode_returns, episode_lengths=self.episode_lengths,
            episode_diagnostics=self.episode_diagnostics.state_dict(),total_time=self.total_time,
            current=None if self.current is None else self.current.snapshot(),
            history=dict(observations=self.history.observations, adaptive=self.history.adaptive,
                         episode_ids=self.history.episode_ids, timestamp=self.history.timestamp),
            python_rng=random.getstate(), numpy_rng=checkpoint.portable_numpy_rng(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
            resolved_configuration=deepcopy(getattr(self.env,'resolved_config',None)),training_state=state)
        if not exact:
            for key in ('history','current','episode_returns','episode_lengths','episode_diagnostics'):
                data.pop(key) # Fresh PhysX never consumes episode-local learning buffers.
            if data['curriculum'] is not None:
                noise=data['curriculum'].get('noise')
                if noise is not None: data['curriculum']['noise']={'rng':noise['rng']}
        atomic_save(data,path,source=getattr(self,'_checkpoint_source',None))

    def load(self, path, *, resume_mode='fresh', operation='resume', learning_rate=None,
             allow_legacy=False, transition_phase=None, target_stage=None, stage_local_initial=0.):
        """Trusted local checkpoints only. Fresh physics resets history, not learning progress."""
        self.alg.require_boundary()
        if resume_mode not in ('fresh', 'exact'): raise ValueError('Expected fresh or exact resume')
        data = torch.load(path, map_location=self.device, weights_only=False)
        if self.log_dir is not None and self.log_dir.resolve()==Path(path).resolve().parent:
            raise ValueError('Source run directory is protected')
        if transition_phase not in (None,'joint_adaptation'): raise ValueError('Only explicit forward phase transitions are supported')
        if target_stage is not None and operation!='stage_transfer': raise ValueError('Target stage requires stage_transfer')
        if not math.isfinite(stage_local_initial) or not 0<=stage_local_initial<=1: raise ValueError('Invalid stage-local severity')
        state=None; unavailable=[]
        # Preserve the method-specific preflight/error contract before the shared envelope.
        if operation=='resume':
            self.alg.validate_state_dict(data['algorithm'])
            physical=self.env.physical_contract() if hasattr(self.env,'physical_contract') else None
            if data.get('physical_contract')!=physical: raise ValueError('Incompatible MULE physical contract')
        if checkpoint.KEY in data:
            saved=data[checkpoint.KEY]
            if (saved['next_iteration']!=data['algorithm']['iteration'] or saved['phase']!=data['algorithm']['phase']
                    or saved.get('extra',{}).get('introduction')!=data['algorithm'].get('introduction')):
                raise ValueError('Inconsistent checkpoint iteration/phase')
            state=checkpoint.validate(self,data,operation,learning_rate=learning_rate)
        elif not allow_legacy:
            raise ValueError('Legacy MULE checkpoint: explicit allow_legacy required; reward contracts must still match')
        else:
            if operation!='resume' or learning_rate is not None: raise ValueError('Legacy checkpoints support explicit same-contract resume only')
            unavailable=checkpoint.warn_legacy()
        if operation in ('weights_only','stage_transfer'):
            if resume_mode!='fresh': raise ValueError('Transfer/weights-only require fresh physics')
            if operation=='weights_only':
                phase=self.alg.model.phase; alpha=self.alg.model.adaptive_alpha
                self.alg.model.load_state_dict(state['models']['model'],strict=True)
                self.alg.model.set_phase(phase)
                self.alg.model.adaptive_alpha=alpha
            else:
                if not target_stage: raise ValueError('Stage transfer requires explicit target_stage')
                checkpoint.restore_learning(self,state,learning_rate=learning_rate)
                self.env.import_training_progress(checkpoint.clear_gate_evidence(state['transferable_progress']),transfer=True)
                self.training_stage=dict(name=target_stage,origin_iteration=self.alg.iteration,local_progress=stage_local_initial)
                self.env.initialize_transferred_payload(deepcopy(self.training_stage))
                checkpoint.restore_rng(self,state['rng'],transfer=True)
            self._fresh_environment()
            if transition_phase: self.transition_to_joint_adaptation()
            self._checkpoint_source=str(Path(path).resolve())
            return checkpoint.archive_report(self,path,state,operation,learning_rate)
        if data.get('version') != 3 or data.get('environment_contract') != asdict(self.env.cfg):
            raise ValueError('Incompatible MULE runner/environment contract')
        physical=self.env.physical_contract() if hasattr(self.env,'physical_contract') else None
        if data.get('physical_contract')!=physical: raise ValueError('Incompatible MULE physical contract')
        self.alg.validate_state_dict(data['algorithm'])
        self.episode_diagnostics.validate_state_dict(data.get('episode_diagnostics'))
        exact = resume_mode == 'exact'
        if exact:
            if data['device'] != str(self.device): raise ValueError('Exact resume requires the same device')
            if not data['exact_environment'] or not getattr(self.env, 'supports_exact_resume', False):
                raise ValueError('Exact continuation requires a fully restorable environment')
            self.env.validate_state_dict(data['environment_state'])
            self._validate_observation(data['current'])
        if exact:
            for key in ('observations', 'adaptive', 'episode_ids'):
                x, expected = data['history'][key], getattr(self.history, key)
                if x.shape != expected.shape or x.dtype != expected.dtype: raise ValueError('Incompatible saved history')
            if not isinstance(data['history']['timestamp'], int): raise ValueError('Invalid history timestamp')
            if data['history']['timestamp'] >= data['current'].timestamp:
                raise ValueError('Saved current observation was already consumed into history')
            for key in ('episode_returns', 'episode_lengths'):
                if data[key].shape != getattr(self, key).shape: raise ValueError('Invalid saved episode state')
        if any(not isinstance(data[k], int) or data[k] < 0 for k in ('interactions', 'control_steps')):
            raise ValueError('Invalid interaction counters')
        if data['curriculum'] is not None:
            if not all(hasattr(self.env, k) for k in ('validate_curriculum_state_dict', 'load_curriculum_state_dict')):
                raise ValueError('Adapter cannot validate/restore curriculum state')
            self.env.validate_curriculum_state_dict(data['curriculum'])
            if (hasattr(self.env,'set_adaptive_introduction')
                    and data['curriculum'].get('introduction')!=data['algorithm']['introduction']):
                raise ValueError('Conflicting environment/algorithm introduction state')
        # Validate RNG states on private generators, before any live mutation.
        random.Random().setstate(data['python_rng'])
        np.random.RandomState().set_state(data['numpy_rng'])
        torch.Generator().set_state(data['torch_rng'].cpu())
        cuda_restore=training_cuda_rng(data,self.device,exact=exact)
        for i,cuda_state in cuda_restore: torch.Generator(device=f'cuda:{i}').set_state(cuda_state.cpu())
        if state is not None: checkpoint.restore_learning(self,state,learning_rate=learning_rate)
        else: self.alg.load_state_dict(data['algorithm'])
        if data['curriculum'] is not None: self.env.load_curriculum_state_dict(data['curriculum'])
        self.interactions, self.control_steps = data['interactions'], data['control_steps']
        self.total_time=float(data.get('total_time',0.))
        if exact:
            self.env.load_state_dict(data['environment_state'])
            self.current = data['current'].snapshot()
            for key in ('observations', 'adaptive', 'episode_ids'): getattr(self.history, key).copy_(data['history'][key])
            self.history.timestamp = data['history']['timestamp']
            self.episode_returns.copy_(data['episode_returns']); self.episode_lengths.copy_(data['episode_lengths'])
            self.episode_diagnostics.load_state_dict(data.get('episode_diagnostics'))
        random.setstate(data['python_rng']); np.random.set_state(data['numpy_rng'])
        torch.set_rng_state(data['torch_rng'].cpu())
        for i,cuda_state in cuda_restore: torch.cuda.set_rng_state(cuda_state.cpu(),i)
        self.resume_report=dict(mode=resume_mode,source_device=data['device'],target_device=str(self.device),
            cuda_rng_restored_indices=[i for i,_ in cuda_restore],
            portability='Fresh physics; training-GPU RNG mapped only. Different device types/architectures are not bitwise equivalent.' if not exact else 'Exact validated environment/device restoration')
        if not exact: self._fresh_environment()
        if transition_phase: self.transition_to_joint_adaptation()
        self._checkpoint_source=str(Path(path).resolve())
        checkpoint.archive_report(self,path,state,operation,learning_rate,unavailable=unavailable,exact=exact)
        return self.resume_report
