"""Standalone BR learning core, using legacy PPO algebra and TS-style two passes.

No environment, curriculum stage, QP, PCGrad or simulator initialization is owned here.
Collection snapshots t inputs before env.step; labels never come from the next/reset state.
"""
from dataclasses import replace
from copy import deepcopy
from rsl_rl.br_training.network_contracts import finite
from rsl_rl.br_training.policy_updates import gaussian_kl, bounded_lr, set_group_lr
import math
import torch
from torch import nn

from .ppo import PPO
from rsl_rl.beyond_robustness_config import PHASES
from rsl_rl.utils.adaptive_entropy import performance_gap_entropy
from rsl_rl.modules.hard_pact_action_std import clip_action_std
from rsl_rl.storage.rollout_storage_beyond_robustness import (
    ProprioceptionHistory, RolloutStorageBeyondRobustness,
)


class PPOBeyondRobustness(PPO):
    checkpoint_version = 3

    def __init__(self, actor_critic, config=None, device="cpu"):
        self.config = config or actor_critic.config
        if self.config != actor_critic.config:
            raise ValueError("Model and algorithm must use the same resolved BR config")
        cfg = self.config
        names = ("num_learning_epochs", "num_mini_batches", "clip_param", "gamma", "lam",
                 "value_loss_coef", "entropy_coef", "learning_rate", "max_grad_norm",
                 "use_clipped_value_loss", "schedule", "desired_kl")
        super().__init__(actor_critic, device=device, **{key: getattr(cfg, key) for key in names})
        roles=dict(actor=list(actor_critic.actor.parameters()),std=[actor_critic.std],
            privileged_encoder=list(actor_critic.privileged_encoder.parameters()),
            history_encoder=list(actor_critic.history_encoder.parameters()))
        self.optimizer=torch.optim.Adam([dict(params=params,name=name,
            lr_multiplier=cfg.std_lr_multiplier if name=='std' else cfg.encoder_lr_multiplier if 'encoder' in name else 1.)
            for name,params in roles.items()],lr=cfg.learning_rate)
        self.policy_parameters=[p for params in roles.values() for p in params]
        self.critic_parameters=list(actor_critic.critic.parameters())
        self.rl_parameters=self.policy_parameters+self.critic_parameters
        self.critic_optimizer=torch.optim.Adam([dict(params=self.critic_parameters,name='critic')],lr=cfg.critic_learning_rate)
        self.set_policy_lr(cfg.learning_rate)
        self.completed_student_updates=0
        self.phase_updates=0
        self.failed=False
        self.history_optimizer = torch.optim.Adam(actor_critic.history_encoder.parameters(),
                                                  lr=cfg.auxiliary_learning_rate)
        self.load_optimizer = torch.optim.Adam(actor_critic.load_estimator.parameters(),
                                               lr=cfg.auxiliary_learning_rate)
        self.training_phase = cfg.training_phase
        self.iteration = 0
        self.pending = None
        self.returns_ready = False
        self.init_storage(cfg.num_envs, cfg.num_steps_per_env)

    def init_storage(self, num_envs, num_transitions_per_env):
        self.storage = RolloutStorageBeyondRobustness(num_envs, num_transitions_per_env,
                                                     self.config.history_length, self.device, self.config.input_schema)
        self.history = ProprioceptionHistory(num_envs, self.config.history_length, self.device,
                                            self.config.input_schema.observation_dim)
        self.reset_pending = torch.ones(num_envs, device=self.device, dtype=torch.bool)

    def set_training_phase(self, phase):
        if phase not in PHASES:
            raise ValueError(f"training_phase must be one of {PHASES}")
        if self.pending is not None or self.storage.step:
            raise RuntimeError("Switch learning phase only between completed rollout/update iterations")
        self.actor_critic.zero_grad(set_to_none=True)
        if self.training_phase!=phase: self.phase_updates=0
        self.training_phase = phase

    def test_mode(self):
        self.actor_critic.eval()

    def apply_phase_schedule(self):
        """Call only at completed iteration boundaries, before the next rollout."""
        start = self.config.student_reinforcement_start_iteration
        if start is not None and self.iteration >= start and self.training_phase == "teacher_student":
            self.set_training_phase("student_reinforcement")

    @torch.no_grad()
    def clear_history(self):
        if self.pending is not None or self.storage.step:
            raise RuntimeError("Clear history only between complete iterations")
        self.history.frames.zero_()
        self.history.valid.zero_()
        self.reset_pending.fill_(True)
        self.returns_ready = False

    def update_adaptive_entropy_coef(self, performance_metrics):
        """Missing/nonfinite evidence holds the current value; no curriculum coupling."""
        keys = ("lin_vel_tracking", "ang_vel_tracking", "terrain_level")
        if not self.config.use_adaptive_entropy or not all(
                key in performance_metrics and math.isfinite(performance_metrics[key]) for key in keys):
            return False
        cfg = self.config
        self.entropy_coef = performance_gap_entropy(performance_metrics, cfg.adaptive_ent_bounds,
            (cfg.adaptive_ent_lin_threshold, cfg.adaptive_ent_ang_threshold, cfg.adaptive_ent_ter_threshold),
            cfg.adaptive_ent_softmax_temp)
        return True

    @torch.no_grad()
    def act(self, observations, state, parameters, load_labels, *, reset_mask=None):
        if self.pending is not None:
            raise RuntimeError("process_env_step must follow each act")
        if self.storage.step == self.storage.num_transitions_per_env:
            raise RuntimeError("Update full rollout before collecting more actions")
        n = self.storage.num_envs
        for name, value in dict(observations=observations, state=state, parameters=parameters,
                                load_labels=load_labels).items():
            self.config.input_schema.validate(name, value, n, self.history.frames.device)
            finite(value,name,self.iteration)
        reset = self.reset_pending if reset_mask is None else self.reset_pending | reset_mask.bool()
        history = self.history.append(observations, reset)
        # Own inputs NOW: simulator tensors and history mutate in place before process_env_step.
        batch = {name: value.detach().clone() for name, value in dict(
            observations=observations, history=history, state=state,
            parameters=parameters, load_labels=load_labels).items()}
        batch["history_valid"]=self.history.valid.clone()
        dist, values = self.actor_critic.evaluate_batch(batch, self.training_phase)
        actions = dist.sample()
        batch.update(actions=actions.clone(), values=values, log_prob=dist.log_prob(actions).sum(-1, keepdim=True),
                     mu=dist.mean, sigma=dist.stddev.clone())
        for name,value in batch.items(): finite(value,"pre-action "+name,self.iteration)
        self.pending = batch
        self.reset_pending.zero_()
        return actions

    @torch.no_grad()
    def process_env_step(self, rewards, dones, *, timeouts=None, terminal_values=None, supervision_valid=None):
        """Timeout values MUST be V(s_terminal), evaluated before automatic reset.

        Terminal-value evaluation uses the active phase and terminal episode history.
        A timeout is still a done for GAE/history. Genuine terminations are not bootstrapped.
        Pre-action supervision remains valid on a transition that subsequently terminates.
        """
        if self.pending is None:
            raise RuntimeError("act must precede process_env_step")
        dones = dones.reshape(-1).bool()
        timeouts = torch.zeros_like(dones) if timeouts is None else timeouts.reshape(-1).bool()
        if (timeouts & ~dones).any():
            raise ValueError("Every timeout must also mark done")
        finite(rewards,"reward",self.iteration)
        rewards = rewards.reshape(-1).clone()
        if timeouts.any():
            if terminal_values is None:
                raise ValueError("Timeout bootstrap requires pre-reset terminal_values, never reset values")
            terminal = terminal_values.reshape(-1)[timeouts]
            if not torch.isfinite(terminal).all():
                raise ValueError("Nonfinite timeout terminal values")
            rewards[timeouts] += self.gamma * terminal
        valid = torch.ones_like(dones) if supervision_valid is None else supervision_valid.reshape(-1).bool()
        self.storage.add(self.pending, rewards, dones, timeouts, valid)
        self.pending = None
        self.reset_pending.copy_(dones)

    @torch.no_grad()
    def bootstrap_values(self, observations, state, parameters, load_labels, *, env_ids=None):
        """Value at the next observation without changing history or sampling actions.

        For timeouts call BEFORE process_env_step, with pre-reset terminal inputs;
        pass its output as terminal_values. After process_env_step this instead
        respects its pending-reset mask (appropriate for rollout-end bootstrapping).
        """
        for name,value in dict(observations=observations,state=state,parameters=parameters,load_labels=load_labels).items():
            finite(value,'bootstrap/'+name,self.iteration)
        reset = self.reset_pending if env_ids is None else self.reset_pending[env_ids]
        history = self.history.preview(observations, reset, env_ids).flatten(1)
        z = self.actor_critic.latent(history, self.training_phase, state, parameters,self.history.preview_valid(reset,env_ids))
        return self.actor_critic.evaluate(state, parameters, load_labels, z)

    @torch.no_grad()
    def compute_returns(self, observations, state, parameters, load_labels):
        if self.pending is not None:
            raise RuntimeError("process_env_step must complete before compute_returns")
        values = self.bootstrap_values(observations, state, parameters, load_labels)
        self.storage.compute_returns(values, self.gamma, self.lam)
        self.returns_ready = True

    def set_policy_lr(self,lr):
        if not self.config.policy_lr_min<=lr<=self.config.policy_lr_max:
            raise ValueError('Policy learning rate outside BR bounds')
        self.learning_rate=lr
        set_group_lr(self.optimizer,lr,{'actor','std','privileged_encoder','history_encoder'})

    def _losses(self,batch,policy=True):
        dist,value=self.actor_critic.evaluate_batch(batch,self.training_phase)
        kl=gaussian_kl(batch['mu'],batch['sigma'],dist.mean,dist.stddev).mean()
        value_loss=self._compute_value_function_loss(value,batch['returns'],batch['values'])
        finite(value_loss,'critic loss',self.iteration)
        metrics={'value':value_loss.detach(),'kl':kl.detach()}
        if not policy or kl.detach()>self.config.policy_kl_stop:
            return None,self.value_loss_coef*value_loss,metrics
        # KL checked before exponentiating a potentially overflowing log ratio.
        log_ratio=dist.log_prob(batch['actions']).sum(-1)-batch['log_prob'].squeeze(-1)
        ratio=finite(log_ratio.exp(),'importance ratio',self.iteration)
        surrogate=self._compute_surrogate_loss(ratio,batch['advantages'])
        policy_loss=surrogate-self.entropy_coef*dist.entropy().sum(-1).mean()
        finite(policy_loss,'policy loss',self.iteration)
        metrics.update(surrogate=surrogate.detach(),ratio=ratio.mean().detach(),
            clip_fraction=((ratio-1).abs()>self.clip_param).float().mean().detach())
        return policy_loss,self.value_loss_coef*value_loss,metrics

    def ppo_loss(self,batch,*,adjust_learning_rate=False):
        policy,critic,metrics=self._losses(batch)
        if adjust_learning_rate and self.schedule=='adaptive' and self.desired_kl is not None:
            self.set_policy_lr(bounded_lr(self.learning_rate,float(metrics['kl']),self.desired_kl,
                                         self.config.policy_lr_min,self.config.policy_lr_max))
        return critic if policy is None else policy+critic,metrics

    def _step(self,loss,optimizer,parameters,budget):
        parameters=list(parameters)
        finite(loss,'optimizer loss',self.iteration)
        loss.backward()
        for i,p in enumerate(parameters):
            if p.grad is not None: finite(p.grad,f'gradient/{i}',self.iteration)
        self.last_group_norms={}
        for group in optimizer.param_groups:
            grads=[p.grad.detach().double().norm().square() for p in group['params'] if p.grad is not None]
            self.last_group_norms[group.get('name','auxiliary')]=torch.stack(grads).sum().sqrt() if grads else loss.new_zeros(())
        norm=nn.utils.clip_grad_norm_(parameters,budget,error_if_nonfinite=True)
        optimizer.step()
        for i,p in enumerate(parameters): finite(p,f'parameter/{i}',self.iteration)
        return norm.detach()

    @torch.no_grad()
    def diagnostic(self,batch):
        dist,_=self.actor_critic.evaluate_batch(batch,self.training_phase)
        return gaussian_kl(batch['mu'],batch['sigma'],dist.mean,dist.stddev).mean()

    def auxiliary_losses(self, batch, *, return_metrics=False):
        valid = batch["valid"]
        # Filter BEFORE arithmetic; empty batches must not step Adam's existing momentum.
        if not valid.any():
            return (None, None, {}) if return_metrics else (None, None)
        h = batch["history"][valid].detach()
        target = batch["load_labels"][valid].detach()
        weights = target.new_tensor((3., 3., 3., 1., 1., 1., 10.))
        mask=batch["history_valid"][valid]
        error = self.actor_critic.estimate_load(h,mask) - target
        load_loss = (error * weights).square().sum(-1).mean()
        matching = None
        if self.training_phase == "teacher_student":
            with torch.no_grad():
                z = self.actor_critic.teacher_latent(batch["state"][valid], batch["parameters"][valid])
            matching = (self.actor_critic.history_encoder(self.actor_critic.transform.history(h,mask)) - z).square().sum(-1).mean()
        if return_metrics:
            # Raw physical-unit component errors; reuse the supervised forward before its step.
            error = error.detach()
            metrics = {"load_mae": error.abs().mean(0), "load_mse": error.square().mean(0)}
            return matching, load_loss, metrics
        return matching, load_loss

    def update(self):
        if self.failed: raise RuntimeError('BR update previously failed; reload the last valid checkpoint')
        try: return self._update_impl()
        except Exception:
            self.failed=True
            raise

    def _update_impl(self):
        if not self.returns_ready or self.pending is not None:
            raise RuntimeError("Complete rollout and compute_returns before update")
        totals, counts = {}, {}
        def record(key, value, count):
            totals[key] = totals.get(key, 0.) + value.detach() * count
            counts[key] = counts.get(key, 0) + count
        # Fixed bounded subset selected once; same rows before/after auxiliaries.
        fixed=self.storage.diagnostic_batch(self.config.diagnostic_samples)
        stopped=False; completed=skipped=critic_steps=0
        for batch in self.storage.batches(self.num_mini_batches, self.num_learning_epochs):
            self.actor_critic.zero_grad(set_to_none=True)
            policy,critic,metrics=self._losses(batch,policy=not stopped)
            if self.schedule=='adaptive' and self.desired_kl is not None and not stopped and completed>0:
                self.set_policy_lr(bounded_lr(self.learning_rate,float(metrics['kl']),self.desired_kl,
                                             self.config.policy_lr_min,self.config.policy_lr_max))
            if policy is None: stopped=True; skipped+=1
            else:
                norm=self._step(policy,self.optimizer,self.policy_parameters,self.config.policy_max_grad_norm)
                record('policy_grad_norm',norm,1);completed+=1
                for name,norm in self.last_group_norms.items(): record('grad_norm/'+name,norm,1)
                clip_action_std(self.actor_critic)
            # Detached latent makes the critic graph disjoint from the policy graph.
            norm=self._step(critic,self.critic_optimizer,self.critic_parameters,self.config.critic_max_grad_norm)
            record('critic_grad_norm',norm,1);critic_steps+=1
            for key,value in metrics.items(): record(key,value,1)
        final_ppo=self.diagnostic(fixed)
        # Complete all PPO epochs before changing load estimates (same as concurrent TS).
        # PPO ratios in this update therefore never see auxiliary-mutated estimates.
        for batch in self.storage.batches(self.num_mini_batches, self.config.auxiliary_epochs):
            self.actor_critic.zero_grad(set_to_none=True)
            matching, load, load_metrics = self.auxiliary_losses(batch, return_metrics=True)
            count = batch["valid"].sum()
            if matching is not None:
                self._step(matching,self.history_optimizer,self.actor_critic.history_encoder.parameters(),self.max_grad_norm)
                record("latent_matching", matching, count)
            if load is not None:
                self._step(load,self.load_optimizer,self.actor_critic.load_estimator.parameters(),self.max_grad_norm)
                record("load_estimation", load, count)
                for key, value in load_metrics.items():
                    record(key, value, count)
        final_aux=self.diagnostic(fixed)
        with torch.no_grad():
            teacher=self.actor_critic.distribution(fixed['observations'],fixed['history'],'teacher_student',
                fixed['state'],fixed['parameters'],history_valid=fixed['history_valid']).mean
            student=self.actor_critic.act_inference(fixed['observations'],fixed['history'],fixed['history_valid'])
            disagreement=(teacher-student).square().mean().sqrt().item()
        self.phase_updates+=1
        self.completed_student_updates+=int(self.training_phase=='student_reinforcement')
        self.storage.clear()
        self.returns_ready = False
        self.iteration += 1
        result = {key: (value / counts[key]).item() for key, value in totals.items() if not key.startswith("load_m")}
        components = ("com_x_m", "com_y_m", "com_z_m", "velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s", "mass_kg")
        for metric in ("load_mae", "load_mse"):
            values = totals[metric] / counts[metric] if metric in totals else torch.full((7,), float("nan"))
            if metric == "load_mse": values = values.sqrt()
            for name, value in zip(components, values.tolist()):
                result[f"{metric.replace('mse', 'rmse')}/{name}"] = value
        for key in ("latent_matching", "load_estimation"):
            result.setdefault(key, 0.)
        result.update(policy_updates=completed,policy_updates_skipped=skipped,critic_updates=critic_steps,
            policy_stopped_kl=float(stopped),final_kl_ppo=float(final_ppo),final_kl_aux=float(final_aux),
            teacher_student_action_rmse=disagreement)
        for opt in (self.optimizer,self.critic_optimizer):
            for group in opt.param_groups: result['lr/'+group['name']]=group['lr']
        result['lr/load_estimator']=self.load_optimizer.param_groups[0]['lr']
        result['lr/history_matching']=self.history_optimizer.param_groups[0]['lr']
        return result

    def checkpoint_state(self):
        if self.failed: raise RuntimeError("Cannot checkpoint a failed BR update; use the previous valid checkpoint")
        if self.pending is not None or self.storage.step:
            raise RuntimeError("Checkpoint only at completed update boundaries")
        for name,p in self.actor_critic.state_dict().items(): finite(p,"checkpoint/"+name,self.iteration)
        return dict(schema_version=self.checkpoint_version, config=self.config.resolved(),
                    input_contract=self.actor_critic.input_contract(),
                    training_phase=self.training_phase, iteration=self.iteration,
                    model_state_dict=self.actor_critic.state_dict(),
                    critic_optimizer=self.critic_optimizer.state_dict(),
                    phase_updates=self.phase_updates,completed_student_updates=self.completed_student_updates,
                    optimizer=self.optimizer.state_dict(), history_optimizer=self.history_optimizer.state_dict(),
                    load_optimizer=self.load_optimizer.state_dict(), learning_rate=self.learning_rate,
                    entropy_coef=self.entropy_coef,
                    history_valid=self.history.valid.clone(),history=self.history.frames.clone(), reset_pending=self.reset_pending.clone(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(self.device) if torch.device(self.device).type == "cuda" else None)

    def save(self, path):
        torch.save(self.checkpoint_state(), path)

    def load(self, path, *, restore_rng=True, restore_history=True):
        data = torch.load(path, map_location=self.device, weights_only=False)
        return self.load_checkpoint_state(data, restore_rng=restore_rng, restore_history=restore_history)

    def validate_checkpoint_state(self, data):
        if self.pending is not None or self.storage.step:
            raise RuntimeError("Load only at update boundaries")
        if data.get("schema_version") != self.checkpoint_version:
            raise ValueError("Incompatible BR checkpoint schema: legacy raw-input/flat-optimizer weights require an explicit tested converter; start a fresh BR run")
        for key in ('iteration','phase_updates','completed_student_updates'):
            if not isinstance(data.get(key),int) or data[key]<0:
                raise ValueError('Invalid/missing BR phase counter: '+key)
        if data['completed_student_updates']>data['iteration'] or data['phase_updates']>data['iteration']:
            raise ValueError('BR phase counters exceed completed updates')
        if data.get('history_valid') is None or data['history_valid'].shape!=self.history.valid.shape or data['history_valid'].dtype!=torch.bool:
            raise ValueError('Incompatible BR history validity mask')
        if data.get("input_contract") != self.actor_critic.input_contract():
            raise ValueError("Incompatible BR input/history/latent/action contract")
        config = type(self.config)(**data["config"])
        if replace(config, training_phase=self.config.training_phase,
                   max_iterations=self.config.max_iterations,save_interval=self.config.save_interval) != self.config:
            raise ValueError("BR resolved config mismatch; reconstruct model/algorithm with checkpoint config")
        if data['training_phase'] not in ('teacher_student','student_reinforcement'):
            raise ValueError('Invalid saved BR phase')
        own=self.actor_critic.state_dict(); saved=data['model_state_dict']
        if own.keys()!=saved.keys() or any(own[k].shape!=saved[k].shape for k in own):
            raise ValueError('Incompatible BR model weights')

        for name,tensor in saved.items():
            finite(tensor,'checkpoint/'+name)
            if name.startswith('transform.') and not torch.equal(tensor,own[name]):
                raise ValueError('Incompatible BR fixed input transform buffers')
        for name in ('optimizer','critic_optimizer','history_optimizer','load_optimizer'):
            current=getattr(self,name).state_dict(); old=data.get(name)
            if old is None or len(current['param_groups'])!=len(old['param_groups']):
                raise ValueError('Incompatible BR optimizer layout: '+name)
            for a,b in zip(current['param_groups'],old['param_groups']):
                if a.get('name')!=b.get('name') or len(a['params'])!=len(b['params']):
                    raise ValueError('Incompatible BR optimizer group ownership: '+name)
            parameters=[p for group in getattr(self,name).param_groups for p in group['params']]
            saved_ids=[i for group in old['param_groups'] for i in group['params']]
            if any(not math.isfinite(group['lr']) or group['lr']<0 for group in old['param_groups']):
                raise ValueError('Invalid saved optimizer LR')
            for group in old['param_groups']:
                expected=(data['learning_rate']*group.get('lr_multiplier',1.) if name=='optimizer'
                          else self.config.critic_learning_rate if name=='critic_optimizer'
                          else self.config.auxiliary_learning_rate)
                if not math.isclose(group['lr'],expected,rel_tol=1e-12):
                    raise ValueError('Inconsistent BR optimizer learning-rate contract: '+name)
            for parameter,identifier in zip(parameters,saved_ids):
                for key,value in old['state'].get(identifier,{}).items():
                    if key in ('exp_avg','exp_avg_sq') and value.shape!=parameter.shape:
                        raise ValueError('Incompatible BR optimizer moment shape')
            for state in old['state'].values():
                for k,v in state.items():
                    if torch.is_tensor(v): finite(v,'checkpoint optimizer/'+k)

    def load_checkpoint_state(self, data, *, restore_rng=True, restore_history=True):
        self.validate_checkpoint_state(data)
        self.set_training_phase(data["training_phase"])
        self.actor_critic.load_state_dict(data["model_state_dict"], strict=True)
        for name in ("optimizer", "critic_optimizer", "history_optimizer", "load_optimizer"):
            getattr(self, name).load_state_dict(data[name])
        self.phase_updates=data["phase_updates"]; self.completed_student_updates=data["completed_student_updates"]
        self.iteration, self.learning_rate = data["iteration"], data["learning_rate"]
        self.entropy_coef = data["entropy_coef"]
        if restore_history:
            self.history.frames.copy_(data["history"])
            self.history.valid.copy_(data["history_valid"])
            self.reset_pending.copy_(data["reset_pending"])
        else:
            self.clear_history()
        if restore_rng:
            torch.set_rng_state(data["torch_rng"].cpu())
            if data["cuda_rng"] is not None and torch.device(self.device).type == "cuda":
                torch.cuda.set_rng_state(data["cuda_rng"].cpu(), self.device)
        # Caller must also restore simulator state, or mark all reset on the next act.
        self.failed=False
        return self.iteration
