"""Fixed HardPACT force normalization and deployment contract."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import warnings
from rsl_rl.modules.hard_pact_physics import GRFSwingConfig

FOOT_ORDER = ("FR", "FL", "RR", "RL")
WRENCH_ORDER = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
# Preserve the legacy critic ordering and height-observation scaling. Only
# duplicate GRFs (61:73) belong exclusively to their dedicated decoder;
# the terrain height patch (145:288) is reconstructed here again.
RECONSTRUCTION_INDICES = tuple(range(61)) + tuple(range(73, 288))
RECONSTRUCTION_DIM = len(RECONSTRUCTION_INDICES)


def qp_update_contract(mode, decimation, warmup_iterations=0, qp_config=None,
                       clip_torque_rate_without_qp=False):
    """Execution metadata using the same schedule and projection as rollout."""
    from rsl_rl.algorithms.hard_pact_qp import qp_substep_anchors
    from dataclasses import asdict
    from rsl_rl.algorithms.hard_pact_qp import HardPACTQPConfig
    settings = qp_config or HardPACTQPConfig()

    qp_substep_anchors(mode,decimation)
    result = {
        "mode": mode, "formulation": "masked_torque_force_24",
        "variable_ordering": ["total_actuator_torque_12", "FR_FL_RR_RL_world_XYZ_tilde_force_12"],
        "physical_force": "f=D_m*tilde_f; detached stance inside dynamics, joint rows and soft contact objective; returned forces are physical f",
        "matrix_shape": "24 variables; 68 canonical inequalities, zero equalities; cuPIQP native torque bounds plus 44 general inequalities (24 joint,20 friction)",
        "swing_rows": "friction rows 0<=1, not equality padding; positive force tracking curvature retained",
        "solver_and_objective_settings": dict(asdict(settings),qp_update_mode=mode),
        "external_wrench_enabled": settings.use_external_wrench,
        "wrench_omission_boundary": "HardPACTDifferentiableQP.solve: zero only QP-model W; preserve supervised and FF-support W",
        "velocity_tracking": {
            "version": 3, "command_order": ["body_vx_m_s", "body_vy_m_s", "body_omega_z_rad_s"],
            "prediction": "y_next=y_body+H_inner*qdd_canonical[0,1,5]; None uses physics_dt; body transport bias cancels",
            "inner_objective_horizon_s": settings.qp_velocity_objective_horizon_s,
            "command_source": "physical commands at sampled solve, after heading-to-yaw-rate conversion",
            "replay_required_when_enabled": ["velocity_command", "base_linear_velocity_world", "base_angular_velocity_world", "base_quaternion"],
            "semantics": "soft inner primary/recovery constant-derivative extrapolation; constraints always use physics dt; not a multi-step rollout or execution guarantee",
            "outer_loss_horizon_s": settings.qp_velocity_loss_horizon_s,
            "outer_prediction": "body [vx,vy,wz] + H*qdd[0,1,5]; H=None uses captured physics dt; constant-derivative extrapolation, not multi-step rollout; actor-only loss, independent weights",
        },
        "stance_threshold": settings.contact_threshold,
        "torso_stability": {
            "height_input_helper":"rsl_rl.modules.hard_pact_physics.estimated_qp_height_inputs",
            "height_units":"m, terrain-patch-relative; explicit[11]",
            "velocity":"explicit[:3]/height_velocity_obs_scale rotated body-to-world with xyzw quaternion",
            "world_vertical_acceleration":"base_jacobian[2] @ qdd + cross(omega_world, estimated_velocity_world)[2]",
            "height_desired_acceleration":"height_kp*(height_target-estimated_height)-height_kd*estimated_velocity_world_z",
            "terrain_reference":"fixed per solve; world-vertical damping approximates relative-height damping on changing terrain",
            "gradients":"height/velocity state detached; supervised estimator training only; existing QP actor/force/wrench paths retained",
            "curriculum":"attitude and height share existing objective progress/gate; configured component weights are authoritative final targets",
            "legacy_checkpoints":"11-D cannot load silently into 12-D; use matched height-aware HardPACTPos pretraining or explicit conversion",
        },
        "stance_selection": "detached probability >= threshold; optimized swing force exactly zero",
        "joint_position_beta": settings.position_integration_coefficient,
        "training_warmup_iterations": warmup_iterations,
        "physics_substep_anchors": [0,1,2,3],
        "problems_per_environment_interval": {"every_substep":4, "random_one_substep":1, "first_plus_random_substep":2, "mixed_substeps":2.7, "curriculum_substeps":None}[mode],
        "execution_selection": ("iteration-frozen curriculum probabilities for 2/3/4 solves; largest-remainder groups randomly reassigned each interval; always k=0; default two solves without restored schedule; deployment every_substep remains explicit"
                                if mode=="curriculum_substeps" else
                                "randomly reassigned floor(.5*N)/floor(.3*N)/remaining groups: k=0 plus 1/2/3 distinct uniform later substeps; mean approximately 2.7 solves; shared_later ignored"
                                if mode=="mixed_substeps" else
                                "all rows at k=0 plus balanced uniform K in {1,2,3}; compact K=k later"
                                if mode=="first_plus_random_substep" else
                                "all rows" if mode=="every_substep" else "preselected balanced uniform K per environment; compact K=k at each substep"),
        "prediction_horizon": "one physics/PD timestep",
        "prediction_rate": "GRF/wrench/contact/latent/explicit evaluated before first physics substep in both modes; no neural forward during substepping; refresh yaw-to-world at each solve",
        "selection_helper": "rsl_rl.algorithms.hard_pact_qp.qp_substep_mask",
        "shared_later_substep": settings.qp_shared_later_substep,
        "later_selection_semantics": "first_plus_random: shared uniform later k when enabled, otherwise balanced per-environment k; independent per-env fair replay coin; two solves per env either way; no held corrections",
        "grf_conditioning": "detached previous executed torque plus bounded k=0 nominal PD/feedforward torque from delay-selected command; store both interval snapshots and reuse unchanged during replay",
        "nominal_torque": "fresh bounded total PD/feedforward each substep, actuator effects exactly once",
        "unsolved_execution_helper": "rsl_rl.algorithms.hard_pact_qp.project_nominal_torque",
        "clip_torque_rate_without_qp": bool(clip_torque_rate_without_qp),
        "unsolved_execution": "hard magnitude bounds; optional non-QP rate clipping independent of QP switch; no held correction; rejected-QP fallback rate clipped only when QP rate constraints enabled",
        "torque_rate_constraints_enabled": settings.torque_rate_constraint_weight>0,
        "torque_rate_constraint_weight_semantics": "zero removes QP rate bounds, rate slack and rate loss; positive enables hard rate bound, not continuous softening; recovery penalties independent",
        "previous_torque": "previous actually applied torque, zero on reset",
        "joint_contact_certification": "stage 0: hard QP; stage 1: soft-joint recovery, no hard joint certificate; stage 2/unsolved: actuator-only",
        "recovery_layout": {"variables":48 if settings.torque_rate_constraint_weight>0 else 36,
                            "canonical_inequalities":(116 if settings.torque_rate_constraint_weight>0 else 80)+24*settings.endpoint_torque_constraints,
                            "native_general_inequalities":(68 if settings.torque_rate_constraint_weight>0 else 44)+24*settings.endpoint_torque_constraints},
        "endpoint_torque": {"enabled": settings.endpoint_torque_constraints,
            "horizon": "physics dt; constant-acceleration joint prediction, not closed-loop integration",
            "formula": "tauH=tau0-K_eff*dt*v-(K_eff*beta*dt^2+D_eff*dt)*a_joint",
            "certification": "hard in primary/recovery candidates; not guaranteed for partial blends or fallback"},
        "execution_feedforward": "selected total torque minus current physical PD; divide by motor*feedforward gain once; zero gain uses explicit direct-torque fallback; replace every substep",
        "soft_joint_recovery": "[tau12, masked-force12, nonnegative joint-slack12(rad/s²), optional rate-slack12(Nm)]; rate slack/rows/costs exist only when QP rate enabled; absolute torque/friction/swing-zero stay hard; accepted commands bypass deterministic rate clipping; failed rows excluded from VJP",
        "ppo_anchor_selection": ("one uniform executed solve per row, independent of acceptance; rollout selection is a four-bit mask"
                                 if mode in ("mixed_substeps", "curriculum_substeps") else
                                 "independent fair coin: k=0 or selected later K; one record regardless of solver success"
                                 if mode=="first_plus_random_substep" else
                                 "one balanced uniform executed QP substep per environment in both modes"),
        "ppo_projection_loss_multiplier": 1,
        "frames": "world forces and world-aligned wrench about the existing base-Jacobian point; yaw-local head outputs rotated once",
        "limits": "canonical joint-specific magnitude/position/velocity limits from backend; no independent acceleration cap; joint envelope derived from position/velocity; rate and objective scales in solver_and_objective_settings",
    }
    if settings.execution_correction_clip_enabled:
        result['execution_correction_postprocessing']={
            'version':1,
            'units':'physical Nm in canonical FR/FL/RR/RL hip/thigh/calf order',
            'formula':'actuator_clamp(base + clamp(alpha*(candidate-base), -limits, limits)); accepted primary/recovery only',
            'placement':'after correction/extra strength, before feedforward reconstruction; no second motor/PD scaling',
            'certification':'modified execution does not inherit candidate joint/endpoint feasibility',
            'ppo':'captured anchor alpha and base-rate flag; current-policy baseline; ordinary clamp derivative; uncapped projection/slack losses',
            'legacy':'missing enabled flag means disabled'}
    return result


@dataclass(frozen=True)
class PhysicsGainSpec:
    grf_scale_n: tuple[float, ...]
    grf_clip_min_n: float
    grf_clip_max_n: float
    wrench_scale_n_nm: tuple[float, ...]
    wrench_qp_clip_n_nm: tuple[float, ...]


def calculate_physics_head_gains(cfg):
    """Validate and return the configured HardPACT force scales and bounds."""
    grf_scale_n = tuple(float(v) for v in cfg.sim.grf.prediction_scale_n) * 4
    if len(grf_scale_n) != 12 or any(value <= 0.0 for value in grf_scale_n):
        raise ValueError("HardPACT GRF prediction_scale_n must contain 3 positive values")
    grf_clip_min_n = float(cfg.sim.grf.clip_min_n)
    grf_clip_max_n = float(cfg.sim.grf.clip_max_n)
    if grf_clip_min_n > grf_clip_max_n:
        raise ValueError("HardPACT GRF clip_min_n must not exceed clip_max_n")
    grf_obs_scale = float(cfg.normalization.obs_scales.grf)
    wrench_obs_scale = float(cfg.normalization.obs_scales.base_wrench)
    if grf_obs_scale <= 0.0 or wrench_obs_scale <= 0.0:
        raise ValueError("force observation scales must be positive")

    deployment = cfg.deployment_physics
    configured_wrench_scale = tuple(float(v) for v in deployment.wrench_scale)
    configured_qp_clip = tuple(float(v) for v in deployment.wrench_qp_clip)
    if len(configured_wrench_scale) != 6 or any(
        value <= 0.0 for value in configured_wrench_scale
    ):
        raise ValueError("HardPACT wrench_scale must contain 6 positive values")
    if len(configured_qp_clip) != 6 or any(
        value <= 0.0 for value in configured_qp_clip
    ):
        raise ValueError("HardPACT wrench_qp_clip must contain 6 positive values")
    return PhysicsGainSpec(
        grf_scale_n=grf_scale_n,
        grf_clip_min_n=grf_clip_min_n,
        grf_clip_max_n=grf_clip_max_n,
        wrench_scale_n_nm=configured_wrench_scale,
        wrench_qp_clip_n_nm=configured_qp_clip,
    )


def _hidden_linear_widths(network):
    widths = [
        layer.out_features for layer in network if hasattr(layer, "out_features")
    ]
    return widths[:-1]


def build_deployment_contract(cfg, actor, gain_spec):
    """Build the human- and machine-readable frozen deployment contract."""
    grf_buffer = actor.physics_estimator.grf_scale_n.detach().cpu().tolist()
    wrench_buffer = actor.physics_estimator.wrench_scale.detach().cpu().tolist()
    latent_dim = actor.context_encoder.ce_out_mean.out_features
    explicit_dim = actor.explicit_estimator.network[-1].out_features
    swing_config = GRFSwingConfig.from_task(cfg)
    features = getattr(actor, 'hard_pact_features', None)
    contract = {
        "schema_version": 21,
        "physics_input_semantics": "previous_executed_and_initial_nominal_torque_v3",
        "height_label": {"version":2,"mode":getattr(cfg.deployment_physics,'height_label_mode','uniform'),
            "sigma_m":getattr(cfg.deployment_physics,'height_label_sigma_m',.20),
            "reward_termination":"unchanged uniform terrain-patch mean"},
        "rss_features": (vars(features) if features is not None and features.variant_id.startswith('rss_') else None),
        "policy_action_mode": "position" if actor.std.numel() == 12 else "coupled",
        "policy_action_dimension": actor.std.numel(),
        "position_only_execution": "12 sampled position actions; append 12 physical zero FF placeholders only for shared controller/history, never likelihood",
        "actuator_execution": {
            "clip_torque_rate_without_qp": bool(getattr(cfg.control,"clip_torque_rate_without_qp",False)),
            "torque_rate_limit_nm_s": float(getattr(cfg.control,"torque_rate_limit_nm_s",1000.0)),
            "rate_reference": "immediately previous executed total torque; physics timestep; reset rows zero",
            "accepted_qp": "absolute limits enforced; no deterministic rate clip after accepted recovery",
            "rejected_qp": "deterministic magnitude/rate fallback, no joint certificate",
        },
        "grf_swing_gating": {
            "enabled": swing_config.enabled,
            "contact_probability_threshold": swing_config.threshold,
            "consistency_loss_weight": swing_config.loss_weight,
            "consistency_force_scale_n": grf_buffer,
            "swing": "deployment only: contact_probability.detach() < threshold",
            "supervision_swing": "detached measured interval mask: no contact and zero conditioned GRF at every substep; valid transitions only",
            "qp_reference": "QP stance selection is mandatory and independent of this auxiliary switch; see qp_update.stance_threshold",
            "helper": "rsl_rl.algorithms.hard_pact_qp.HardPACTDifferentiableQP._build",
            "deployment_conversion": "physics_estimator.grf_to_physical(normalized_prediction), then yaw-to-world rotation; shared QP builder applies stance/reference gating exactly once",
            "ordering": list(FOOT_ORDER),
            "frame_units": "yaw-local Newtons before existing world rotation",
            "qp_decision_variables_and_constraints": "24-D torque/force variables; swing optimized XYZ force constrained to zero",
            "raw_supervised_predictions": "unchanged and ungated",
            "consistency_formula": "weight * sum_swing ||GRF_raw_N / grf_scale_N||^2 / max(swing_count, 1)",
            "consistency_target": "physical zero, independent of any normalization offset",
            "consistency_parameters": "GRF-exclusive decoder only; latent, explicit/contact and torque inputs detached",
            "metrics": "swing fraction of valid feet; raw norm mean over swing feet (N); removed norm mean over all valid feet (N); weighted consistency loss",
            "checkpoint": "v3 GRF input semantics; explicit v2 weights-only zero-column migration available",
        },
        "torque_convention": {
            "conversion_helper": "rsl_rl.modules.hard_pact_control.bounded_nominal_torque",
            "requested_components_helper": "rsl_rl.modules.hard_pact_control.requested_torque_components",
            "position_target": "absolute joint position; default pose included exactly once",
            "raw_requested": "unclipped delayed action converted to physical Nm before action clipping, saturation or QP correction; used by torque-limit/feedforward/feedback magnitude penalties",
            "bounded_nominal": "execution-clipped delayed action converted using PD gains, branch weights and motor strength exactly once, then actuator magnitude bounds",
            "non_qp_rate_limit": "none in the current Genesis/Isaac Lab PACT actuator paths",
            "final_executed": "after QP or analytic magnitude/rate projection and final actuator saturation; authoritative physics label and next torque-rate center",
            "rollout_physics_gradient": "detached actual interval-average executed torque; no actor/QP actuation gradient; GRF/wrench/encoder gradients retained",
            "projection_gradient": "certified-row torque correction plus soft stance acceleration; implicit gradients to learned torque/GRF/wrench and encoder, detached mechanics and stance; stopgrad ablation metric only",
            "supervised_grf_wrench_predictions": "raw decoder predictions, unchanged",
            "units": "Nm in canonical joint order",
        },
        "qp_objective": {
            "implementation": "rsl_rl.algorithms.hard_pact_qp.HardPACTDifferentiableQP._build",
            "terms": ["nominal_torque_tracking", "predicted_grf_tracking",
                      "stance_acceleration_soft_tracking", "yaw_local_roll_pitch_stabilization",
                      "world_vertical_height_stabilization_soft_tracking",
                      "positive_definite_regularization"],
            "variables": "x=[total_actuator_torque_12; world_FR_FL_RR_RL_force_12]",
            "acceleration": "a=solve(M,[S^T,Jf^T])x+solve(M,Jb^T W-h)",
            "attitude_frame": "instantaneous yaw-local physical angular acceleration; not Euler-angle acceleration",
            "attitude_target": "-Kp*(z_world cross z_body)_yaw_xy-Kd*omega_yaw_xy",
            "height_target_default_m": float(cfg.rewards.base_height_target),
            "height_velocity_obs_scale": float(cfg.normalization.obs_scales.lin_vel),
            "height_prediction": "explicit[11] metres; explicit[:3] / lin_vel scale rotated body-to-world; no simulator height/linear-velocity truth in height objective",
            "height_acceleration": "base_jacobian[2]@qdd + cross(omega_world,estimated_velocity_world)[2]; fixed terrain reference during solve",
            "stance": "detached probability >= configured contact_threshold; swing optimized force exactly zero; no swing friction rows",
            "recovery": "sanitized bounded nominal actuator/rate projection; no joint/contact certification or implicit VJP",
            "torque_history": "previous executed torque centers hard torque-rate constraints",
        },
        "explicit_estimator": {
            "dimension": explicit_dim,
            "input": "shared_history_encoder_features",
            "input_dimension": actor.context_encoder.feature_dim,
            "hidden_layers": [
                layer.out_features
                for layer in actor.explicit_estimator.network
                if hasattr(layer, "out_features")
            ][:-1],
            "head_layers": actor.explicit_estimator.head_layers,
            "architecture": "shared_trunk_independent_nonlinear_heads",
            "target_time": "current_state_before_env_step",
            "checkpoint_semantics_key": "explicit_estimator.current_state_head_semantics",
            "activation": "ELU",
            "fields": [
                {"name": "base_linear_velocity_body", "dimension": 3, "units": "observation_scaled_m_per_s", "scaling": "obs_scales.lin_vel", "clipping": None},
                {"name": "foot_contact_probability", "dimension": 4, "order": list(FOOT_ORDER), "units": "probability", "scaling": "epsilon + (1 - 2*epsilon) * sigmoid(contact_logits)", "clipping": None},
                {"name": "foot_clearance", "dimension": 4, "order": list(FOOT_ORDER), "units": "m", "scaling": 1.0, "clipping": [-1.0, 1.0]},
            ] + ([{"name":"terrain_relative_torso_height","dimension":1,"units":"m","scaling":1.0,"clipping":None,
                   "label":"base_z - weighted terrain mean; see height_label"}] if explicit_dim==12 else []),
        },
        "contact_estimator_supervision": {
            "raw_output": "contact_logits",
            "training_loss": "binary_cross_entropy_with_logits",
            "labels": "canonical_binary_contact_FR_FL_RR_RL",
            "epsilon": float(actor.explicit_estimator.contact_epsilon),
            "runtime_conversion_count": "exactly_once_in_explicit_estimator",
            "shared_runtime_vector": "explicit_for_policy",
            "checkpoint_semantics_key": "explicit_estimator.contact_probability_semantics",
        },
        "latent_dimension": latent_dim,
        "physics_head_latent_semantics": {
            "training": "reparameterized_sample_mu_plus_sigma_epsilon",
            "deployment": "deterministic_mean",
            "explicit_conditioning": "stop_gradient_explicit_for_policy",
        },
        "history": {
            "observation_dimension": int(cfg.env.num_observations),
            "steps": int(cfg.env.num_obs_hist),
        },
        "deployment_heads": {
            "activation": "ELU",
            "grf": {
                "input_order": ["z_t", "stopgrad(explicit_t)", "stopgrad(previous_executed_total_torque)", "stopgrad(current_initial_nominal_torque)"],
                "input_dimension": latent_dim + explicit_dim + 24,
                "hidden_layers": _hidden_linear_widths(actor.physics_estimator.grf_head),
                "output_dimension": 12,
                "output": "normalized_yaw_local_interval_grf",
                "target_formula": "target_grf_physical_n / grf_scale_n",
                "physical_reconstruction": "predicted_normalized * grf_scale_n",
                "grf_scale_n": grf_buffer,
            },
            "base_wrench": {
                "input_order": ["z_t", "stopgrad(explicit_t)", "stopgrad(previous_executed_total_torque)"],
                "input_dimension": latent_dim + explicit_dim + 12,
                "hidden_layers": _hidden_linear_widths(actor.physics_estimator.wrench_head),
                "output_dimension": 6,
                "output": "unbounded_raw_normalized_yaw_local_wrench",
                "activation_after_final_linear": None,
                "learned_final_bias": True,
            },
        },
        "frames_and_units": {
            "grf": {"frame": "yaw_local", "units": "N", "foot_order": list(FOOT_ORDER), "component_order": ["Fx", "Fy", "Fz"], "target": "deadbanded_clipped_control_interval_average"},
            "base_wrench": {"frame": "yaw_local", "origin": "base_link_origin_at_base_jacobian", "units": ["N", "N", "N", "Nm", "Nm", "Nm"], "order": list(WRENCH_ORDER), "target": "total_external_wrench_label", "target_semantics": "applied_external_only", "target_semantics_version": 3, "moment": "applied_free_moment + (application_point-base_origin) cross force; shift each substep before averaging", "consumer": "rotate axes only; never add a second CoM moment", "excludes": "randomized mass/CoM gravity and inertia mismatch; instantaneous velocity kicks"},
        },
        "critic_observation_scales_independent_of_decoders": {
            "grf": float(cfg.normalization.obs_scales.grf),
            "base_wrench": float(cfg.normalization.obs_scales.base_wrench),
        },
        "grf_decoder_normalization": {
            "scale_n": grf_buffer,
            "target": "target_grf_physical_n / scale_n",
            "output": "predicted_normalized",
            "physical_reconstruction": "predicted_normalized * scale_n",
            "decoder_prediction_clipping": None,
            "interval_target_clip_n": {
                "minimum": gain_spec.grf_clip_min_n,
                "maximum": gain_spec.grf_clip_max_n,
                "location": "GRF processor before control-interval averaging",
            },
            "observation_scale_is_independent": True,
        },
        "wrench_decoder_normalization": {
            "scale_n_nm": wrench_buffer,
            "target": "wrench_target_physical / scale_n_nm",
            "output": "unbounded_raw_normalized",
            "physical_reconstruction": "raw_normalized * scale_n_nm",
            "offset": None,
            "output_nonlinearity": None,
            "supervised_prediction_clipping": None,
            "supervised_target_clipping": None,
            "observation_scale_is_independent": True,
        },
        "qp_inputs": {
            "base_wrench": {
                "decoder_scale": wrench_buffer,
                "qp_clip": list(gain_spec.wrench_qp_clip_n_nm),
                "physical_lower": [-v for v in gain_spec.wrench_qp_clip_n_nm],
                "physical_upper": list(gain_spec.wrench_qp_clip_n_nm),
                "ordering": list(WRENCH_ORDER),
                "frame": "yaw_local_about_base_origin",
                "units": ["N", "N", "N", "Nm", "Nm", "Nm"],
                "parameterization": "unbounded_final_linear_output_times_fixed_scale",
                "sanitization": "torch.nan_to_num default, before clamp",
                "clamp_location": "exactly_once_immediately_before_QP_then_yaw_to_world",
                "clamp_gradient": "ordinary_clamp_no_straight_through",
            },
            "contact": {
                "epsilon": float(actor.explicit_estimator.contact_epsilon),
                "input": "explicit_for_policy.foot_contact_probability",
                "output": "unchanged QP contact probability",
                "parameterization": "already converted by explicit estimator",
                "application_count": "no downstream conversion",
                "foot_order": list(FOOT_ORDER),
            },
        },
        "reconstruction_target": {
            "dimension": RECONSTRUCTION_DIM,
            "excluded": ["grf_12"],
            "terrain_heights": {
                "dimension": 143,
                "critic_slice": [145, 288],
                "target_slice": [133, 276],
                "scaling": "unchanged critic height_measurements observation scale",
            },
            "critic_input_unchanged": True,
        },
        "conversion": {
            "grf_decoder_output_to_physical": "grf_physical_n = predicted_normalized * grf_scale_n",
            "grf_physical_to_decoder_target": "target_normalized = target_grf_physical_n / grf_scale_n",
            "grf_physical_to_observation": "grf_observation = grf_physical_n * obs_scales.grf",
            "wrench_decoder_output_to_physical": "wrench_raw_physical = wrench_raw_normalized * wrench_scale",
            "wrench_physical_to_decoder_target": "wrench_target_normalized = wrench_target_physical / wrench_scale",
            "wrench_physical_to_qp": "wrench_qp = clamp(nan_to_num(wrench_raw_physical), -wrench_qp_clip, wrench_qp_clip)",
        },
        "checkpoint_buffer_keys": {
            "grf": "physics_estimator.grf_scale_n",
            "base_wrench": "physics_estimator.wrench_scale",
            "base_wrench_qp_clip": "physics_estimator.wrench_qp_clip",
            "contact_semantics": "explicit_estimator.contact_probability_semantics",
        },
    }
    return contract


def write_deployment_contract_once(log_dir, contract):
    """Create the deployment contract once; never overwrite an existing run contract."""
    if not log_dir:
        return None, False
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "hard_pact_deployment_contract.json")
    try:
        with open(path, "x", encoding="utf-8") as stream:
            json.dump(contract, stream, indent=2)
    except FileExistsError:
        with open(path, encoding="utf-8") as stream:
            existing = json.load(stream)
        validate_qp_deployment_contract(existing)
        if any(existing.get(key) != contract.get(key) for key in
               ('qp_update','height_label','physics_input_semantics')):
            raise ValueError("Incompatible existing QP deployment contract; export to a new run directory")
        return path, False
    return path, True


def validate_qp_deployment_contract(contract):
    """Reject old held/active execution contracts rather than reinterpret them."""
    if contract.get("schema_version") != 21:
        raise ValueError("Incompatible HardPACT deployment schema: current-state independent estimator heads require retraining, not metadata-only re-export")
    if contract.get('physics_input_semantics') != 'previous_executed_and_initial_nominal_torque_v3':
        raise ValueError('Incompatible HardPACT decoder torque semantics')
    height=contract.get('height_label',{})
    if (height.get('version')!=2 or height.get('mode') not in ('uniform','center_weighted')
            or not math.isfinite(height.get('sigma_m',float('nan'))) or height['sigma_m']<=0):
        raise ValueError('Incompatible HardPACT height label semantics')
    if 'frames_and_units' in contract:
        wrench = contract['frames_and_units'].get('base_wrench', {})
        if (wrench.get('target_semantics_version') != 3 or
                wrench.get('origin') != 'base_link_origin_at_base_jacobian'):
            raise ValueError('Incompatible HardPACT base-origin wrench semantics')
    update = contract.get("qp_update")
    if update is not None:
        if update.get("mode") not in ("every_substep", "random_one_substep", "first_plus_random_substep", "mixed_substeps", "curriculum_substeps") or update.get("formulation") != "masked_torque_force_24":
            raise ValueError("Incompatible HardPACT QP execution contract")
    return contract
