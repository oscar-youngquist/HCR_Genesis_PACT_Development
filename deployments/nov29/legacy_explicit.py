"""Export-only legacy shared estimator, preserved from commit 0d6f019b.

Explicit opt-in is required; this does not migrate weights or change training.
"""
import torch
from torch import nn
from rsl_rl.modules.hard_pact_physics import _explicit_estimator_output

class ExplicitEstimatorDecoder(nn.Module):
    """Decode shared features into velocity, contact logits, and clearance."""

    def __init__(self, latent_dim=16, hidden_layers=(128, 128), output_dim=11,
                 contact_epsilon=1.0e-2):
        super().__init__()
        if output_dim not in (11,12):
            raise ValueError("HardPACT explicit decoding requires 12 outputs (11 only for legacy models)")
        if not hidden_layers:
            raise ValueError("explicit estimator requires at least one hidden layer")
        layers = []
        input_dim = latent_dim
        for hidden_dim in hidden_layers:
            layers.extend((nn.Linear(input_dim, int(hidden_dim)), nn.ELU()))
            input_dim = int(hidden_dim)
        layers.append(nn.Linear(input_dim, output_dim))
        self.network = nn.Sequential(*layers)
        self.input_dim = int(latent_dim)
        self.contact_epsilon = float(contact_epsilon)
        if not 0.0 <= self.contact_epsilon < 0.5:
            raise ValueError("contact epsilon must lie in [0, 0.5)")
        # This persistent marker makes checkpoints from the former
        # logits-in-policy convention fail strict loading instead of silently
        # changing the policy's conditioning semantics.
        self.register_buffer(
            "contact_probability_semantics", torch.ones((), dtype=torch.int64)
        )

    def forward(self, encoder_features):
        if encoder_features.shape[-1] != self.input_dim:
            raise ValueError(
                f"explicit estimator input must be {self.input_dim}-D"
            )
        return _explicit_estimator_output(
            self.network(encoder_features), self.contact_epsilon
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key=prefix+f'network.{len(self.network)-1}.weight'
        if key in state_dict and state_dict[key].shape[0] != self.network[-1].out_features:
            raise RuntimeError('Incompatible HardPACT explicit height layout: 11-D legacy and 12-D height checkpoints cannot be silently interchanged; use matched pretraining or an explicit conversion')
        return super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)


