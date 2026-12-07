"""Gradient projection wrapper used by PACT and B1Z1-style physics losses."""

import copy
import random

import numpy as np
import torch


class PCGrad:
    """Wrap an optimizer and merge gradients from multiple objectives.

    The legacy PINN entry points preserve their original projection rules. The
    packing code additionally records which parameters each objective touched;
    parameters untouched by every objective receive ``grad=None`` so AdamW
    cannot change them through momentum or weight decay.
    """

    def __init__(self, optimizer, reduction="mean", *, owned_only=False):
        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum'")
        self._optim = optimizer
        self._reduction = reduction
        # Opt-in for disjoint optimizers sharing one graph. Legacy callers
        # retain backward() semantics; owned VJPs never overwrite peers' grads.
        self._owned_only = owned_only
        self.last_objective_grads = None
        self.last_merged_grad = None
        self.last_has_grads = None
        self.gradient_observer = None

    @property
    def optimizer(self):
        return self._optim

    def zero_grad(self):
        return self._optim.zero_grad(set_to_none=True)

    def step(self):
        return self._optim.step()

    def pc_backward(self, objectives, *, record_diagnostics=True):
        """Apply ordinary symmetric PCGrad to one or more objectives."""
        self._backward(objectives, self._project_conflicting, record_diagnostics)

    def pc_backward_pinn(self, objectives, *, record_diagnostics=True):
        """Apply B1Z1's PPO-primary, orthogonal-PINN projection."""
        self._backward(
            objectives, self._project_conflicting_pinn, record_diagnostics
        )

    def pc_backward_ppgrad(self, objectives, *, record_diagnostics=True):
        """Apply the norm-balanced form of B1Z1's PINN projection."""
        self._backward(
            objectives, self._project_conflicting_pinn_balanced,
            record_diagnostics,
        )

    def _backward(self, objectives, projector, record_diagnostics):
        if not objectives:
            raise ValueError("PCGrad requires at least one objective")
        grads, shapes, has_grads, has_any_grad = self._pack_grad(objectives)
        if self.gradient_observer is not None:
            self.gradient_observer(grads)
        merged = projector(grads, has_grads)
        if self.gradient_observer is not None:
            self.gradient_observer((merged,))
        if record_diagnostics:
            self._record_backward(grads, merged, has_grads)
        else:
            # Avoid three additional full-model clones in the normal path.
            self.last_objective_grads = None
            self.last_merged_grad = None
            self.last_has_grads = None
        self._set_grad(self._unflatten_grad(merged, shapes[0]), has_any_grad)

    def pc_backward_pinn_conflict_only(self, objectives, *, norm_balance=True,
                                      record_diagnostics=True):
        """Keep the reference intact; remove only opposing physics components.

        Unlike symmetric PCGrad, this always sums reference + physics, even
        when the wrapper's general-purpose reduction is configured as mean.
        Physics must already include its scheduled, nonnegative loss weight.
        """
        def project(grads, has_grads):
            if len(grads) != 2:
                raise ValueError("conflict-only projection requires [reference, physics]")
            reference, physics = grads
            reference_norm = reference.norm()
            # Unit-direction form avoids dividing by a near-zero squared norm.
            direction = reference / reference_norm.clamp_min(torch.finfo(reference.dtype).tiny)
            projected = physics - torch.dot(direction, physics).clamp_max(0) * direction
            if norm_balance:
                physics_norm = projected.norm()
                beta = torch.where(
                    physics_norm > reference_norm,
                    reference_norm / physics_norm.clamp_min(torch.finfo(physics.dtype).tiny),
                    torch.ones_like(physics_norm),
                )
                projected = beta * projected
            return reference + projected

        self._backward(objectives, project, record_diagnostics)

    def _merge(self, projected, shared):
        merged = torch.zeros_like(projected[0])
        shared_values = torch.stack([gradient[shared] for gradient in projected])
        if self._reduction == "mean":
            merged[shared] = shared_values.mean(dim=0)
        else:
            merged[shared] = shared_values.sum(dim=0)
        # A parameter used by only a subset of objectives is not a conflict;
        # sum its available task gradients exactly as upstream PCGrad does.
        merged[~shared] = torch.stack(
            [gradient[~shared] for gradient in projected]
        ).sum(dim=0)
        return merged

    def _project_conflicting(self, grads, has_grads, shapes=None):
        shared = torch.stack(has_grads).prod(0).bool()
        projected = copy.deepcopy(grads)
        for gradient in projected:
            comparison_order = list(range(len(grads)))
            random.shuffle(comparison_order)
            for index in comparison_order:
                other = grads[index]
                dot = torch.dot(gradient, other)
                if dot < 0:
                    gradient -= dot * other / other.square().sum().clamp_min(1.0e-12)
        return self._merge(projected, shared)

    def _project_conflicting_pinn(self, grads, has_grads, shapes=None):
        if len(grads) != 2:
            raise ValueError("B1Z1 PINN projection requires [PPO, physics]")
        reward, physics = copy.deepcopy(grads)
        coefficient = torch.dot(reward, physics) / reward.square().sum().clamp_min(1.0e-12)
        physics_orthogonal = physics - coefficient * reward
        shared = torch.stack(has_grads).prod(0).bool()
        return self._merge([grads[0], physics_orthogonal], shared)

    def _project_conflicting_pinn_balanced(self, grads, has_grads, shapes=None):
        if len(grads) != 2:
            raise ValueError("balanced B1Z1 projection requires [PPO, physics]")
        reward, physics = copy.deepcopy(grads)
        coefficient = torch.dot(reward, physics) / reward.square().sum().clamp_min(1.0e-12)
        physics_orthogonal = physics - coefficient * reward
        reward_norm = reward.norm()
        physics_norm = physics_orthogonal.norm()
        beta = torch.where(
            physics_norm > reward_norm,
            reward_norm / physics_norm.clamp_min(1.0e-12),
            torch.ones_like(physics_norm),
        )
        shared = torch.stack(has_grads).prod(0).bool()
        return self._merge([grads[0], beta * physics_orthogonal], shared)

    def _record_backward(self, objective_grads, merged_grad, has_grads):
        self.last_objective_grads = tuple(
            gradient.detach().clone() for gradient in objective_grads
        )
        self.last_merged_grad = merged_grad.detach().clone()
        self.last_has_grads = tuple(mask.detach().clone() for mask in has_grads)

    def _set_grad(self, grads, has_any_grad):
        index = 0
        for group in self._optim.param_groups:
            for parameter in group["params"]:
                parameter.grad = grads[index] if has_any_grad[index] else None
                index += 1

    # def _pack_grad(self, objectives):
    #     '''
    #     pack the gradient of the parameters of the network for each objective
        
    #     output:
    #     - grad: a list of the gradient of the parameters
    #     - shape: a list of the shape of the parameters
    #     - has_grad: a list of mask represent whether the parameter has gradient
    #     '''

    #     grads, shapes, has_grads = [], [], []
    #     for obj in objectives:
    #         self._optim.zero_grad(set_to_none=True)
    #         obj.backward(retain_graph=True)
    #         grad, shape, has_grad = self._retrieve_grad()
    #         grads.append(self._flatten_grad(grad, shape))
    #         has_grads.append(self._flatten_grad(has_grad, shape))
    #         shapes.append(shape)
    #     return grads, shapes, has_grads

    def _pack_grad(self, objectives):
        grads, shapes, has_grads, parameter_masks = [], [], [], []
        for objective in objectives:
            self._optim.zero_grad(set_to_none=True)
            if self._owned_only:
                parameters = [p for group in self._optim.param_groups for p in group["params"] if p.requires_grad]
                gradients = torch.autograd.grad(objective, parameters, retain_graph=True, allow_unused=True)
                for parameter, gradient in zip(parameters, gradients):
                    parameter.grad = gradient
            else:
                objective.backward(retain_graph=True)
            grad, shape, has_grad, parameter_has_grad = self._retrieve_grad()
            grads.append(self._flatten_grad(grad))
            shapes.append(shape)
            has_grads.append(self._flatten_grad(has_grad))
            parameter_masks.append(parameter_has_grad)
        has_any_grad = [any(flags) for flags in zip(*parameter_masks)]
        return grads, shapes, has_grads, has_any_grad

    @staticmethod
    def _unflatten_grad(flat_grad, shapes):
        gradients, index = [], 0
        for shape in shapes:
            # np.prod(Size([])) is floating-point for scalar parameters.
            length = int(np.prod(shape))
            gradients.append(flat_grad[index:index + length].view(shape).clone())
            index += length
        return gradients

    @staticmethod
    def _flatten_grad(grads):
        return torch.cat([gradient.flatten() for gradient in grads])

    def _retrieve_grad(self):
        grads, shapes, has_grads, parameter_has_grad = [], [], [], []
        for group in self._optim.param_groups:
            for parameter in group["params"]:
                active = parameter.grad is not None
                parameter_has_grad.append(active)
                shapes.append(parameter.shape)
                if active:
                    grads.append(parameter.grad.detach().clone())
                    has_grads.append(torch.ones_like(parameter))
                else:
                    grads.append(torch.zeros_like(parameter))
                    has_grads.append(torch.zeros_like(parameter))
        return grads, shapes, has_grads, parameter_has_grad
