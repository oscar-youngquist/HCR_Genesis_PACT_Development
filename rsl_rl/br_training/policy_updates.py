"""Gaussian diagnostics and bounded scheduling with explicit group ownership."""
import torch
from .network_contracts import finite


def gaussian_kl(old_mean, old_std, mean, std):
    for name,x in (('old mean',old_mean),('old std',old_std),('mean',mean),('std',std)):
        finite(x, name)
    if (old_std <= 0).any() or (std <= 0).any():
        raise FloatingPointError('Gaussian standard deviations must be positive')
    old_mean,old_std,mean,std=(v.double() for v in (old_mean,old_std,mean,std))
    # log(std/old_std) without the epsilon bias; identical distributions give exactly zero.
    result = (torch.log(std)-torch.log(old_std) + .5*((old_std/std).square()
              + ((old_mean-mean)/std).square())-.5).sum(-1)
    return finite(result, 'Gaussian KL')


def bounded_lr(lr, kl, target, lower, upper):
    if kl > 2*target: lr /= 1.5
    elif 1e-12 < kl < target/2: lr *= 1.5
    return min(upper,max(lower,lr))


def set_group_lr(optimizer, lr, owners):
    for group in optimizer.param_groups:
        if group.get('name') in owners:
            group['lr'] = lr * group.get('lr_multiplier',1.)
