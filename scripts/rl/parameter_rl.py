"""Antithetic parameter-space exploration using completed engine returns.

An ARS-inspired bounded configuration, not a reproduction of ARS locomotion
benchmarks. Policy features are the same fixed 22 features as the PPO control.
"""
import numpy as np


def directions(seed,batch,count,dimensions):
    return np.random.default_rng(np.random.SeedSequence([seed,batch,731])).normal(size=(count,dimensions))


def update(weights,noise,positive,negative,*,learning_rate=.15,max_step=1.):
    """Use all paired directions; normalize by SD of direction-mean returns.

    theta += alpha / (N * std([r_plus,r_minus])) * sum((r_plus-r_minus)*delta)
    The perturbation scale belongs to collection, as in ARS-style updates;
    no extra inverse-noise factor is silently introduced here.
    """
    w=np.asarray(weights,float);noise=np.asarray(noise,float)
    plus=np.asarray(positive,float);minus=np.asarray(negative,float)
    if noise.shape!=(len(plus),len(w)) or plus.shape!=minus.shape or len(plus)<1:
        raise ValueError('invalid paired parameter-search inputs')
    if not all(np.isfinite(x).all() for x in (w,noise,plus,minus)):
        raise ValueError('nonfinite parameter-search inputs')
    std=float(np.std(np.r_[plus,minus]));difference=plus-minus
    step=(learning_rate*(difference@noise)/(len(plus)*std) if std>1e-12 else np.zeros_like(w))
    raw_norm=float(np.linalg.norm(step))
    if raw_norm>max_step:step*=max_step/raw_norm
    return (w+step).tolist(),dict(return_std=std,nonzero_directions=int(np.count_nonzero(difference)),
        raw_step_norm=raw_norm,step_norm=float(np.linalg.norm(step)),direction_differences=difference.tolist())
