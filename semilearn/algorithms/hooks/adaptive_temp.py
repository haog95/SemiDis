# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Adaptive Temperature Hook for SemiDis algorithm.

This hook computes a per-sample dynamic temperature T(x) based on the
"reliability" of the teacher's (EMA model) predictive distribution.

────────────────────────────────────────────────────────────────────────
Notation (all quantities are per-sample, batch dim omitted for clarity)
────────────────────────────────────────────────────────────────────────
  p_T      = softmax(logits_T)                    teacher probs  [K]
  C_T      = max_k  p_T^{(k)}                     peak confidence
  k*       = argmax p_T^{(k)}                      predicted class
  μ        = (1 - C_T) / (K - 1)                   mean of remaining probs
  v_T      = 1/(K-1)  Σ_{k≠k*} (p_T^{(k)} - μ)²  variance of tail probs

Reliability score  r(x):
  r(x)  = (K-1)² / [2 (1 - C_T)]  ·  v_T

  Physical meaning: r(x) measures how "peaked" the non-argmax part of
  the teacher distribution is.  When all tail probability mass is
  evenly spread (maximum entropy tail), v_T → 0 and r → 0.  When the
  tail mass concentrates on a single runner-up class, r → (1 - C_T)/2,
  signaling a less reliable prediction.  The (K-1)²/(1-C_T) prefactor
  normalises the range so that r ∈ [0, ∞) with a natural scale ≈ 1
  for distributions encountered in practice.

Dynamic temperature  T(x):
  T(x) = 1 + α · ( √r(x) − E[√r] )

  - α          : hyper-parameter controlling how far T deviates from 1
  - E[√r]      : running EMA of √r over batches (analogous to BN
                  running mean)
  - If √r(x) > E[√r]  →  T(x) > 1  →  softer pseudo-label
    (less reliable sample gets a more cautious, higher-entropy target)
  - If √r(x) < E[√r]  →  T(x) < 1  →  sharper pseudo-label
    (trusted sample gets a more decisive target)

E[√r] EMA update (per batch):
  E[√r] ← momentum · E[√r] + (1 - momentum) · mean(√r_batch)

Under DDP, √r_batch is all-reduced before computing the batch mean.
────────────────────────────────────────────────────────────────────────
"""

import torch
from semilearn.core.hooks import Hook


class AdaptiveTemperatureHook(Hook):
    """
    Computes per-sample adaptive temperatures from teacher logits.

    Args:
        alpha (float): Temperature modulation amplitude.
        momentum (float): EMA momentum for maintaining E[√r].
    """

    def __init__(self, alpha: float = 0.5, momentum: float = 0.999):
        super().__init__()
        self.alpha = alpha
        self.momentum = momentum
        # Running EMA of E[√r], initialised lazily on first call
        self.r_sqrt_ema: float = 0.0
        self._initialised: bool = False

    @torch.no_grad()
    def compute_reliability(self, logits_teacher: torch.Tensor, num_classes: int):
        """
        Compute per-sample reliability score r(x) from teacher logits.

        Args:
            logits_teacher: [B, K] raw teacher logits
            num_classes: K

        Returns:
            r: [B] reliability scores
            C_T: [B] peak teacher confidence (useful for masking)
        """
        p_T = torch.softmax(logits_teacher, dim=-1)       # [B, K]
        C_T, k_star = p_T.max(dim=-1)                     # [B], [B]

        # μ = (1 - C_T) / (K - 1)
        K = num_classes
        one_minus_C = (1.0 - C_T).clamp(min=1e-6)         # numerical safety
        mu = one_minus_C / (K - 1)                         # [B]

        # v_T = 1/(K-1) Σ_{k≠k*} (p_T^{(k)} - μ)²
        # build mask that zeros out the argmax position
        mask = torch.ones_like(p_T)                        # [B, K]
        mask.scatter_(1, k_star.unsqueeze(1), 0.0)         # zero at k*
        diff = (p_T - mu.unsqueeze(1)) * mask              # [B, K]
        v_T = (diff ** 2).sum(dim=-1) / (K - 1)            # [B]

        # r(x) = (K-1)² / [2 (1 - C_T)] · v_T
        r = ((K - 1) ** 2) / (2.0 * one_minus_C) * v_T    # [B]

        return r, C_T

    @torch.no_grad()
    def compute_temperature(self, algorithm, logits_teacher: torch.Tensor,
                            num_classes: int):
        """
        Compute per-sample dynamic temperature T(x).

        Args:
            algorithm: the calling AlgorithmBase instance (provides
                       distributed / world_size info for DDP all-reduce)
            logits_teacher: [B, K]
            num_classes: K

        Returns:
            temperature: [B] per-sample temperatures
        """
        r, C_T = self.compute_reliability(logits_teacher, num_classes)
        sqrt_r = torch.sqrt(r + 1e-8)                     # [B]

        # DDP: all-reduce √r so the running mean is consistent
        if algorithm.distributed and algorithm.world_size > 1:
            sqrt_r_sync = sqrt_r.clone()
            torch.distributed.all_reduce(sqrt_r_sync,
                                         op=torch.distributed.ReduceOp.SUM)
            batch_mean = sqrt_r_sync.sum() / (sqrt_r.shape[0] * algorithm.world_size)
        else:
            batch_mean = sqrt_r.mean()

        # Update running EMA of E[√r]
        if not self._initialised:
            self.r_sqrt_ema = batch_mean.item()
            self._initialised = True
        else:
            self.r_sqrt_ema = (self.momentum * self.r_sqrt_ema
                               + (1.0 - self.momentum) * batch_mean.item())

        # T(x) = 1 + α · ( √r(x) − E[√r] )
        temperature = 1.0 + self.alpha * (sqrt_r - self.r_sqrt_ema)

        # Clamp to avoid extreme temperatures
        temperature = temperature.clamp(min=0.1, max=5.0)

        return temperature
