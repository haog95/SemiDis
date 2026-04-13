# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch
import torch.distributed as dist

from semilearn.algorithms.utils import concat_all_gather
from semilearn.algorithms.hooks import MaskingHook


class ReliabilityAdaptiveMaskingHook(MaskingHook):
    """
    Compute per-sample reliability score and adaptive temperature.
    Uses fixed threshold (p_cutoff) for masking.

    r(x) = 2(1 - C_T)/(K - 1)^2 * v_T
    T(x) = 1 + alpha * (r(x) - E[r])
    mask: C_T >= p_cutoff  (fixed threshold)
    """

    def __init__(
        self,
        num_classes,
        alpha=1.0,
        r_momentum=0.999,
        temp_min=0.2,
        temp_max=5.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_classes = num_classes
        self.alpha = alpha
        self.r_momentum = r_momentum
        self.temp_min = temp_min
        self.temp_max = temp_max

        self.r_ema = torch.tensor(0.0)
        self._initialized = False

    @torch.no_grad()
    def _sync_batch_mean(self, algorithm, values):
        if algorithm.distributed and algorithm.world_size > 1:
            synced = values.mean().clone()
            dist.all_reduce(synced, op=dist.ReduceOp.SUM)
            return synced / algorithm.world_size
        return values.mean()

    @torch.no_grad()
    def compute_reliability(self, probs_teacher):
        c_t, k_star = torch.max(probs_teacher, dim=-1)
        one_minus_c = (1.0 - c_t).clamp(min=1e-12)

        k = self.num_classes
        mu = one_minus_c / (k - 1)

        mask = torch.ones_like(probs_teacher)
        mask.scatter_(1, k_star.unsqueeze(1), 0.0)
        diff = (probs_teacher - mu.unsqueeze(1)) * mask
        v_t = (diff ** 2).sum(dim=-1) / (k - 1)

        # requested formulation from the user description
        r = (2.0 * one_minus_c / ((k - 1) ** 2)) * v_t
        return r, c_t

    @torch.no_grad()
    def update_r_ema(self, algorithm, r):
        batch_mean = self._sync_batch_mean(algorithm, r)
        if not self._initialized:
            self.r_ema = batch_mean.detach()
            self._initialized = True
        else:
            self.r_ema = self.r_momentum * self.r_ema + (1 - self.r_momentum) * batch_mean.detach()

        algorithm.r_ema = self.r_ema

    @torch.no_grad()
    def compute_temperature(self, algorithm, logits_x_ulb, softmax_x_ulb=True):
        if not self.r_ema.is_cuda:
            self.r_ema = self.r_ema.to(logits_x_ulb.device)

        if softmax_x_ulb:
            probs_teacher = torch.softmax(logits_x_ulb.detach(), dim=-1)
        else:
            probs_teacher = logits_x_ulb.detach()

        r, c_t = self.compute_reliability(probs_teacher)
        self.update_r_ema(algorithm, r)

        centered_r = r - self.r_ema
        temperature = 1.0 + self.alpha * centered_r
        temperature = temperature.clamp(min=self.temp_min, max=self.temp_max)

        algorithm.r = r.mean().detach()
        algorithm.temperature = temperature.mean().detach()

        return temperature, c_t, probs_teacher

    @torch.no_grad()
    def masking(self, algorithm, logits_x_ulb, softmax_x_ulb=True, *args, **kwargs):
        _, c_t, _ = self.compute_temperature(
            algorithm, logits_x_ulb, softmax_x_ulb=softmax_x_ulb
        )
        # Use fixed threshold p_cutoff
        return c_t.ge(algorithm.p_cutoff).to(c_t.dtype)


class FairnessStatisticsHook(MaskingHook):
    """
    Maintain FreeMatch-style EMA statistics used by adaptive fairness regularization.
    """

    def __init__(self, num_classes, momentum=0.999, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_classes = num_classes
        self.m = momentum

        self.p_model = torch.ones((self.num_classes)) / self.num_classes
        self.label_hist = torch.ones((self.num_classes)) / self.num_classes
        self.time_p = self.p_model.mean()

    @torch.no_grad()
    def _sync_state_device(self, device):
        if self.p_model.device != device:
            self.p_model = self.p_model.to(device)
            self.label_hist = self.label_hist.to(device)
            self.time_p = self.time_p.to(device)

    @torch.no_grad()
    def update(self, algorithm, probs_x_ulb):
        if algorithm.distributed and algorithm.world_size > 1:
            probs_x_ulb = concat_all_gather(probs_x_ulb)

        self._sync_state_device(probs_x_ulb.device)

        max_probs, max_idx = torch.max(probs_x_ulb, dim=-1, keepdim=True)

        self.time_p = self.time_p * self.m + (1 - self.m) * max_probs.mean()
        self.p_model = self.p_model * self.m + (1 - self.m) * probs_x_ulb.mean(dim=0)

        hist = torch.bincount(max_idx.reshape(-1), minlength=self.p_model.shape[0]).to(self.p_model.dtype)
        self.label_hist = self.label_hist * self.m + (1 - self.m) * (hist / hist.sum())

        algorithm.p_model = self.p_model
        algorithm.label_hist = self.label_hist
        algorithm.time_p = self.time_p
