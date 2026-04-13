# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
SemiDis — Semi-supervised learning with adaptive Distribution-aware
temperature scaling.

Built on top of the FixMatch framework, SemiDis replaces the fixed-
temperature hard pseudo-labelling with a per-sample dynamic temperature
derived from the *reliability* of the teacher (EMA) model's prediction.

  Key differences from FixMatch:
   1. Teacher (EMA model) produces logits for the weakly-augmented
      unlabeled data — student and teacher forwards are separated.
   2. A reliability score r(x) is computed from the teacher's softmax
      distribution; it captures how "non-uniform" the tail probabilities
      are (see AdaptiveTemperatureHook for derivation).
   3. A per-sample temperature T(x) = 1 + α(√r − E[√r]) is used to
      soften/sharpen the teacher distribution into a soft pseudo-label.
   4. The unsupervised loss is KL(p_T_soft || p_S_strong) instead of
      CE(hard_label, logits_S_strong).
   5. The original confidence mask (C_T ≥ p_cutoff) is preserved so that
      very low-confidence samples are still excluded.
"""

import torch
import torch.nn.functional as F

from semilearn.core.algorithmbase import AlgorithmBase
from semilearn.core.utils import ALGORITHMS
from semilearn.algorithms.hooks import PseudoLabelingHook, FixedThresholdingHook
from semilearn.algorithms.hooks.adaptive_temp import AdaptiveTemperatureHook
from semilearn.algorithms.utils import SSL_Argument, str2bool


@ALGORITHMS.register('semidis')
class SemiDis(AlgorithmBase):
    """
    SemiDis algorithm — FixMatch + adaptive temperature soft distillation.

    Additional args (beyond FixMatch):
        alpha (float): temperature modulation amplitude (default 0.5)
        use_adaptive_temp (bool): toggle adaptive temp; False falls back
            to vanilla FixMatch behaviour (useful for ablation)
    """

    def __init__(self, args, net_builder, tb_log=None, logger=None):
        # These must be set before super().__init__() because it calls set_hooks()
        self.alpha = args.alpha
        self.use_adaptive_temp = args.use_adaptive_temp
        super().__init__(args, net_builder, tb_log, logger)
        self.init(
            T=args.T,
            p_cutoff=args.p_cutoff,
            hard_label=args.hard_label,
            alpha=args.alpha,
            use_adaptive_temp=args.use_adaptive_temp,
        )

    def init(self, T, p_cutoff, hard_label=True,
             alpha=0.5, use_adaptive_temp=True):
        self.T = T
        self.p_cutoff = p_cutoff
        self.use_hard_label = hard_label
        self.alpha = alpha
        self.use_adaptive_temp = use_adaptive_temp

    def set_hooks(self):
        self.register_hook(PseudoLabelingHook(), "PseudoLabelingHook")
        self.register_hook(FixedThresholdingHook(), "MaskingHook")
        if self.use_adaptive_temp:
            self.register_hook(
                AdaptiveTemperatureHook(alpha=self.alpha),
                "AdaptiveTemperatureHook",
            )
        super().set_hooks()

    # -----------------------------------------------------------------
    # train_step
    # -----------------------------------------------------------------
    def train_step(self, x_lb, y_lb, x_ulb_w, x_ulb_s):
        num_lb = y_lb.shape[0]

        with self.amp_cm():
            # ── Student forward: labeled + strong-augmented unlabeled ──
            if self.use_cat:
                inputs_s = torch.cat((x_lb, x_ulb_s))
                outputs_s = self.model(inputs_s)
                logits_x_lb = outputs_s['logits'][:num_lb]
                logits_x_ulb_s = outputs_s['logits'][num_lb:]
                feats_x_lb = outputs_s['feat'][:num_lb]
                feats_x_ulb_s = outputs_s['feat'][num_lb:]
            else:
                outs_x_lb = self.model(x_lb)
                logits_x_lb = outs_x_lb['logits']
                feats_x_lb = outs_x_lb['feat']
                outs_x_ulb_s = self.model(x_ulb_s)
                logits_x_ulb_s = outs_x_ulb_s['logits']
                feats_x_ulb_s = outs_x_ulb_s['feat']

            # ── Teacher (EMA) forward: weak-augmented unlabeled ────────
            with torch.no_grad():
                self.bn_controller.freeze_bn(self.ema_model)
                outs_x_ulb_w = self.ema_model(x_ulb_w)
                self.bn_controller.unfreeze_bn(self.ema_model)
                logits_x_ulb_w = outs_x_ulb_w['logits']
                feats_x_ulb_w = outs_x_ulb_w['feat']

            feat_dict = {
                'x_lb': feats_x_lb,
                'x_ulb_w': feats_x_ulb_w,
                'x_ulb_s': feats_x_ulb_s,
            }

            # ── Supervised loss ────────────────────────────────────────
            sup_loss = self.ce_loss(logits_x_lb, y_lb, reduction='mean')

            # ── Teacher probs for masking ──────────────────────────────
            probs_x_ulb_w = self.compute_prob(logits_x_ulb_w.detach())

            # Optional distribution alignment (e.g. CReST)
            if self.registered_hook("DistAlignHook"):
                probs_x_ulb_w = self.call_hook(
                    "dist_align", "DistAlignHook",
                    probs_x_ulb=probs_x_ulb_w.detach(),
                )

            # Confidence mask: C_T ≥ p_cutoff
            mask = self.call_hook(
                "masking", "MaskingHook",
                logits_x_ulb=probs_x_ulb_w, softmax_x_ulb=False,
            )

            # ── Adaptive temperature & soft pseudo-label ───────────────
            if self.use_adaptive_temp:
                # Per-sample temperature from reliability score
                temperature = self.call_hook(
                    "compute_temperature", "AdaptiveTemperatureHook",
                    logits_teacher=logits_x_ulb_w.detach(),
                    num_classes=self.num_classes,
                )
                # Soft pseudo-label: softmax(logits_T / T(x))
                p_T_soft = F.softmax(
                    logits_x_ulb_w.detach() / temperature.unsqueeze(-1),
                    dim=-1,
                )
                # KL divergence loss
                unsup_loss = self.consistency_loss(
                    logits_x_ulb_s, p_T_soft, 'kl_standard', mask=mask,
                )
            else:
                # Fallback: vanilla FixMatch (hard label + CE)
                pseudo_label = self.call_hook(
                    "gen_ulb_targets", "PseudoLabelingHook",
                    logits=probs_x_ulb_w,
                    use_hard_label=self.use_hard_label,
                    T=self.T,
                    softmax=False,
                )
                unsup_loss = self.consistency_loss(
                    logits_x_ulb_s, pseudo_label, 'ce', mask=mask,
                )

            total_loss = sup_loss + self.lambda_u * unsup_loss

        out_dict = self.process_out_dict(loss=total_loss, feat=feat_dict)
        log_dict = self.process_log_dict(
            sup_loss=sup_loss.item(),
            unsup_loss=unsup_loss.item(),
            total_loss=total_loss.item(),
            util_ratio=mask.float().mean().item(),
        )
        return out_dict, log_dict

    @staticmethod
    def get_argument():
        return [
            SSL_Argument('--hard_label', str2bool, True),
            SSL_Argument('--T', float, 0.5),
            SSL_Argument('--p_cutoff', float, 0.95),
            SSL_Argument('--alpha', float, 0.5),
            SSL_Argument('--use_adaptive_temp', str2bool, True),
        ]
