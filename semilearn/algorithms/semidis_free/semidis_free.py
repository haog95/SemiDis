import torch
import torch.nn.functional as F

from semilearn.core.algorithmbase import AlgorithmBase
from semilearn.core.utils import ALGORITHMS
from semilearn.algorithms.utils import SSL_Argument, str2bool

from .utils import ReliabilityAdaptiveMaskingHook, FairnessStatisticsHook


def replace_inf_to_zero(val):
    val[val == float('inf')] = 0.0
    return val


def entropy_loss(mask, logits_s, prob_model, label_hist):
    mask = mask.bool()
    logits_s = logits_s[mask]

    prob_s = logits_s.softmax(dim=-1)
    _, pred_label_s = torch.max(prob_s, dim=-1)

    hist_s = torch.bincount(pred_label_s, minlength=logits_s.shape[1]).to(logits_s.dtype)
    hist_s = hist_s / hist_s.sum()

    prob_model = prob_model.reshape(1, -1)
    label_hist = label_hist.reshape(1, -1)

    prob_model_scaler = replace_inf_to_zero(1 / label_hist).detach()
    mod_prob_model = prob_model * prob_model_scaler
    mod_prob_model = mod_prob_model / mod_prob_model.sum(dim=-1, keepdim=True)

    mean_prob_scaler_s = replace_inf_to_zero(1 / hist_s).detach()
    mod_mean_prob_s = prob_s.mean(dim=0, keepdim=True) * mean_prob_scaler_s
    mod_mean_prob_s = mod_mean_prob_s / mod_mean_prob_s.sum(dim=-1, keepdim=True)

    loss = mod_prob_model * torch.log(mod_mean_prob_s + 1e-12)
    loss = loss.sum(dim=1)
    return loss.mean(), hist_s.mean()


@ALGORITHMS.register('semidis_free')
class SemiDisFree(AlgorithmBase):
    """
    SemiDis-Free:
    - reliability-aware dynamic temperature for soft pseudo labels
    - fixed threshold (p_cutoff) for masking
    - FreeMatch-style adaptive fairness regularization
    """

    def __init__(self, args, net_builder, tb_log=None, logger=None):
        self.alpha = args.alpha
        self.r_momentum = args.r_momentum
        self.temp_min = args.temp_min
        self.temp_max = args.temp_max
        # AlgorithmBase.__init__ calls set_hooks(), so hook-dependent attrs must be ready here.
        self.ema_p = args.ema_p

        super().__init__(args, net_builder, tb_log, logger)
        self.init(
            p_cutoff=args.p_cutoff,
            hard_label=args.hard_label,
            ema_p=args.ema_p,
            ent_loss_ratio=args.ent_loss_ratio,
        )

    def init(self, p_cutoff, hard_label=True, ema_p=0.999, ent_loss_ratio=0.01):
        self.p_cutoff = p_cutoff
        self.use_hard_label = hard_label
        self.ema_p = ema_p
        self.lambda_e = ent_loss_ratio

    def set_hooks(self):
        self.register_hook(
            ReliabilityAdaptiveMaskingHook(
                num_classes=self.num_classes,
                alpha=self.alpha,
                r_momentum=self.r_momentum,
                temp_min=self.temp_min,
                temp_max=self.temp_max,
            ),
            "ReliabilityMaskingHook",
        )
        self.register_hook(
            FairnessStatisticsHook(num_classes=self.num_classes, momentum=self.ema_p),
            "FairnessStatisticsHook",
        )
        super().set_hooks()

    def train_step(self, x_lb, y_lb, x_ulb_w, x_ulb_s):
        num_lb = y_lb.shape[0]

        with self.amp_cm():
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

            sup_loss = self.ce_loss(logits_x_lb, y_lb, reduction='mean')

            rel_hook = self.hooks_dict['ReliabilityMaskingHook']
            temperature, c_t, probs_x_ulb_w = rel_hook.compute_temperature(
                self, logits_x_ulb_w.detach(), softmax_x_ulb=True
            )
            mask = c_t.ge(self.p_cutoff).to(c_t.dtype)

            self.call_hook(
                "update",
                "FairnessStatisticsHook",
                probs_x_ulb=probs_x_ulb_w,
            )

            p_t_soft = torch.softmax(logits_x_ulb_w.detach() / temperature.unsqueeze(-1), dim=-1)
            unsup_loss = self.consistency_loss(logits_x_ulb_s, p_t_soft, 'kl_standard', mask=mask)

            if mask.sum() > 0:
                ent_loss, _ = entropy_loss(mask, logits_x_ulb_s, self.p_model, self.label_hist)
            else:
                ent_loss = torch.tensor(0.0, device=logits_x_ulb_s.device)

            total_loss = sup_loss + self.lambda_u * unsup_loss + self.lambda_e * ent_loss

        out_dict = self.process_out_dict(loss=total_loss, feat=feat_dict)
        log_dict = self.process_log_dict(
            sup_loss=sup_loss.item(),
            unsup_loss=unsup_loss.item(),
            ent_loss=ent_loss.item() if torch.is_tensor(ent_loss) else float(ent_loss),
            total_loss=total_loss.item(),
            util_ratio=mask.float().mean().item(),
            r=self.r.item() if torch.is_tensor(self.r) else float(self.r),
            r_ema=self.r_ema.item() if torch.is_tensor(self.r_ema) else float(self.r_ema),
            temperature=self.temperature.item() if torch.is_tensor(self.temperature) else float(self.temperature),
        )
        return out_dict, log_dict

    def get_save_dict(self):
        save_dict = super().get_save_dict()
        save_dict['p_model'] = self.hooks_dict['FairnessStatisticsHook'].p_model.cpu()
        save_dict['time_p'] = self.hooks_dict['FairnessStatisticsHook'].time_p.cpu()
        save_dict['label_hist'] = self.hooks_dict['FairnessStatisticsHook'].label_hist.cpu()
        save_dict['r_ema'] = self.hooks_dict['ReliabilityMaskingHook'].r_ema.cpu()
        return save_dict

    def load_model(self, load_path):
        checkpoint = super().load_model(load_path)
        self.hooks_dict['FairnessStatisticsHook'].p_model = checkpoint['p_model'].cuda(self.args.gpu)
        self.hooks_dict['FairnessStatisticsHook'].time_p = checkpoint['time_p'].cuda(self.args.gpu)
        self.hooks_dict['FairnessStatisticsHook'].label_hist = checkpoint['label_hist'].cuda(self.args.gpu)
        self.hooks_dict['ReliabilityMaskingHook'].r_ema = checkpoint['r_ema'].cuda(self.args.gpu)
        self.hooks_dict['ReliabilityMaskingHook']._initialized = True
        self.print_fn("additional parameter loaded")
        return checkpoint

    @staticmethod
    def get_argument():
        return [
            SSL_Argument('--hard_label', str2bool, True),
            SSL_Argument('--p_cutoff', float, 0.95),
            SSL_Argument('--alpha', float, 1.0),
            SSL_Argument('--r_momentum', float, 0.999),
            SSL_Argument('--temp_min', float, 0.2),
            SSL_Argument('--temp_max', float, 5.0),
            SSL_Argument('--ema_p', float, 0.999),
            SSL_Argument('--ent_loss_ratio', float, 0.001),
        ]
