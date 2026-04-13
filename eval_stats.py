import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from semilearn.core.utils import get_net_builder, get_dataset


def compute_temperature(logits_teacher, num_classes, alpha, momentum, r_sqrt_ema, initialized, temp_min, temp_max):
    p_t = torch.softmax(logits_teacher, dim=-1)
    c_t, k_star = p_t.max(dim=-1)
    k = num_classes
    one_minus_c = (1.0 - c_t).clamp(min=1e-6)
    mu = one_minus_c / (k - 1)
    mask = torch.ones_like(p_t)
    mask.scatter_(1, k_star.unsqueeze(1), 0.0)
    diff = (p_t - mu.unsqueeze(1)) * mask
    v_t = (diff ** 2).sum(dim=-1) / (k - 1)
    r = ((k - 1) ** 2) / (2.0 * one_minus_c) * v_t
    sqrt_r = torch.sqrt(r + 1e-8)
    batch_mean = sqrt_r.mean().item()
    if not initialized:
        r_sqrt_ema = batch_mean
        initialized = True
    else:
        r_sqrt_ema = momentum * r_sqrt_ema + (1.0 - momentum) * batch_mean
    temperature = 1.0 + alpha * (sqrt_r - r_sqrt_ema)
    temperature = temperature.clamp(min=temp_min, max=temp_max)
    return temperature, r_sqrt_ema, initialized


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--load_path", type=str, required=True)
    parser.add_argument("--net", type=str, default="wrn_28_2")
    parser.add_argument("--net_from_name", type=bool, default=False)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--img_size", type=int, default=32)
    parser.add_argument("--crop_ratio", type=float, default=0.875)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_length_seconds", type=float, default=4.0)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--num_labels", type=int, default=200)
    parser.add_argument("--ulb_num_labels", type=int, default=49800)
    parser.add_argument("--lb_imb_ratio", type=int, default=1)
    parser.add_argument("--ulb_imb_ratio", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temp_momentum", type=float, default=0.999)
    parser.add_argument("--temp_min", type=float, default=0.1)
    parser.add_argument("--temp_max", type=float, default=5.0)
    args = parser.parse_args()

    checkpoint_path = os.path.join(args.load_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    load_model = checkpoint["ema_model"]
    load_state_dict = {}
    for key, item in load_model.items():
        if key.startswith("module"):
            new_key = ".".join(key.split(".")[1:])
            load_state_dict[new_key] = item
        else:
            load_state_dict[key] = item
    save_dir = "/".join(checkpoint_path.split("/")[:-1])
    args.save_dir = save_dir
    args.save_name = ""
    args.epoch = 1
    args.num_train_iter = 1024

    net = get_net_builder(args.net, args.net_from_name)(num_classes=args.num_classes)
    net.load_state_dict(load_state_dict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device)
    net.eval()

    dataset_dict = get_dataset(args, "fixmatch", args.dataset, args.num_labels, args.num_classes, args.data_dir, False)
    eval_dset = dataset_dict["eval"]
    eval_loader = DataLoader(eval_dset, batch_size=args.batch_size, drop_last=False, shuffle=False, num_workers=4)

    acc = 0.0
    test_feats = []
    test_preds = []
    test_probs = []
    test_labels = []
    all_temperatures = []
    correct_temperatures = []
    wrong_temperatures = []
    r_sqrt_ema = 0.0
    initialized = False

    with torch.no_grad():
        for data in eval_loader:
            image = data["x_lb"]
            target = data["y_lb"]
            image = image.float().to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            feat = net(image, only_feat=True)
            logit = net(feat, only_fc=True)
            prob = logit.softmax(dim=-1)
            pred = prob.argmax(1)

            temperature, r_sqrt_ema, initialized = compute_temperature(
                logits_teacher=logit.detach(),
                num_classes=args.num_classes,
                alpha=args.alpha,
                momentum=args.temp_momentum,
                r_sqrt_ema=r_sqrt_ema,
                initialized=initialized,
                temp_min=args.temp_min,
                temp_max=args.temp_max,
            )

            correct_mask = pred.eq(target)
            wrong_mask = ~correct_mask
            acc += correct_mask.sum().item()

            all_temperatures.append(temperature.cpu().numpy())
            if correct_mask.any():
                correct_temperatures.append(temperature[correct_mask].cpu().numpy())
            if wrong_mask.any():
                wrong_temperatures.append(temperature[wrong_mask].cpu().numpy())

            test_feats.append(feat.cpu().numpy())
            test_preds.append(pred.cpu().numpy())
            test_probs.append(prob.cpu().numpy())
            test_labels.append(target.cpu().numpy())

    test_feats = np.concatenate(test_feats)
    test_preds = np.concatenate(test_preds)
    test_probs = np.concatenate(test_probs)
    test_labels = np.concatenate(test_labels)
    all_temperatures = np.concatenate(all_temperatures)
    correct_temperatures = np.concatenate(correct_temperatures) if len(correct_temperatures) > 0 else np.array([])
    wrong_temperatures = np.concatenate(wrong_temperatures) if len(wrong_temperatures) > 0 else np.array([])

    correct_avg_temp = float(correct_temperatures.mean()) if correct_temperatures.size > 0 else float("nan")
    wrong_avg_temp = float(wrong_temperatures.mean()) if wrong_temperatures.size > 0 else float("nan")
    all_avg_temp = float(all_temperatures.mean()) if all_temperatures.size > 0 else float("nan")

    print(f"Test Accuracy: {acc / len(eval_dset):.6f}")
    print(f"Average Temperature (All): {all_avg_temp:.6f}")
    print(f"Average Temperature (Correct): {correct_avg_temp:.6f} | Count: {correct_temperatures.size}")
    print(f"Average Temperature (Wrong): {wrong_avg_temp:.6f} | Count: {wrong_temperatures.size}")
