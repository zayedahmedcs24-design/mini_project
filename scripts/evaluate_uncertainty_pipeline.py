"""
End-to-end evaluation pipeline for Ensemble and Uncertainty Quantification.

Implements all specifications:
1. Probability averaging across seeds {0, 1, 2} for U-Net and DeepLabV3+
2. Per-pixel uncertainty maps (.npy float16): predictive entropy, expected entropy, mutual information
3. MC Dropout check on U-Net
4. Validation of uncertainty:
   a. Error-detection AUROC & AUPRC (subsampled with fixed seed, stated sample size)
   b. Accuracy-rejection curve (k = 0, 5, ..., 50%)
   c. ECE (10 bins) & reliability diagrams before and after temperature scaling (fit strictly on valid)
   d. Boundary proximity analysis (fraction within 3 pixels of ground truth flood boundary)
5. Save results/uncertainty_results.json and publication-quality figures in results/figures/
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

from src.floodmap.data.dataset import FloodDataset
from src.floodmap.models.unet import FloodUNet
from src.floodmap.models.deeplab import FloodDeepLabV3Plus
from src.floodmap.metrics import compute_confusion_matrix, compute_metrics_from_counts
from src.floodmap.uncertainty.calibration import compute_ece
from src.floodmap.uncertainty.ensemble import (
    compute_uncertainty_maps,
    check_model_has_active_dropout,
    fit_temperature,
    apply_temperature,
    compute_accuracy_rejection_curve,
    compute_boundary_proximity,
    compute_error_detection_metrics,
)


def load_model(arch: str, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    """Loads model architecture and checkpoint weights."""
    if "unet" in arch.lower():
        model = FloodUNet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=2,
            classes=1,
            decoder_dropout=0.2,
        ).to(device)
    elif "deeplab" in arch.lower():
        model = FloodDeepLabV3Plus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=2,
            classes=1,
        ).to(device)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_single_model_metrics(results_dir: Path, arch: str, split: str) -> Dict[str, Any]:
    """Retrieves existing single-model evaluation JSONs and computes mean and per-seed metrics."""
    seeds = [0, 1, 2]
    per_seed = {}
    ious = []
    f1s = []
    precs = []
    recs = []

    for seed in seeds:
        json_path = results_dir / f"{arch}_seed{seed}_{split}.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            g = data["global"]
            per_seed[f"seed{seed}"] = {
                "flood_iou": g["flood_iou"],
                "flood_f1": g["flood_f1"],
                "precision": g["flood_precision"],
                "recall": g["flood_recall"],
            }
            ious.append(g["flood_iou"])
            f1s.append(g["flood_f1"])
            precs.append(g["flood_precision"])
            recs.append(g["flood_recall"])
        else:
            print(f"[WARN] File not found: {json_path}")

    mean_metrics = {
        "mean_flood_iou": float(np.mean(ious)) if ious else 0.0,
        "mean_flood_f1": float(np.mean(f1s)) if f1s else 0.0,
        "mean_precision": float(np.mean(precs)) if precs else 0.0,
        "mean_recall": float(np.mean(recs)) if recs else 0.0,
        "std_flood_iou": float(np.std(ious)) if ious else 0.0,
        "per_seed": per_seed,
    }
    return mean_metrics


def run_ensemble_inference_on_split(
    models: List[torch.nn.Module],
    split_csv: Path,
    data_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Runs inference for an ensemble of models on a split.
    Returns per-chip probability maps, targets, uncertainty maps, and SAR images.
    """
    dataset = FloodDataset(split_csv=split_csv, data_dir=data_dir)

    chips_data = []

    with torch.no_grad():
        for i in range(len(dataset)):
            s1_tensor, target_tensor, chip_id = dataset[i]
            # SAR shape: (2, 512, 512)
            # Target shape: (512, 512)
            x = s1_tensor.unsqueeze(0).to(device)  # (1, 2, 512, 512)

            member_probs = []
            for m in models:
                logits = m(x)
                p = torch.sigmoid(logits).squeeze().cpu().numpy()  # (512, 512)
                member_probs.append(p)

            # Compute uncertainty maps
            u_dict = compute_uncertainty_maps(member_probs)
            # u_dict contains: 'mean', 'pred_entropy', 'expected_entropy', 'mutual_info'

            chips_data.append({
                "chip_id": chip_id,
                "s1": s1_tensor.numpy(),
                "target": target_tensor.numpy(),
                "mean_prob": u_dict["mean"],
                "pred_entropy": u_dict["pred_entropy"],
                "expected_entropy": u_dict["expected_entropy"],
                "mutual_info": u_dict["mutual_info"],
                "member_probs": member_probs,
            })

    return {"dataset": dataset, "chips": chips_data}


def save_uncertainty_maps_npy(
    chips_data: List[Dict[str, Any]],
    output_dir: Path,
):
    """
    Saves float16 .npy uncertainty maps for every chip under results/uncertainty/<model>/<split>/.
    Saves both individual files and the stacked (3, H, W) array.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in chips_data:
        cid = item["chip_id"]
        pred_ent_16 = item["pred_entropy"].astype(np.float16)
        exp_ent_16 = item["expected_entropy"].astype(np.float16)
        mi_16 = item["mutual_info"].astype(np.float16)

        # 1. Stacked 3-channel array: (3, H, W) -> [pred_entropy, expected_entropy, mutual_info]
        stacked_16 = np.stack([pred_ent_16, exp_ent_16, mi_16], axis=0)
        np.save(output_dir / f"{cid}.npy", stacked_16)

        # 2. Individual named arrays
        np.save(output_dir / f"{cid}_pred_entropy.npy", pred_ent_16)
        np.save(output_dir / f"{cid}_expected_entropy.npy", exp_ent_16)
        np.save(output_dir / f"{cid}_mutual_info.npy", mi_16)


def evaluate_ensemble_segmentation(
    chips_data: List[Dict[str, Any]],
    threshold: float = 0.5,
    ignore_index: int = -1,
) -> Dict[str, Any]:
    """Computes global confusion matrix metrics for the ensemble predictions."""
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0
    total_valid = 0

    per_chip = []

    for item in chips_data:
        p = item["mean_prob"]
        t = item["target"]
        cm = compute_confusion_matrix(p, t, threshold=threshold, ignore_index=ignore_index)
        total_tp += cm["tp"]
        total_fp += cm["fp"]
        total_fn += cm["fn"]
        total_tn += cm["tn"]
        total_valid += cm["valid_pixels"]

        cm_m = compute_metrics_from_counts(cm["tp"], cm["fp"], cm["fn"], cm["tn"])
        per_chip.append({
            "chip_id": item["chip_id"],
            "flood_iou": cm_m["flood_iou"],
            "flood_f1": cm_m["flood_f1"],
            "precision": cm_m["flood_precision"],
            "recall": cm_m["flood_recall"],
        })

    global_m = compute_metrics_from_counts(total_tp, total_fp, total_fn, total_tn)
    global_m["total_valid_pixels"] = total_valid
    global_m["tp"] = total_tp
    global_m["fp"] = total_fp
    global_m["fn"] = total_fn
    global_m["tn"] = total_tn

    return {
        "global": global_m,
        "per_chip": per_chip,
    }


def normalize_sar_display(s1_chip: np.ndarray) -> np.ndarray:
    """Normalizes VV SAR channel for clean visualization in [0, 1]."""
    vv = s1_chip[0]
    valid = vv[~np.isnan(vv)]
    if len(valid) == 0:
        return np.zeros_like(vv)
    vmin = np.percentile(valid, 2.0)
    vmax = np.percentile(valid, 98.0)
    clipped = np.clip(vv, vmin, vmax)
    return (clipped - vmin) / (vmax - vmin + 1e-7)


def plot_rejection_curves(
    curves_dict: Dict[str, Dict[str, List[Dict[str, Any]]]],
    output_path: Path,
):
    """
    Plots Accuracy-Rejection curves for U-Net and DeepLabV3+ across splits.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    arch_titles = {
        "unet_resnet34": "U-Net ResNet-34 Ensemble",
        "deeplabv3p_resnet34": "DeepLabV3+ ResNet-34 Ensemble",
    }
    split_colors = {
        "valid": "#1f77b4",
        "test": "#2ca02c",
        "bolivia": "#d62728",
    }
    split_labels = {
        "valid": "Valid Split (In-Domain)",
        "test": "Test Split (In-Domain)",
        "bolivia": "Bolivia Split (Domain Shift)",
    }

    for ax_idx, (arch, arch_curves) in enumerate(curves_dict.items()):
        ax = axes[ax_idx]
        for split, curve in arch_curves.items():
            k_vals = [pt["rejection_percent"] for pt in curve]
            ious = [pt["flood_iou"] * 100.0 for pt in curve]
            color = split_colors.get(split, "black")
            label = split_labels.get(split, split)
            ax.plot(k_vals, ious, marker="o", markersize=4, label=label, color=color, lw=2.0)

        ax.set_title(arch_titles.get(arch, arch), fontsize=12, fontweight="bold")
        ax.set_xlabel("Pixels Rejected by Predictive Entropy (%)", fontsize=11)
        if ax_idx == 0:
            ax.set_ylabel("Flood IoU (%) on Retained Pixels", fontsize=11)
        ax.set_xlim(-2, 52)
        ax.set_xticks(range(0, 55, 5))
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", frameon=True, fontsize=10)

    fig.suptitle("Accuracy-Rejection Curves (Uncertainty-Guided Pixel Pruning)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[SAVED] Accuracy-rejection curves plot: {output_path}")


def plot_reliability_diagrams_grid(
    calib_dict: Dict[str, Dict[str, Dict[str, Any]]],
    output_path: Path,
):
    """
    Plots a 2x3 grid of Reliability Diagrams before and after Temperature Scaling.
    Rows: U-Net, DeepLabV3+.
    Cols: Valid, Test, Bolivia.
    Each subplot shows Before (T=1.0) and After (T=T*) curves and ECE.
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    archs = ["unet_resnet34", "deeplabv3p_resnet34"]
    splits = ["valid", "test", "bolivia"]

    arch_names = {
        "unet_resnet34": "U-Net ResNet-34",
        "deeplabv3p_resnet34": "DeepLabV3+",
    }
    split_names = {
        "valid": "Valid Split (Fitted)",
        "test": "Test Split",
        "bolivia": "Bolivia (Domain Shift)",
    }

    for row_idx, arch in enumerate(archs):
        for col_idx, split in enumerate(splits):
            ax = axes[row_idx, col_idx]
            info = calib_dict[arch][split]
            raw_c = info["raw"]
            scaled_c = info["scaled"]
            t_val = info["temperature"]

            # Diagonal perfect calibration
            ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")

            # Raw (Before)
            raw_confs = raw_c["bin_confidences"]
            raw_accs = raw_c["bin_accuracies"]
            ax.plot(raw_confs, raw_accs, "s-", color="#e41a1c", lw=1.8, markersize=5,
                    label=f"Before: ECE = {raw_c['ece']*100:.2f}%")

            # Scaled (After)
            scaled_confs = scaled_c["bin_confidences"]
            scaled_accs = scaled_c["bin_accuracies"]
            ax.plot(scaled_confs, scaled_accs, "o-", color="#2ca02c", lw=2.0, markersize=5,
                    label=f"After T={t_val:.2f}: ECE = {scaled_c['ece']*100:.2f}%")

            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{arch_names[arch]} — {split_names[split]}", fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel("Empirical Accuracy", fontsize=10)
            if row_idx == 1:
                ax.set_xlabel("Confidence (Predicted Probability)", fontsize=10)

            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="upper left", frameon=True, fontsize=9)

    fig.suptitle("Reliability Diagrams (10 Bins) Before vs After Temperature Scaling (T fitted on Valid only)",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[SAVED] Reliability diagrams grid plot: {output_path}")


def plot_example_chips_figure(
    selected_chips: List[Dict[str, Any]],
    output_path: Path,
):
    """
    Plots 4 example chips with 5 columns each:
    Col 1: SAR (Normalized VV backscatter)
    Col 2: Ground Truth (-1 Gray, 0 Dark Slate, 1 Blue)
    Col 3: Ensemble Prediction (0 Dark Slate, 1 Blue)
    Col 4: Predictive Entropy Map (colormap 'inferno' in [0, 1])
    Col 5: Error Map (Green=TP, Slate=TN, Red=FP, Orange=FN, Gray=Ignore)
    """
    n_chips = len(selected_chips)
    fig, axes = plt.subplots(n_chips, 5, figsize=(18, 3.6 * n_chips))

    # Colormaps
    # Ground Truth: -1 -> Gray (#7f8c8d), 0 -> Slate (#2c3e50), 1 -> Blue (#2980b9)
    gt_cmap = ListedColormap(["#7f8c8d", "#2c3e50", "#2980b9"])
    gt_norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], gt_cmap.N)

    # Prediction: 0 -> Slate (#2c3e50), 1 -> Blue (#2980b9)
    pred_cmap = ListedColormap(["#2c3e50", "#2980b9"])
    pred_norm = BoundaryNorm([-0.5, 0.5, 1.5], pred_cmap.N)

    # Error Map:
    # 0 = Ignore (Gray)
    # 1 = True Negative (Slate)
    # 2 = True Positive (Green #27ae60)
    # 3 = False Positive (Red #c0392b)
    # 4 = False Negative (Orange #e67e22)
    err_cmap = ListedColormap(["#7f8c8d", "#2c3e50", "#27ae60", "#c0392b", "#e67e22"])
    err_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], err_cmap.N)

    col_headers = [
        "SAR (Sentinel-1 VV)",
        "Ground Truth",
        "Ensemble Prediction",
        "Predictive Entropy (Uncertainty)",
        "Classification Error Map",
    ]

    for row_idx, chip in enumerate(selected_chips):
        cid = chip["chip_id"]
        split_name = chip["split"]
        s1 = chip["s1"]
        gt = chip["target"]
        prob = chip["mean_prob"]
        ent = chip["pred_entropy"]
        pred_bin = (prob >= 0.5).astype(np.int32)

        # Build error map
        err_map = np.zeros_like(gt, dtype=np.int32)
        valid = (gt != -1)
        # 0 is default (Ignore)
        err_map[valid & (gt == 0) & (pred_bin == 0)] = 1  # TN
        err_map[valid & (gt == 1) & (pred_bin == 1)] = 2  # TP
        err_map[valid & (gt == 0) & (pred_bin == 1)] = 3  # FP
        err_map[valid & (gt == 1) & (pred_bin == 0)] = 4  # FN

        # 1. SAR
        ax_sar = axes[row_idx, 0]
        sar_disp = normalize_sar_display(s1)
        ax_sar.imshow(sar_disp, cmap="gray")
        ax_sar.set_ylabel(f"{split_name.capitalize()}\n{cid}", fontsize=9, fontweight="bold")
        ax_sar.set_xticks([])
        ax_sar.set_yticks([])

        # 2. GT
        ax_gt = axes[row_idx, 1]
        ax_gt.imshow(gt, cmap=gt_cmap, norm=gt_norm)
        ax_gt.set_xticks([])
        ax_gt.set_yticks([])

        # 3. Pred
        ax_pred = axes[row_idx, 2]
        ax_pred.imshow(pred_bin, cmap=pred_cmap, norm=pred_norm)
        ax_pred.set_xticks([])
        ax_pred.set_yticks([])

        # 4. Entropy
        ax_ent = axes[row_idx, 3]
        im_ent = ax_ent.imshow(ent, cmap="inferno", vmin=0.0, vmax=1.0)
        ax_ent.set_xticks([])
        ax_ent.set_yticks([])

        # 5. Error
        ax_err = axes[row_idx, 4]
        ax_err.imshow(err_map, cmap=err_cmap, norm=err_norm)
        ax_err.set_xticks([])
        ax_err.set_yticks([])

        if row_idx == 0:
            for col_i, title in enumerate(col_headers):
                axes[0, col_i].set_title(title, fontsize=11, fontweight="bold", pad=8)

    # Add shared colorbar for entropy
    cbar_ax = fig.add_axes([0.65, 0.02, 0.15, 0.015])
    cbar = fig.colorbar(im_ent, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Predictive Entropy (0 = High Confidence, 1 = Max Uncertainty)", fontsize=9)

    # Add legend for error map
    patches = [
        mpatches.Patch(color="#27ae60", label="True Positive (Water)"),
        mpatches.Patch(color="#2c3e50", label="True Negative (Land)"),
        mpatches.Patch(color="#c0392b", label="False Positive"),
        mpatches.Patch(color="#e67e22", label="False Negative"),
        mpatches.Patch(color="#7f8c8d", label="Ignore (-1)"),
    ]
    fig.legend(handles=patches, loc="lower right", bbox_to_anchor=(0.98, 0.01), ncol=5, fontsize=9, frameon=True)

    fig.subplots_adjust(bottom=0.08, top=0.94, hspace=0.15, wspace=0.05)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] Example chips diagnostic figure: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Ensemble & Uncertainty Quantification Pipeline")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--figures-dir", type=str, default="results/figures")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    data_dir = Path(args.data_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*75}")
    print(f"UNCERTAINTY & ENSEMBLE PIPELINE (Device: {device})")
    print(f"{'='*75}\n")

    # -------------------------------------------------------------------------
    # STEP 3: MC DROPOUT CHECK ON U-NET
    # -------------------------------------------------------------------------
    print("[1/5] MC DROPOUT CHECK FOR U-NET RESNET-34...")
    dummy_unet = FloodUNet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=2,
        classes=1,
        decoder_dropout=0.2,
    ).to(device)

    # Check unet checkpoint
    unet_ckpt = results_dir / "checkpoints" / "unet_resnet34_seed0_best.pth"
    if unet_ckpt.exists():
        dummy_unet.load_state_dict(torch.load(unet_ckpt, map_location=device, weights_only=True))

    dropout_check = check_model_has_active_dropout(dummy_unet)
    print(f"  * Active dropout layers found: {len(dropout_check['dropout_modules'])}")
    print(f"  * Forward pass max diff:       {dropout_check['max_diff']:.6f}")
    print(f"  * Verdict:                     {dropout_check['message']}")

    # -------------------------------------------------------------------------
    # STEP 1 & 2: INFERENCE, PROBABILITY ENSEMBLING, AND UNCERTAINTY MAPS
    # -------------------------------------------------------------------------
    arch_configs = [
        {
            "name": "unet_resnet34",
            "title": "U-Net ResNet-34",
            "checkpoints": [
                results_dir / "checkpoints" / "unet_resnet34_seed0_best.pth",
                results_dir / "checkpoints" / "unet_resnet34_seed1_best.pth",
                results_dir / "checkpoints" / "unet_resnet34_seed2_best.pth",
            ],
        },
        {
            "name": "deeplabv3p_resnet34",
            "title": "DeepLabV3+ ResNet-34",
            "checkpoints": [
                results_dir / "checkpoints" / "deeplabv3p_resnet34_seed0_best.pth",
                results_dir / "checkpoints" / "deeplabv3p_resnet34_seed1_best.pth",
                results_dir / "checkpoints" / "deeplabv3p_resnet34_seed2_best.pth",
            ],
        },
    ]

    splits = ["valid", "test", "bolivia"]
    split_csvs = {
        "valid": data_dir / "splits" / "flood_valid_data.csv",
        "test": data_dir / "splits" / "flood_test_data.csv",
        "bolivia": data_dir / "splits" / "flood_bolivia_data.csv",
    }

    # Master results dict to serialize to uncertainty_results.json
    final_output = {
        "metadata": {
            "device": str(device),
            "eval_date": "2026-10-28",
            "seeds": [0, 1, 2],
            "num_bins_ece": 10,
            "error_detection_subsample_size": 500_000,
            "random_seed": 42,
            "boundary_distance_px": 3,
        },
        "mc_dropout_check": dropout_check,
        "models": {},
    }

    # Data structures for plotting
    rejection_curves_all = {}
    calibration_all = {}
    chips_for_example_plot = []

    for arch_info in arch_configs:
        arch = arch_info["name"]
        arch_title = arch_info["title"]
        print(f"\n[2/5] PROCESSING ARCHITECTURE: {arch_title.upper()} (Seeds 0, 1, 2)...")

        # Load all 3 models
        models = [load_model(arch, ckpt, device) for ckpt in arch_info["checkpoints"]]
        print(f"  * Successfully loaded 3 checkpoints for {arch}")

        arch_results = {
            "splits": {},
            "temperature_scaling": {},
        }
        rejection_curves_all[arch] = {}
        calibration_all[arch] = {}

        # First pass: Run inference across valid, test, bolivia
        split_data_store = {}
        for sp in splits:
            csv_p = split_csvs[sp]
            print(f"  * Running ensemble inference on {sp.upper()} ({csv_p})...")
            split_out = run_ensemble_inference_on_split(models, csv_p, data_dir, device)
            split_data_store[sp] = split_out

            # Save float16 .npy uncertainty maps
            u_dir = results_dir / "uncertainty" / arch / sp
            save_uncertainty_maps_npy(split_out["chips"], u_dir)
            print(f"    - Saved {len(split_out['chips'])} .npy maps to {u_dir}")

        # FIT TEMPERATURE SCALING STRICTLY ON VALID SPLIT ONLY!
        print(f"  * Fitting Temperature Scaling strictly on VALID split...")
        valid_chips = split_data_store["valid"]["chips"]
        valid_probs = np.concatenate([c["mean_prob"].ravel() for c in valid_chips])
        valid_targets = np.concatenate([c["target"].ravel() for c in valid_chips])

        opt_temp = fit_temperature(valid_probs, valid_targets, ignore_index=-1)
        print(f"  * Fitted Optimal Temperature on VALID: T* = {opt_temp:.4f}")
        arch_results["temperature_scaling"]["optimal_temperature_fitted_on_valid"] = opt_temp

        # Now evaluate each split
        for sp in splits:
            print(f"  * Evaluating metrics on {sp.upper()}...")
            chips = split_data_store[sp]["chips"]

            # 1. Ensemble Segmentation Metrics
            ens_seg = evaluate_ensemble_segmentation(chips, threshold=0.5, ignore_index=-1)
            ens_g = ens_seg["global"]

            # 2. Retrieve Single Model Mean Metrics
            single_m = get_single_model_metrics(results_dir, arch, sp)

            # Delta comparison
            delta_iou = ens_g["flood_iou"] - single_m["mean_flood_iou"]
            delta_f1 = ens_g["flood_f1"] - single_m["mean_flood_f1"]
            delta_prec = ens_g["flood_precision"] - single_m["mean_precision"]
            delta_rec = ens_g["flood_recall"] - single_m["mean_recall"]

            # 3. Concatenate all pixels for calibration and error detection
            all_p = np.concatenate([c["mean_prob"].ravel() for c in chips])
            all_t = np.concatenate([c["target"].ravel() for c in chips])
            all_ent = np.concatenate([c["pred_entropy"].ravel() for c in chips])

            # 4. Calibration (ECE 10 bins) before and after temperature scaling
            calib_raw = compute_ece(all_p, all_t, num_bins=10, ignore_index=-1)
            p_scaled = apply_temperature(all_p, opt_temp)
            calib_scaled = compute_ece(p_scaled, all_t, num_bins=10, ignore_index=-1)

            calibration_all[arch][sp] = {
                "raw": calib_raw,
                "scaled": calib_scaled,
                "temperature": opt_temp,
            }

            # 5. Error detection AUROC & AUPRC (with 500,000 pixel subsampling, seed 42)
            err_metrics = compute_error_detection_metrics(
                probs=all_p,
                targets=all_t,
                uncertainties=all_ent,
                threshold=0.5,
                ignore_index=-1,
                subsample_size=500_000,
                random_seed=42,
            )

            # 6. Accuracy-Rejection Curve (k = 0, 5, ..., 50)
            rejection_curve = compute_accuracy_rejection_curve(
                probs=all_p,
                targets=all_t,
                uncertainties=all_ent,
                rejection_rates=list(range(0, 55, 5)),
                threshold=0.5,
                ignore_index=-1,
            )
            rejection_curves_all[arch][sp] = rejection_curve

            # 7. Boundary Proximity Analysis (within 3 pixels of GT boundary)
            target_list = [c["target"] for c in chips]
            ent_list = [c["pred_entropy"] for c in chips]
            boundary_res = compute_boundary_proximity(
                target_chips=target_list,
                uncertainty_chips=ent_list,
                boundary_distance_px=3,
                top_uncertainty_percentile=90.0,
                ignore_index=-1,
            )

            split_summary = {
                "ensemble_metrics": {
                    "flood_iou": ens_g["flood_iou"],
                    "flood_f1": ens_g["flood_f1"],
                    "precision": ens_g["flood_precision"],
                    "recall": ens_g["flood_recall"],
                    "mean_iou": ens_g["mean_iou"],
                    "total_valid_pixels": ens_g["total_valid_pixels"],
                    "tp": ens_g["tp"],
                    "fp": ens_g["fp"],
                    "fn": ens_g["fn"],
                    "tn": ens_g["tn"],
                },
                "single_model_mean_comparison": {
                    "single_model_mean_iou": single_m["mean_flood_iou"],
                    "single_model_mean_f1": single_m["mean_flood_f1"],
                    "single_model_mean_precision": single_m["mean_precision"],
                    "single_model_mean_recall": single_m["mean_recall"],
                    "single_model_std_iou": single_m["std_flood_iou"],
                    "per_seed": single_m["per_seed"],
                    "delta_iou_ensemble_minus_mean": delta_iou,
                    "delta_f1_ensemble_minus_mean": delta_f1,
                    "delta_precision_ensemble_minus_mean": delta_prec,
                    "delta_recall_ensemble_minus_mean": delta_rec,
                },
                "calibration_10bins": {
                    "raw_ece": calib_raw["ece"],
                    "raw_mce": calib_raw["mce"],
                    "scaled_ece": calib_scaled["ece"],
                    "scaled_mce": calib_scaled["mce"],
                    "applied_temperature": opt_temp,
                    "raw_bin_confidences": calib_raw["bin_confidences"],
                    "raw_bin_accuracies": calib_raw["bin_accuracies"],
                    "scaled_bin_confidences": calib_scaled["bin_confidences"],
                    "scaled_bin_accuracies": calib_scaled["bin_accuracies"],
                },
                "error_detection": err_metrics,
                "accuracy_rejection_curve": rejection_curve,
                "boundary_proximity_analysis": boundary_res,
            }

            arch_results["splits"][sp] = split_summary

            # Print concise summary line
            print(f"    - Ensemble IoU:  {ens_g['flood_iou']*100:.2f}% (Single Mean: {single_m['mean_flood_iou']*100:.2f}%, Delta: {delta_iou*100:+.2f}%)")
            print(f"    - Error AUROC:   {err_metrics['auroc']:.4f} | AUPRC: {err_metrics['auprc']:.4f} (Base: {err_metrics['baseline_auprc']:.4f})")
            print(f"    - ECE (10 bins): {calib_raw['ece']*100:.2f}% -> Scaled (T={opt_temp:.2f}): {calib_scaled['ece']*100:.2f}%")
            print(f"    - Boundary Prox: Top-10% near: {boundary_res['fraction_top10_near_boundary']*100:.2f}% vs All: {boundary_res['fraction_all_near_boundary']*100:.2f}% (Ratio: {boundary_res['proximity_ratio']:.2f}x)")

        final_output["models"][arch] = arch_results

        # Collect chips for example visualization (from unet)
        if arch == "unet_resnet34":
            # 2 from Bolivia, 1 from Test, 1 from Valid
            bolivia_chips = split_data_store["bolivia"]["chips"]
            test_chips = split_data_store["test"]["chips"]
            valid_chips = split_data_store["valid"]["chips"]

            # Filter for chips with water and interesting features
            bol_with_water = [c for c in bolivia_chips if np.sum(c["target"] == 1) > 1000]
            test_with_water = [c for c in test_chips if np.sum(c["target"] == 1) > 1000]
            valid_with_water = [c for c in valid_chips if np.sum(c["target"] == 1) > 1000]

            selected = []
            if len(bol_with_water) >= 2:
                selected.extend([
                    {**bol_with_water[0], "split": "bolivia"},
                    {**bol_with_water[1], "split": "bolivia"},
                ])
            else:
                selected.extend([{**c, "split": "bolivia"} for c in bolivia_chips[:2]])

            if test_with_water:
                selected.append({**test_with_water[0], "split": "test"})
            elif test_chips:
                selected.append({**test_chips[0], "split": "test"})

            if valid_with_water:
                selected.append({**valid_with_water[0], "split": "valid"})
            elif valid_chips:
                selected.append({**valid_chips[0], "split": "valid"})

            chips_for_example_plot = selected[:4]

    # -------------------------------------------------------------------------
    # STEP 5: SAVE RESULTS JSON AND GENERATE FIGURES
    # -------------------------------------------------------------------------
    print("\n[3/5] SAVING RESULTS JSON...")
    out_json = results_dir / "uncertainty_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
    print(f"  * Successfully saved {out_json}")

    print("\n[4/5] GENERATING PUBLICATION-QUALITY FIGURES IN results/figures/...")
    # 1. Rejection curves
    rejection_fig_path = figures_dir / "rejection_curves.png"
    plot_rejection_curves(rejection_curves_all, rejection_fig_path)

    # 2. Reliability diagrams
    reliability_fig_path = figures_dir / "reliability_diagrams.png"
    plot_reliability_diagrams_grid(calibration_all, reliability_fig_path)

    # 3. 4 Example chips
    if chips_for_example_plot:
        examples_fig_path = figures_dir / "example_chips.png"
        plot_example_chips_figure(chips_for_example_plot, examples_fig_path)

    print("\n[5/5] PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
