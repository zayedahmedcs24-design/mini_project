"""
Ensemble and Uncertainty Quantification Module for Flood Segmentation.

Provides:
- Probability averaging across seeds for U-Net and DeepLabV3+
- Per-pixel Predictive Entropy, Expected Entropy, and Mutual Information
- Model dropout layer inspection and verification for MC Dropout
- Temperature scaling calibration (fitted strictly on validation data)
- Error-detection AUROC and AUPRC with reproducible subsampling
- Accuracy-rejection curves (IoU vs rejection rate k=0..50%)
- Flood boundary proximity analysis (distance-to-boundary vs uncertainty)
"""

from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

from src.floodmap.metrics import compute_confusion_matrix, compute_metrics_from_counts


def check_model_has_active_dropout(model: nn.Module) -> Dict[str, Any]:
    """
    Checks if a model has active dropout layers.
    Inspects submodules for nn.Dropout / nn.Dropout2d / nn.Dropout3d,
    and runs empirical forward-pass difference checks with BatchNorm frozen in eval mode.

    Returns:
        Dict with keys:
            - 'has_dropout': bool
            - 'dropout_modules': list of str module names/types
            - 'max_diff': float max absolute difference between two passes
            - 'message': str human-readable status
    """
    dropout_mods = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            if getattr(m, "p", 0.0) > 0.0:
                dropout_mods.append(f"{name} ({type(m).__name__}, p={m.p})")

    # Empirical test with dummy tensor
    device = next(model.parameters()).device
    dummy = torch.randn(1, 2, 64, 64, device=device)

    # Set model to eval mode, then activate dropouts
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            m.train()

    with torch.no_grad():
        out1 = model(dummy)
        out2 = model(dummy)
        max_diff = float((out1 - out2).abs().max().item())

    has_effective_dropout = (len(dropout_mods) > 0) and (max_diff > 1e-6)

    if has_effective_dropout:
        message = (
            f"Model contains {len(dropout_mods)} active dropout layer(s). "
            f"Empirical stochastic difference between forward passes: {max_diff:.6f}."
        )
    else:
        message = (
            f"Model contains 0 active dropout layers (dropout_modules={len(dropout_mods)}). "
            f"Empirical difference between forward passes: {max_diff:.6f}. "
            "Skipping MC Dropout because the trained checkpoint has no effective dropout."
        )

    return {
        "has_dropout": has_effective_dropout,
        "dropout_modules": dropout_mods,
        "max_diff": max_diff,
        "message": message,
    }


def compute_uncertainty_maps(probs_list: Union[List[np.ndarray], np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Computes per-pixel predictive entropy, expected entropy, and mutual information
    from a list or array of probability maps from ensemble members (or MC samples).

    Args:
        probs_list: List of (H, W) arrays or array of shape (M, H, W) in [0.0, 1.0].

    Returns:
        Dict of arrays (H, W):
            - 'mean': Mean probability in [0, 1]
            - 'pred_entropy': Shannon entropy of mean probability in [0, 1]
            - 'expected_entropy': Expected entropy across members in [0, 1]
            - 'mutual_info': Mutual information (epistemic uncertainty) in [0, 1]
    """
    if isinstance(probs_list, list):
        stacked = np.stack(probs_list, axis=0)  # (M, H, W)
    else:
        stacked = np.asarray(probs_list)

    eps = 1e-7
    # 1. Ensemble Mean Probability
    mean_p = np.mean(stacked, axis=0)

    # 2. Predictive Entropy: H(p_mean)
    p_clamped = np.clip(mean_p, eps, 1.0 - eps)
    pred_entropy = -(p_clamped * np.log2(p_clamped) + (1.0 - p_clamped) * np.log2(1.0 - p_clamped))

    # 3. Expected Entropy: E_m[H(p_m)]
    stacked_clamped = np.clip(stacked, eps, 1.0 - eps)
    entropies = -(stacked_clamped * np.log2(stacked_clamped) + (1.0 - stacked_clamped) * np.log2(1.0 - stacked_clamped))
    expected_entropy = np.mean(entropies, axis=0)

    # 4. Mutual Information: I(y, W | x) = H(p_mean) - E_m[H(p_m)]
    # Epistemic uncertainty; numerically bounded below by 0.0
    mutual_info = np.maximum(0.0, pred_entropy - expected_entropy)

    return {
        "mean": mean_p,
        "pred_entropy": pred_entropy,
        "expected_entropy": expected_entropy,
        "mutual_info": mutual_info,
    }


def fit_temperature(
    valid_probs: np.ndarray,
    valid_targets: np.ndarray,
    ignore_index: int = -1,
    bounds: Tuple[float, float] = (0.05, 10.0),
) -> float:
    """
    Fits optimal temperature T on the VALIDATION split by minimizing Binary Cross-Entropy / NLL.
    Bolivia or test data MUST NEVER be used to fit this parameter.

    Args:
        valid_probs: 1D array of predicted probabilities on validation set.
        valid_targets: 1D array of binary ground-truth labels (0, 1, or ignore_index).
        ignore_index: Pixels to exclude (-1).
        bounds: Optimization search interval for T > 0.

    Returns:
        Optimal temperature T* (float).
    """
    p_flat = np.asarray(valid_probs, dtype=np.float64).ravel()
    y_flat = np.asarray(valid_targets, dtype=np.int32).ravel()

    mask = (y_flat != ignore_index) & (~np.isnan(p_flat))
    p = p_flat[mask]
    y = y_flat[mask]

    if len(p) == 0:
        return 1.0

    # Subsample if extremely large to speed up scalar optimization
    if len(p) > 2_000_000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(p), size=2_000_000, replace=False)
        p = p[idx]
        y = y[idx]

    eps = 1e-7
    p_clamped = np.clip(p, eps, 1.0 - eps)
    logits = logit(p_clamped)

    def nll_obj(temp: float) -> float:
        # Negative log-likelihood = binary cross-entropy with temperature scaled logits
        scaled_logits = logits / temp
        # Use log1p and expit for numerical stability
        p_temp = expit(scaled_logits)
        p_temp = np.clip(p_temp, 1e-12, 1.0 - 1e-12)
        loss = -np.mean(y * np.log(p_temp) + (1.0 - y) * np.log(1.0 - p_temp))
        return float(loss)

    res = minimize_scalar(nll_obj, bounds=bounds, method="bounded")
    return float(res.x)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """
    Applies temperature scaling to probabilities:
    p_scaled = sigmoid(logit(p) / T)
    """
    if abs(temperature - 1.0) < 1e-6:
        return probs

    eps = 1e-7
    p_clamped = np.clip(probs, eps, 1.0 - eps)
    z = logit(p_clamped)
    scaled_z = z / temperature
    return expit(scaled_z)


def compute_accuracy_rejection_curve(
    probs: np.ndarray,
    targets: np.ndarray,
    uncertainties: np.ndarray,
    rejection_rates: Optional[List[int]] = None,
    threshold: float = 0.5,
    ignore_index: int = -1,
) -> List[Dict[str, Any]]:
    """
    Computes Accuracy-Rejection curve:
    Removes the top k% most uncertain pixels for k in rejection_rates,
    and recomputes flood IoU on the remaining valid pixels.

    Args:
        probs: Array of predicted probabilities.
        targets: Array of binary ground truth labels.
        uncertainties: Array of uncertainty values (e.g. predictive entropy).
        rejection_rates: List of percentages k (e.g. [0, 5, 10, ..., 50]).
        threshold: Decision threshold for flood classification.
        ignore_index: Value of ignored pixels.

    Returns:
        List of dicts with:
            - 'rejection_percent': k (0..50)
            - 'flood_iou': float
            - 'flood_f1': float
            - 'retained_pixels': int
            - 'total_pixels': int
            - 'retained_fraction': float
    """
    if rejection_rates is None:
        rejection_rates = list(range(0, 55, 5))

    p = np.asarray(probs, dtype=np.float32).ravel()
    y = np.asarray(targets, dtype=np.int32).ravel()
    u = np.asarray(uncertainties, dtype=np.float32).ravel()

    mask = (y != ignore_index) & (~np.isnan(p)) & (~np.isnan(u))
    p = p[mask]
    y = y[mask]
    u = u[mask]

    n_total = len(p)
    if n_total == 0:
        return []

    # Binarize predictions
    preds = (p >= threshold).astype(np.int8)
    tp_all = (preds == 1) & (y == 1)
    fp_all = (preds == 1) & (y == 0)
    fn_all = (preds == 0) & (y == 1)

    results = []

    for k in rejection_rates:
        if k == 0:
            retain_mask = np.ones(n_total, dtype=bool)
        elif k >= 100:
            retain_mask = np.zeros(n_total, dtype=bool)
        else:
            cutoff = np.percentile(u, 100.0 - k)
            retain_mask = (u < cutoff)

        n_retained = int(np.sum(retain_mask))
        if n_retained == 0:
            results.append({
                "rejection_percent": k,
                "flood_iou": 0.0,
                "flood_f1": 0.0,
                "retained_pixels": 0,
                "total_pixels": n_total,
                "retained_fraction": 0.0,
            })
            continue

        tp = int(np.sum(tp_all[retain_mask]))
        fp = int(np.sum(fp_all[retain_mask]))
        fn = int(np.sum(fn_all[retain_mask]))

        denom = tp + fp + fn
        iou = float(tp / denom) if denom > 0 else 0.0
        f1_denom = 2 * tp + fp + fn
        f1 = float(2 * tp / f1_denom) if f1_denom > 0 else 0.0

        results.append({
            "rejection_percent": k,
            "flood_iou": iou,
            "flood_f1": f1,
            "retained_pixels": n_retained,
            "total_pixels": n_total,
            "retained_fraction": float(n_retained / n_total),
        })

    return results


def compute_boundary_proximity(
    target_chips: List[np.ndarray],
    uncertainty_chips: List[np.ndarray],
    boundary_distance_px: int = 3,
    top_uncertainty_percentile: float = 90.0,
    ignore_index: int = -1,
) -> Dict[str, Any]:
    """
    Computes fraction of the top-10% most uncertain pixels lying within
    boundary_distance_px (3 pixels) of a ground-truth flood boundary,
    versus the fraction of all valid pixels within boundary_distance_px of a boundary.

    Args:
        target_chips: List of 2D target arrays (H, W).
        uncertainty_chips: List of 2D uncertainty arrays (H, W).
        boundary_distance_px: Distance threshold in pixels (default 3).
        top_uncertainty_percentile: Percentile threshold for uncertainty (default 90.0).
        ignore_index: Value to ignore.

    Returns:
        Dict with keys:
            - 'fraction_top10_near_boundary': float
            - 'fraction_all_near_boundary': float
            - 'proximity_ratio': float (fraction_top10 / fraction_all)
            - 'total_top10_pixels': int
            - 'total_valid_pixels': int
            - 'top10_near_count': int
            - 'all_near_count': int
    """
    all_u_valid = []
    chip_masks = []

    for t, u in zip(target_chips, uncertainty_chips):
        valid = (t != ignore_index) & (~np.isnan(u))
        all_u_valid.append(u[valid])

        # Compute ground truth flood boundary
        flood = (t == 1)
        if np.any(flood) and not np.all(flood):
            # Morphological boundary: dilation minus erosion
            dil = ndi.binary_dilation(flood)
            ero = ndi.binary_erosion(flood)
            boundary = dil ^ ero
            dist = ndi.distance_transform_edt(~boundary)
            near_boundary = (dist <= boundary_distance_px)
        else:
            near_boundary = np.zeros_like(flood, dtype=bool)

        chip_masks.append((valid, near_boundary, u))

    if not all_u_valid:
        return {
            "fraction_top10_near_boundary": 0.0,
            "fraction_all_near_boundary": 0.0,
            "proximity_ratio": 1.0,
            "total_top10_pixels": 0,
            "total_valid_pixels": 0,
            "top10_near_count": 0,
            "all_near_count": 0,
        }

    u_concat = np.concatenate(all_u_valid)
    cutoff = np.percentile(u_concat, top_uncertainty_percentile)

    total_valid = 0
    all_near_count = 0
    total_top10 = 0
    top10_near_count = 0

    for valid, near_boundary, u in chip_masks:
        total_valid += int(np.sum(valid))
        all_near_count += int(np.sum(valid & near_boundary))

        is_top10 = valid & (u >= cutoff)
        total_top10 += int(np.sum(is_top10))
        top10_near_count += int(np.sum(is_top10 & near_boundary))

    frac_top10 = float(top10_near_count / total_top10) if total_top10 > 0 else 0.0
    frac_all = float(all_near_count / total_valid) if total_valid > 0 else 0.0
    ratio = float(frac_top10 / frac_all) if frac_all > 0 else 1.0

    return {
        "fraction_top10_near_boundary": frac_top10,
        "fraction_all_near_boundary": frac_all,
        "proximity_ratio": ratio,
        "total_top10_pixels": total_top10,
        "total_valid_pixels": total_valid,
        "top10_near_count": top10_near_count,
        "all_near_count": all_near_count,
    }


def compute_error_detection_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    uncertainties: np.ndarray,
    threshold: float = 0.5,
    ignore_index: int = -1,
    subsample_size: int = 500_000,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes Error-detection AUROC and AUPRC (Average Precision)
    using reproducible subsampling.

    Error is defined as prediction != ground truth (positive class = misclassified).
    Uncertainty serves as the detector score.
    """
    p = np.asarray(probs, dtype=np.float32).ravel()
    y = np.asarray(targets, dtype=np.int32).ravel()
    u = np.asarray(uncertainties, dtype=np.float32).ravel()

    valid = (y != ignore_index) & (~np.isnan(p)) & (~np.isnan(u))
    p = p[valid]
    y = y[valid]
    u = u[valid]

    n_total = len(p)
    if n_total == 0:
        return {
            "auroc": 0.5,
            "auprc": 0.0,
            "baseline_auprc": 0.0,
            "sample_size": 0,
            "total_valid_pixels": 0,
            "error_pixels": 0,
            "error_rate": 0.0,
        }

    preds = (p >= threshold).astype(np.int32)
    errors = (preds != y).astype(np.int32)
    total_errors = int(np.sum(errors))
    error_rate = float(total_errors / n_total)

    # Subsample if requested and larger than sample size
    if n_total > subsample_size and subsample_size > 0:
        rng = np.random.RandomState(random_seed)
        sub_idx = rng.choice(n_total, size=subsample_size, replace=False)
        sub_errors = errors[sub_idx]
        sub_u = u[sub_idx]
        eval_sample_size = subsample_size
    else:
        sub_errors = errors
        sub_u = u
        eval_sample_size = n_total

    # Check for degenerate cases
    n_err = int(np.sum(sub_errors))
    if n_err == 0 or n_err == eval_sample_size:
        return {
            "auroc": 0.5,
            "auprc": float(n_err / eval_sample_size),
            "baseline_auprc": float(n_err / eval_sample_size),
            "sample_size": eval_sample_size,
            "total_valid_pixels": n_total,
            "error_pixels": total_errors,
            "error_rate": error_rate,
        }

    auroc = float(roc_auc_score(sub_errors, sub_u))
    auprc = float(average_precision_score(sub_errors, sub_u))
    baseline_auprc = float(n_err / eval_sample_size)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "baseline_auprc": baseline_auprc,
        "sample_size": eval_sample_size,
        "total_valid_pixels": n_total,
        "error_pixels": total_errors,
        "error_rate": error_rate,
        "random_seed": random_seed,
    }
