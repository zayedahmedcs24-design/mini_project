"""
Unit tests for uncertainty quantification metrics with synthetic probability maps:
- Probability ensembling and information theoretic metrics (Predictive Entropy, Expected Entropy, Mutual Information)
- MC Dropout detection check
- Error detection AUROC and AUPRC with reproducible sampling
- Accuracy-Rejection curve calculation and monotonicity
- ECE (10 bins) and Temperature Scaling optimization
- Flood boundary proximity analysis
"""

import pytest
import numpy as np
import torch
import torch.nn as nn

from src.floodmap.uncertainty.ensemble import (
    compute_uncertainty_maps,
    check_model_has_active_dropout,
    fit_temperature,
    apply_temperature,
    compute_accuracy_rejection_curve,
    compute_boundary_proximity,
    compute_error_detection_metrics,
)
from src.floodmap.uncertainty.calibration import compute_ece


class TestInformationTheoreticUncertainty:
    def test_shapes_and_bounds(self):
        # 3 ensemble members, 32x32 chips
        p1 = np.full((32, 32), 0.2, dtype=np.float32)
        p2 = np.full((32, 32), 0.5, dtype=np.float32)
        p3 = np.full((32, 32), 0.8, dtype=np.float32)

        res = compute_uncertainty_maps([p1, p2, p3])
        assert res["mean"].shape == (32, 32)
        assert res["pred_entropy"].shape == (32, 32)
        assert res["expected_entropy"].shape == (32, 32)
        assert res["mutual_info"].shape == (32, 32)

        assert np.all(res["mean"] >= 0.0) and np.all(res["mean"] <= 1.0)
        assert np.all(res["pred_entropy"] >= 0.0) and np.all(res["pred_entropy"] <= 1.0 + 1e-5)
        assert np.all(res["expected_entropy"] >= 0.0) and np.all(res["expected_entropy"] <= 1.0 + 1e-5)
        assert np.all(res["mutual_info"] >= 0.0) and np.all(res["mutual_info"] <= 1.0 + 1e-5)

    def test_identical_members_zero_mutual_info(self):
        # When all ensemble members predict identical probabilities, epistemic uncertainty (mutual info) is 0
        p = np.array([[0.1, 0.5], [0.9, 0.3]], dtype=np.float32)
        res = compute_uncertainty_maps([p, p, p])

        np.testing.assert_allclose(res["mean"], p, atol=1e-6)
        np.testing.assert_allclose(res["pred_entropy"], res["expected_entropy"], atol=1e-5)
        np.testing.assert_allclose(res["mutual_info"], 0.0, atol=1e-6)

    def test_disagreeing_members_positive_mutual_info(self):
        # Member 1 predicts 0.05, Member 2 predicts 0.95
        # High epistemic disagreement
        p1 = np.full((10, 10), 0.05, dtype=np.float32)
        p2 = np.full((10, 10), 0.95, dtype=np.float32)

        res = compute_uncertainty_maps([p1, p2])
        # Mean is 0.5, so predictive entropy is maximal (~1.0)
        assert pytest.approx(res["pred_entropy"][0, 0], abs=1e-3) == 1.0
        # Expected entropy is small (~0.286)
        assert res["expected_entropy"][0, 0] < 0.35
        # Mutual info is substantial (> 0.6)
        assert res["mutual_info"][0, 0] > 0.60


class TestModelDropoutCheck:
    def test_model_without_dropout(self):
        # Clean sequential model with no dropout
        model = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 1, 1),
        )
        res = check_model_has_active_dropout(model)
        assert res["has_dropout"] is False
        assert len(res["dropout_modules"]) == 0
        assert res["max_diff"] == 0.0

    def test_model_with_dropout(self):
        # Model with active dropout
        model = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.Dropout2d(p=0.5),
            nn.Conv2d(16, 1, 1),
        )
        res = check_model_has_active_dropout(model)
        assert res["has_dropout"] is True
        assert len(res["dropout_modules"]) == 1
        assert res["max_diff"] > 1e-4


class TestErrorDetectionAUROCAndAUPRC:
    def test_perfect_error_detection(self):
        # 10 pixels: 8 correct, 2 misclassified
        probs = np.array([0.9, 0.8, 0.85, 0.95, 0.1, 0.05, 0.15, 0.2, 0.9, 0.1])
        targets = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 1])
        # Predictions: [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
        # Errors at index 8 and 9
        # Assign highest uncertainty to errors
        uncertainty = np.array([0.1, 0.2, 0.15, 0.05, 0.1, 0.08, 0.12, 0.18, 0.95, 0.98])

        res = compute_error_detection_metrics(probs, targets, uncertainty, threshold=0.5)
        assert res["error_pixels"] == 2
        assert res["total_valid_pixels"] == 10
        assert pytest.approx(res["auroc"], abs=1e-5) == 1.0
        assert pytest.approx(res["auprc"], abs=1e-5) == 1.0

    def test_ignore_index_excluded(self):
        probs = np.array([0.9, 0.1, 0.9])
        targets = np.array([1, 0, -1])  # Third pixel ignored
        uncertainty = np.array([0.1, 0.1, 0.9])

        res = compute_error_detection_metrics(probs, targets, uncertainty, ignore_index=-1)
        assert res["total_valid_pixels"] == 2
        assert res["error_pixels"] == 0


class TestAccuracyRejectionCurve:
    def test_rejection_monotonic_improvement(self):
        # Synthetic scenario: 100 pixels
        # 80 correct pixels with low uncertainty in [0.0, 0.3]
        # 20 error pixels with high uncertainty in [0.7, 1.0]
        rng = np.random.RandomState(42)
        n = 100
        targets = np.ones(n, dtype=np.int32)
        targets[:20] = 1  # will be misclassified as 0
        targets[20:] = 1  # correctly classified as 1

        probs = np.ones(n, dtype=np.float32) * 0.9
        probs[:20] = 0.1  # false negatives (errors)

        uncertainty = rng.uniform(0.0, 0.3, size=n).astype(np.float32)
        uncertainty[:20] = rng.uniform(0.7, 1.0, size=20)  # errors have high uncertainty

        curve = compute_accuracy_rejection_curve(
            probs=probs,
            targets=targets,
            uncertainties=uncertainty,
            rejection_rates=[0, 10, 20, 30],
        )

        assert len(curve) == 4
        assert curve[0]["rejection_percent"] == 0
        # Initially IoU is 80 / (80 + 0 + 20) = 0.80
        assert pytest.approx(curve[0]["flood_iou"], abs=0.01) == 0.80
        # After rejecting 20% most uncertain pixels (all 20 errors removed!), IoU should reach 1.0
        assert pytest.approx(curve[2]["flood_iou"], abs=0.01) == 1.0


class TestTemperatureScalingAndCalibration:
    def test_temperature_scaling_optimization(self):
        # Generate overconfident probabilities
        # True logits drawn from N(0, 1), but model predicted logits scaled by 3.0
        rng = np.random.RandomState(42)
        true_z = rng.randn(2000) * 1.5
        true_p = 1.0 / (1.0 + np.exp(-true_z))
        targets = (rng.rand(2000) < true_p).astype(np.int32)

        # Model is 2.5x overconfident
        overconfident_z = true_z * 2.5
        pred_p = 1.0 / (1.0 + np.exp(-overconfident_z))

        # Initial ECE with 10 bins
        init_calib = compute_ece(pred_p, targets, num_bins=10)

        # Fit temperature on this validation set
        opt_t = fit_temperature(pred_p, targets)
        assert opt_t > 1.8  # Should recover approximately 2.5

        # Scaled probabilities
        scaled_p = apply_temperature(pred_p, opt_t)
        post_calib = compute_ece(scaled_p, targets, num_bins=10)

        # ECE should improve significantly
        assert post_calib["ece"] < init_calib["ece"]


class TestBoundaryProximityAnalysis:
    def test_boundary_proximity_synthetic_box(self):
        # 64x64 chip with a 20x20 square flood region in the center
        targets = np.zeros((64, 64), dtype=np.int32)
        targets[22:42, 22:42] = 1

        # Uncertainty is high (0.9) strictly within 3 pixels of the boundary, low (0.1) elsewhere
        from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
        flood = (targets == 1)
        dil = binary_dilation(flood)
        ero = binary_erosion(flood)
        boundary = dil ^ ero
        dist = distance_transform_edt(~boundary)
        near = (dist <= 3.0)

        uncertainty = np.full((64, 64), 0.1, dtype=np.float32)
        uncertainty[near] = 0.95

        res = compute_boundary_proximity(
            target_chips=[targets],
            uncertainty_chips=[uncertainty],
            boundary_distance_px=3,
            top_uncertainty_percentile=90.0,
        )

        assert res["fraction_top10_near_boundary"] > 0.85
        assert res["proximity_ratio"] > 1.5

    def test_boundary_proximity_dry_scene(self):
        # Scene with no water has no boundary, should handle gracefully
        targets = np.zeros((32, 32), dtype=np.int32)
        uncertainty = np.ones((32, 32), dtype=np.float32) * 0.2

        res = compute_boundary_proximity([targets], [uncertainty])
        assert res["top10_near_count"] == 0
        assert res["fraction_top10_near_boundary"] == 0.0
