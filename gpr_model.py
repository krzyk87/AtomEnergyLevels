"""
gpr_model.py

Gaussian Process Regression (GPR) for atomic energy level prediction.

A separate model family whose results are DIRECTLY comparable to the MLP and the
scikit-learn baselines: it reuses AtomicDataset, the existing train/val/test split
JSON, compute_metrics, save_predictions_excel and append_metrics_to_excel, and
reports predictions in physical cm⁻¹ through inverse_transform_target — exactly
like baseline_models.py (which this file mirrors).

What GPR adds over the other families is a calibrated *predictive uncertainty*:
each test prediction comes with a standard deviation, prediction intervals, and
calibration diagnostics (coverage, NLPD, error-vs-σ ranking).

Models:
    build_kernel(gpr_cfg, n_features) -> sklearn kernel
        ConstantKernel * BaseKernel(ARD or isotropic) + WhiteKernel.
        New kernels are one `elif` away.
    build_gpr(config, n_features)     -> unfitted GaussianProcessRegressor
    get_gpr_model_path(config)        -> saved_models/gpr_{elements}_{gpr_tag}_{tags}.pkl
    train_gpr_run(config)             -> (model_path, train_metrics, val_metrics)
    test_gpr_run(config, model_path, train_metrics=None, val_metrics=None) -> test metrics

GPR models ENERGY only — the multi-task gJ head is NN-only. See resolve_gpr_config()
for how single-task mode is established without changing which rows/columns the
dataset produces.

Author: Aga
"""

import os
import copy
import json
import time
from typing import Dict, Tuple, Optional, Any

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, Matern, RationalQuadratic, ConstantKernel, WhiteKernel,
)
from scipy.stats import norm, spearmanr

from AtomicDataset import AtomicDataset
from test_model import compute_metrics, print_metrics, save_predictions_excel
from utils import (
    get_experiment_tags,
    append_metrics_to_excel,
    _get_elements_str,
    get_gpr_tag,
    get_model_tag,
    load_split_info,
)


# ── Kernel / model factory ──────────────────────────────────────────────────────

def build_kernel(gpr_cfg, n_features: int):
    """
    Build the GPR covariance kernel from the gpr: config section.

    Kernel = ConstantKernel * BaseKernel(length_scale=[init]*n_features if ard
    else init) + WhiteKernel. The ConstantKernel is the signal variance (kernel
    amplitude); the WhiteKernel is the observation noise (in standardized-target
    units when normalize_y is on).

    New kernels are one `elif` away.
    """
    ls_bounds = tuple(gpr_cfg.length_scale_bounds)
    const_bounds = tuple(gpr_cfg.constant_value_bounds)
    noise_bounds = tuple(gpr_cfg.noise_level_bounds)
    ard = bool(gpr_cfg.get("ard", True))
    kernel_name = str(gpr_cfg.get("kernel", "matern")).lower()

    # ARD = one length-scale per input feature; isotropic = a single shared scale.
    ls_init = [float(gpr_cfg.length_scale_init)] * n_features if ard \
        else float(gpr_cfg.length_scale_init)

    if kernel_name == "rbf":
        base = RBF(length_scale=ls_init, length_scale_bounds=ls_bounds)
    elif kernel_name == "matern":
        base = Matern(length_scale=ls_init, length_scale_bounds=ls_bounds,
                      nu=float(gpr_cfg.get("matern_nu", 2.5)))
    elif kernel_name == "rational_quadratic":
        # sklearn's RationalQuadratic supports only a scalar length-scale (no ARD).
        if ard:
            print("  ⚠ kernel=rational_quadratic does not support ARD in scikit-learn; "
                  "using a single isotropic length-scale.")
        base = RationalQuadratic(
            length_scale=float(gpr_cfg.length_scale_init),
            length_scale_bounds=ls_bounds,
            alpha=1.0,
        )
    else:
        raise ValueError(
            f"Unknown gpr.kernel '{kernel_name}'. "
            "Choose from: rbf, matern, rational_quadratic."
        )

    const = ConstantKernel(constant_value=float(gpr_cfg.constant_value_init),
                           constant_value_bounds=const_bounds)
    noise = WhiteKernel(noise_level=float(gpr_cfg.noise_level_init),
                        noise_level_bounds=noise_bounds)
    return const * base + noise


def build_gpr(config, n_features: int) -> GaussianProcessRegressor:
    """Return an unfitted GaussianProcessRegressor configured from config.gpr."""
    gpr_cfg = config.gpr
    kernel = build_kernel(gpr_cfg, n_features)
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=int(gpr_cfg.get("n_restarts_optimizer", 10)),
        normalize_y=bool(gpr_cfg.get("normalize_y", True)),
        random_state=config.general.random_seed,
        # Noise is modelled explicitly by the WhiteKernel; keep alpha tiny for
        # numerical stability of the Cholesky factorisation only.
        alpha=1e-10,
    )


# ── Naming helpers ───────────────────────────────────────────────────────────────

def get_gpr_model_path(config) -> str:
    """
    Checkpoint filename for a GPR model.

    Format: saved_models/gpr_{elements}_{gpr_tag}_{tags}.pkl
    where gpr_tag is e.g. 'matern2.5-ard', 'rbf-iso', plus '-trval' when
    fit_on: train_val (see utils.get_gpr_tag). Analogous to
    get_baseline_model_path() in baseline_models.py.
    """
    elements_str = _get_elements_str(config)
    gpr_tag = get_gpr_tag(config)
    tags = get_experiment_tags(config)
    filename = f"gpr_{elements_str}_{gpr_tag}_{tags}.pkl"
    return os.path.join(config.logging.save_dir, filename)


def _sidecar_path(model_path: str) -> str:
    """Path of the JSON sidecar stored next to a GPR .pkl checkpoint."""
    base = model_path[:-4] if model_path.endswith(".pkl") else model_path
    return base + "_meta.json"


# ── Single-task resolution (GPR models energy only) ──────────────────────────────

def _load_energy_datasets(config, subsets=("train", "val")):
    """Build the requested AtomicDataset subsets sharing the train scalers."""
    train = AtomicDataset(config, subset="train")
    out = {"train": train}
    for s in subsets:
        if s == "train":
            continue
        out[s] = AtomicDataset(
            config, subset=s,
            scaler_features=train.scaler_features,
            scaler_target=train.scaler_target,
        )
    return out


def resolve_gpr_config(config, verbose: bool = True):
    """
    Establish single-task (energy-only) mode for GPR WITHOUT changing which
    rows/columns the dataset produces.

    The ideal is to turn multitask_gj OFF so the dataset builds no gJ arrays. But
    doing so can change the model inputs: when multitask is on, AtomicDataset
    force-adds the 'gj_features' group (lande_g_theoretical) to X. So we first
    VERIFY empirically that disabling multitask leaves X / y / indices (train
    subset) identical for the active config:

      - identical  → use a copy with multitask_gj=False (true single-task).
      - different  → keep multitask_gj as-is and simply IGNORE the gJ arrays, so
                     X / y / indices stay byte-for-byte identical to the NN run
                     (the whole point: GPR and NN must be directly comparable).

    Returns (config_to_use, single_task_mode: bool). gJ is never modelled by GPR
    either way; this only decides which config reproduces the NN's inputs exactly.
    """
    multitask_on = bool(config.training.get("multitask_gj", False))
    if not multitask_on:
        if verbose:
            print("  gJ is not modelled by GPR — config is already single-task (energy only).")
        return config, True

    # Build train subset both ways on deep-copied configs (AtomicDataset mutates
    # feature_groups when multitask is on, so never touch the caller's config).
    cfg_on = copy.deepcopy(config)
    cfg_off = copy.deepcopy(config)
    cfg_off.training.multitask_gj = False

    tr_on = AtomicDataset(cfg_on, subset="train")
    try:
        tr_off = AtomicDataset(cfg_off, subset="train")
    except Exception as exc:
        if verbose:
            print(f"  ⚠ Could not build a single-task dataset ({exc}); keeping "
                  "multitask_gj as-is and ignoring the gJ arrays.")
            print("  gJ is not modelled by GPR (energy only).")
        return cfg_on, False

    same_feats = (tr_on.get_feature_names() == tr_off.get_feature_names())
    same_idx = (list(tr_on.indices) == list(tr_off.indices))
    same_X = (tr_on.X.shape == tr_off.X.shape and np.allclose(tr_on.X, tr_off.X))
    same_y = (tr_on.y.shape == tr_off.y.shape and np.allclose(tr_on.y, tr_off.y))

    if same_feats and same_idx and same_X and same_y:
        if verbose:
            print("  ✓ Verified: disabling multitask_gj does NOT change X / y / indices "
                  "— running GPR in true single-task mode.")
            print("  gJ is not modelled by GPR (energy only).")
        return cfg_off, True

    if verbose:
        print("  ⚠ Disabling multitask_gj WOULD change the dataset "
              f"(features_equal={same_feats}, indices_equal={same_idx}, "
              f"X_equal={same_X}, y_equal={same_y}).")
        print("    → Keeping multitask_gj as-is and simply IGNORING the gJ arrays, so "
              "X / y / indices stay identical to the NN run.")
        print("  gJ is not modelled by GPR (energy only).")
    return cfg_on, False


def _maybe_standardize_features(config, X_train, *others):
    """
    If dataset.normalize_features is false, standardize features inside the GPR
    path (scaler fit on the TRAIN rows only) so ARD length-scales are meaningful.
    Deterministic given the train rows, so train and test paths agree.

    Returns the (possibly) transformed arrays in the same order:
    (X_train, *others).
    """
    if config.dataset.normalize_features:
        return (X_train, *others)
    print("  ⚠ normalize_features is false — ARD length-scales are only meaningful on "
          "standardized features, so standardizing inside the GPR path "
          "(scaler fit on train rows only).")
    scaler = StandardScaler().fit(X_train)
    return (scaler.transform(X_train), *[scaler.transform(o) for o in others])


# ── Learned-parameter extraction ─────────────────────────────────────────────────

def _extract_learned_params(fitted_kernel):
    """
    Walk a fitted composite kernel and pull out the learned
    (constant_value, length_scale(s), noise_level). Robust to the
    ConstantKernel * Base + WhiteKernel structure regardless of nesting.
    """
    constant = None
    length_scale = None
    noise = None
    stack = [fitted_kernel]
    while stack:
        k = stack.pop()
        if isinstance(k, WhiteKernel):
            noise = float(k.noise_level)
        elif isinstance(k, ConstantKernel):
            constant = float(k.constant_value)
        elif hasattr(k, "length_scale"):
            length_scale = k.length_scale
        for attr in ("k1", "k2"):
            if hasattr(k, attr):
                stack.append(getattr(k, attr))
    return constant, length_scale, noise


def _lengthscales_by_feature(length_scale, feature_names):
    """Map the learned length-scale(s) to feature names (isotropic → shared value)."""
    if length_scale is None:
        return {}
    arr = np.atleast_1d(np.asarray(length_scale, dtype=float))
    if arr.size == 1:
        # Isotropic: one shared length-scale across all features.
        return {name: float(arr[0]) for name in feature_names}
    return {name: float(v) for name, v in zip(feature_names, arr)}


# ── Training ──────────────────────────────────────────────────────────────────────

def train_gpr_run(config) -> Tuple[str, Dict[str, float], Dict[str, float]]:
    """
    Fit a GPR on the atomic energy data and save the model + a JSON sidecar.

    Mirrors train_baseline_run(): loads train/val AtomicDataset with the existing
    split, fits on the TRAIN rows (or train ∪ val when gpr.fit_on == 'train_val'),
    and reports metrics in cm⁻¹ via inverse_transform_target.

    Returns (model_path, train_metrics, val_metrics). When fit_on == 'train_val',
    val metrics are NaN (val is no longer held out) and the model tag carries
    '-trval'.
    """
    print(f"\nTraining GPR model ({get_gpr_tag(config)})")

    # Establish single-task mode (energy only) without changing the dataset.
    cfg, single_task = resolve_gpr_config(config, verbose=True)

    if cfg.dataset.get("use_sample_weights", False):
        print("  ⚠ use_sample_weights is true, but scikit-learn GPR does not support "
              "sample weights — ignoring them.")

    print("Loading datasets...")
    ds = _load_energy_datasets(cfg, subsets=("train", "val"))
    train_ds, val_ds = ds["train"], ds["val"]

    X_train, y_train = train_ds.X, train_ds.y       # y in target space (cm⁻¹ binding/…)
    X_val, y_val = val_ds.X, val_ds.y
    X_train, X_val = _maybe_standardize_features(cfg, X_train, X_val)

    n_features = X_train.shape[1]
    feature_names = train_ds.get_feature_names()
    print(f"  Train samples : {len(X_train)}, features: {n_features}")
    print(f"  Val   samples : {len(X_val)}")

    # ── Assemble the fit set (train or train ∪ val) ──────────────────────────────
    fit_on = str(cfg.gpr.get("fit_on", "train")).lower()
    if fit_on == "train_val":
        X_fit = np.vstack([X_train, X_val])
        y_fit = np.vstack([y_train, y_val])
        print(f"  fit_on = train_val → fitting on train ∪ val ({len(X_fit)} rows); "
              "val metrics will be reported as NaN.")
    else:
        X_fit, y_fit = X_train, y_train

    # ── Fit (timed) ──────────────────────────────────────────────────────────────
    model = build_gpr(cfg, n_features)
    print(f"Fitting GPR (kernel={cfg.gpr.kernel}, ard={cfg.gpr.ard}, "
          f"restarts={cfg.gpr.n_restarts_optimizer})...")
    t0 = time.time()
    model.fit(X_fit, y_fit.ravel())
    fit_time = time.time() - t0
    print(f"  Done in {fit_time:.1f}s.")
    print(f"  Fitted kernel: {model.kernel_}")
    print(f"  Log marginal likelihood: {model.log_marginal_likelihood_value_:.3f}")

    # ── Metrics in cm⁻¹ ──────────────────────────────────────────────────────────
    train_preds_cm = train_ds.inverse_transform_target(model.predict(X_train).reshape(-1, 1))
    train_targets_cm = train_ds.inverse_transform_target(y_train)
    train_metrics = compute_metrics(train_preds_cm, train_targets_cm)

    if fit_on == "train_val":
        val_metrics = {k: float("nan") for k in train_metrics}
    else:
        val_preds_cm = val_ds.inverse_transform_target(model.predict(X_val).reshape(-1, 1))
        val_targets_cm = val_ds.inverse_transform_target(y_val)
        val_metrics = compute_metrics(val_preds_cm, val_targets_cm)

    print(f"  Train MAE: {train_metrics['mae']:.2f} cm⁻¹")
    if fit_on == "train_val":
        print("  Val   MAE: NaN (val folded into the training set)")
    else:
        print(f"  Val   MAE: {val_metrics['mae']:.2f} cm⁻¹  |  R²: {val_metrics['r2']:.4f}")

    # ── Save model + sidecar JSON ─────────────────────────────────────────────────
    os.makedirs(cfg.logging.save_dir, exist_ok=True)
    model_path = get_gpr_model_path(cfg)
    joblib.dump(model, model_path)
    print(f"  Saved model to: {model_path}")

    constant, length_scale, noise = _extract_learned_params(model.kernel_)
    split_file, split_hash = load_split_info(train_ds._get_split_file_path())
    sidecar = {
        "model_tag": get_model_tag(cfg, "gpr"),
        "fitted_kernel": str(model.kernel_),
        "log_marginal_likelihood": float(model.log_marginal_likelihood_value_),
        "constant_value": constant,
        "noise_level": noise,
        "length_scales": _lengthscales_by_feature(length_scale, feature_names),
        "feature_names": list(feature_names),
        "n_features": int(n_features),
        "split_file": split_file,
        "split_hash": split_hash,
        "fit_on": fit_on,
        "fit_time_s": float(fit_time),
        "single_task_mode": bool(single_task),
        "gpr_config": json.loads(json.dumps(
            dict(cfg.gpr), default=lambda o: list(o) if hasattr(o, "__iter__") else str(o))),
    }
    sidecar_path = _sidecar_path(model_path)
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)
    print(f"  Saved GPR metadata to: {sidecar_path}")

    return model_path, train_metrics, val_metrics


# ── Uncertainty helpers ─────────────────────────────────────────────────────────

def _predict_with_uncertainty(model, X, dataset, z):
    """
    Predict mean + prediction interval and convert to cm⁻¹ THROUGH
    inverse_transform_target (never by hand): the binding-energy transform flips
    the order (level = E_ion − y) and log/inverse targets are nonlinear, so the
    cm⁻¹ interval is taken as min/max of the transformed bounds and is asymmetric.

    Returns a dict with target-space (mu_t, sigma_t) and cm⁻¹ (mean_cm, lower_cm,
    upper_cm, std_cm) arrays; std_cm = (upper − lower) / (2z) is the effective
    std in cm⁻¹.
    """
    mu_t, sigma_t = model.predict(X, return_std=True)
    mu_t = mu_t.ravel()
    sigma_t = sigma_t.ravel()

    mean_cm = dataset.inverse_transform_target(mu_t.reshape(-1, 1)).ravel()
    lo_raw = dataset.inverse_transform_target((mu_t - z * sigma_t).reshape(-1, 1)).ravel()
    hi_raw = dataset.inverse_transform_target((mu_t + z * sigma_t).reshape(-1, 1)).ravel()
    lower_cm = np.minimum(lo_raw, hi_raw)
    upper_cm = np.maximum(lo_raw, hi_raw)
    std_cm = (upper_cm - lower_cm) / (2.0 * z)

    return {
        "mu_t": mu_t, "sigma_t": sigma_t,
        "mean_cm": mean_cm, "lower_cm": lower_cm, "upper_cm": upper_cm, "std_cm": std_cm,
    }


def _uncertainty_metrics(pred, y_true_t, targets_cm, z):
    """
    Calibration / sharpness diagnostics. Coverage and NLPD are computed in the
    (Gaussian) target space; monotonicity of inverse_transform_target makes
    target-space coverage identical to cm⁻¹-interval coverage. The error-vs-σ
    ranking uses cm⁻¹ magnitudes (the units the headline metrics are reported in).
    """
    mu_t, sigma_t = pred["mu_t"], pred["sigma_t"]
    std_cm = pred["std_cm"]
    y_true_t = np.asarray(y_true_t).ravel()

    safe_sigma = np.where(sigma_t > 0, sigma_t, 1e-12)
    resid = (y_true_t - mu_t) / safe_sigma

    nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * safe_sigma ** 2) + 0.5 * resid ** 2))

    abs_err_cm = np.abs(pred["mean_cm"] - np.asarray(targets_cm).ravel())
    if np.std(std_cm) > 0 and np.std(abs_err_cm) > 0:
        rho = float(spearmanr(abs_err_cm, std_cm).correlation)
    else:
        rho = float("nan")

    return {
        "mean_pred_std": float(np.mean(std_cm)),
        "median_pred_std": float(np.median(std_cm)),
        "coverage_1sigma": float(np.mean(np.abs(resid) <= 1.0)),
        "coverage_2sigma": float(np.mean(np.abs(resid) <= 2.0)),
        "coverage_ci": float(np.mean(np.abs(resid) <= z)),
        "nlpd": nlpd,
        "spearman_abs_err_vs_std": rho,
    }


def _save_uncertainty_plot(targets_cm, pred, z, conf_pct, out_path):
    """Parity plot with ±z·σ error bars and an |error| vs σ scatter (one PNG)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  ⚠ Could not import matplotlib ({exc}); skipping uncertainty plot.")
        return None

    true = np.asarray(targets_cm).ravel()
    mean_cm = pred["mean_cm"]
    std_cm = pred["std_cm"]
    abs_err = np.abs(mean_cm - true)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.errorbar(true, mean_cm, yerr=z * std_cm, fmt="o", ms=3, elinewidth=0.7,
                alpha=0.6, capsize=2, color="#1a4a8a", ecolor="#8aa8d0")
    lo = float(min(true.min(), mean_cm.min()))
    hi = float(max(true.max(), mean_cm.max()))
    ax.plot([lo, hi], [lo, hi], "--", color="#555", lw=1)
    ax.set_xlabel("True level (cm⁻¹)")
    ax.set_ylabel("Predicted level (cm⁻¹)")
    ax.set_title(f"Parity with ±{conf_pct:.0f}% prediction interval")

    ax = axes[1]
    ax.scatter(std_cm, abs_err, s=14, alpha=0.6, color="#1a6b3a")
    ax.set_xlabel("Predicted σ (cm⁻¹)")
    ax.set_ylabel("|error| (cm⁻¹)")
    ax.set_title("Absolute error vs predicted σ")

    fig.tight_layout()
    try:
        fig.savefig(out_path, dpi=130)
        print(f"  Saved uncertainty plot to: {out_path}")
    except Exception as exc:
        print(f"  ⚠ Could not save uncertainty plot ({exc}).")
        out_path = None
    finally:
        plt.close(fig)
    return out_path


# ── Length-scale report ───────────────────────────────────────────────────────────

def save_gpr_lengthscales(config, sidecar: dict):
    """
    Append the learned ARD length-scales to results/gpr_lengthscales_{elements}.xlsx.

    One row per feature: feature, length_scale, relevance (1/length_scale), rank
    (1 = most relevant / shortest length-scale), plus the run tag as a column so
    multiple runs can be compared in the same sheet. A short length-scale means the
    model is sensitive to that feature.
    """
    import pandas as pd
    from datetime import datetime

    ls_map = sidecar.get("length_scales", {})
    if not ls_map:
        print("  ⚠ No length-scales available to save (kernel has no length_scale).")
        return

    elements_str = _get_elements_str(config)
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"gpr_lengthscales_{elements_str}.xlsx")
    sheet_name = "lengthscales"

    run_tag = sidecar.get("model_tag", get_model_tag(config, "gpr"))
    rows = []
    for feat, ls in ls_map.items():
        rows.append({
            "feature": feat,
            "length_scale": float(ls),
            "relevance": (1.0 / float(ls)) if ls not in (0, None) else float("nan"),
            "run_tag": run_tag,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
    run_df = pd.DataFrame(rows)
    # Rank within this run: shortest length-scale (highest relevance) = rank 1.
    run_df["rank"] = run_df["length_scale"].rank(method="min").astype(int)
    run_df = run_df[["feature", "length_scale", "relevance", "rank", "run_tag", "timestamp"]]
    run_df = run_df.sort_values("rank").reset_index(drop=True)

    if os.path.exists(out_path):
        try:
            existing = pd.read_excel(out_path, sheet_name=sheet_name)
            combined = pd.concat([existing, run_df], ignore_index=True)
        except Exception:
            combined = run_df
    else:
        combined = run_df

    try:
        if os.path.exists(out_path):
            with pd.ExcelWriter(out_path, engine="openpyxl", mode="a",
                                if_sheet_exists="replace") as writer:
                combined.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                combined.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"  Saved {len(run_df)} length-scales to: {out_path} (run_tag={run_tag})")
    except Exception as exc:
        fallback = out_path.replace(".xlsx", ".csv")
        combined.to_csv(fallback, index=False)
        print(f"  ⚠ Could not write Excel ({exc}). Saved length-scales to {fallback}.")


# ── Testing ─────────────────────────────────────────────────────────────────────

def test_gpr_run(
    config,
    model_path: str,
    train_metrics: Optional[Dict[str, float]] = None,
    val_metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a fitted GPR on the test set.

    Mirrors test_baseline_run() — appends a prediction column (plus Std / Lower /
    Upper interval columns) to predictions_{elements}.xlsx and a metrics row to
    results_{elements}.xlsx — and adds the GPR uncertainty diagnostics.

    Returns the test-metrics dict (energy metrics + uncertainty metrics).
    """
    print("\nEvaluating GPR model on test set...")

    cfg, _single_task = resolve_gpr_config(config, verbose=False)

    ds = _load_energy_datasets(cfg, subsets=("train", "test"))
    train_ds, test_ds = ds["train"], ds["test"]
    X_train = train_ds.X
    X_test, y_test = test_ds.X, test_ds.y
    X_train, X_test = _maybe_standardize_features(cfg, X_train, X_test)

    model = joblib.load(model_path)

    conf = float(cfg.gpr.get("confidence_level", 0.95))
    conf_pct = conf * 100.0
    z = float(norm.ppf(0.5 + conf / 2.0))  # two-sided z for the requested CI

    pred = _predict_with_uncertainty(model, X_test, test_ds, z)
    targets_cm = test_ds.inverse_transform_target(y_test).ravel()

    # Energy metrics (cm⁻¹) + uncertainty diagnostics.
    test_metrics = compute_metrics(pred["mean_cm"], targets_cm)
    unc = _uncertainty_metrics(pred, y_test, targets_cm, z)
    test_metrics.update(unc)

    print_metrics(test_metrics)
    print("GPR PREDICTIVE UNCERTAINTY")
    print("=" * 60)
    print(f"Mean predicted σ:                {unc['mean_pred_std']:>12.2f} cm⁻¹")
    print(f"Median predicted σ:              {unc['median_pred_std']:>12.2f} cm⁻¹")
    print(f"Coverage ±1σ  (ideal ≈ 0.68):    {unc['coverage_1sigma']:>12.3f}")
    print(f"Coverage ±2σ  (ideal ≈ 0.95):    {unc['coverage_2sigma']:>12.3f}")
    print(f"Coverage {conf_pct:.0f}% CI:                {unc['coverage_ci']:>12.3f}")
    print(f"NLPD (target space, lower=better): {unc['nlpd']:>10.3f}")
    print(f"Spearman(|err|, σ):              {unc['spearman_abs_err_vs_std']:>12.3f}")
    print("=" * 60 + "\n")

    # Load fit metadata (kernel string, LML, noise, fit time) from the sidecar.
    sidecar = {}
    sidecar_path = _sidecar_path(model_path)
    if os.path.exists(sidecar_path):
        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                sidecar = json.load(f)
        except Exception:
            sidecar = {}

    gpr_tag = get_model_tag(cfg, "gpr")
    split_file, split_hash = load_split_info(train_ds._get_split_file_path())

    # ── Predictions sheet: mean + interval columns ───────────────────────────────
    ci_label = f"{conf_pct:.0f}"
    extra_columns = {
        "Std": pred["std_cm"],
        f"Lower{ci_label}": pred["lower_cm"],
        f"Upper{ci_label}": pred["upper_cm"],
    }
    save_predictions_excel(
        pred["mean_cm"].reshape(-1, 1), targets_cm.reshape(-1, 1), test_ds, cfg,
        model_tag=gpr_tag, extra_columns=extra_columns,
    )

    # ── Metrics sheet ─────────────────────────────────────────────────────────────
    features_info = {
        "n_features": test_ds.get_input_dim(),
        "feature_names": test_ds.get_feature_names(),
        "target_column": test_ds.target_column,
    }
    gpr_info = {
        "gpr_kernel": cfg.gpr.get("kernel"),
        "gpr_ard": bool(cfg.gpr.get("ard", True)),
        "gpr_fit_on": str(cfg.gpr.get("fit_on", "train")),
        "gpr_n_restarts": int(cfg.gpr.get("n_restarts_optimizer", 10)),
        "gpr_fitted_kernel": sidecar.get("fitted_kernel", str(getattr(model, "kernel_", ""))),
        "gpr_log_marginal_likelihood": sidecar.get(
            "log_marginal_likelihood", float(getattr(model, "log_marginal_likelihood_value_", float("nan")))),
        "gpr_noise_level": sidecar.get("noise_level"),
        "fit_time_s": sidecar.get("fit_time_s"),
    }
    append_metrics_to_excel(
        cfg, test_metrics=test_metrics,
        train_metrics=train_metrics, val_metrics=val_metrics,
        features=features_info,
        model_family="gpr", model_tag=gpr_tag,
        split_file=split_file, split_hash=split_hash,
        gpr_info=gpr_info,
    )

    # ── Length-scale report ─────────────────────────────────────────────────────
    if cfg.gpr.get("save_lengthscales", True):
        if not sidecar.get("length_scales"):
            # Reconstruct from the loaded model if the sidecar is absent/old.
            _, ls, _ = _extract_learned_params(model.kernel_)
            sidecar = dict(sidecar)
            sidecar["length_scales"] = _lengthscales_by_feature(ls, test_ds.get_feature_names())
            sidecar.setdefault("model_tag", gpr_tag)
        save_gpr_lengthscales(cfg, sidecar)

    # ── Diagnostic plot (next to the predictions file, tagged with the run) ───────
    plot_path = os.path.join(
        "results", f"gpr_uncertainty_{_get_elements_str(cfg)}_{gpr_tag}_"
                   f"{get_experiment_tags(cfg)}.png")
    _save_uncertainty_plot(targets_cm, pred, z, conf_pct, plot_path)

    return test_metrics
