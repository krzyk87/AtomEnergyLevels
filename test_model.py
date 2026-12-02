"""
test_model.py

Testing and evaluation script for atomic energy level prediction.

This module:
1. Loads a trained model
2. Evaluates it on the test set
3. Computes performance metrics
4. Saves predictions for analysis

Evaluation metrics:
- MSE: Mean Squared Error (average of squared errors)
- RMSE: Root Mean Squared Error (in original units: cm⁻¹)
- MAE: Mean Absolute Error (average absolute difference)
- R²: Coefficient of determination (0-1, higher is better)
- MAPE: Mean Absolute Percentage Error (percentage accuracy)

Author: Aga
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from typing import Dict, Any
import os

from AtomicDataset import AtomicDataset
from AtomicModel import create_model
from utils import (load_checkpoint, get_model_name_from_config,
                   append_metrics_to_excel, _get_elements_str, get_experiment_tags,
                   get_model_tag, load_split_info)


def compute_metrics(
    predictions: np.ndarray, 
    targets: np.ndarray
) -> Dict[str, float]:
    """
    Compute evaluation metrics for regression.
    
    Args:
        predictions: Model predictions (shape: [n_samples, 1])
        targets: True values (shape: [n_samples, 1])
    
    Returns:
        Dictionary of metrics
    """
    # Flatten arrays
    pred = predictions.flatten()
    true = targets.flatten()
    
    # Mean Squared Error: average of (prediction - target)²
    # Heavily penalizes large errors
    mse = np.mean((pred - true) ** 2)
    
    # Root Mean Squared Error: sqrt(MSE)
    # In the same units as the target (cm⁻¹)
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error: average of |prediction - target|
    # More interpretable, less sensitive to outliers
    mae = np.mean(np.abs(pred - true))

    # Median Absolute Error: robust to outliers
    # Reports the 'typical' error, not skewed by worst-case predictions
    median_ae = float(np.median(np.abs(pred - true)))
    
    # R² (R-squared): proportion of variance explained
    # 1.0 = perfect predictions
    # 0.0 = predictions no better than mean
    # < 0 = predictions worse than mean
    ss_tot = np.sum((true - np.mean(true)) ** 2)  # Total variance
    ss_res = np.sum((true - pred) ** 2)            # Residual variance
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # Mean Absolute Percentage Error: average of |error / target| * 100
    # Gives error as a percentage
    # Avoid division by zero for very small targets
    epsilon = 1e-8
    mape = np.mean(np.abs((true - pred) / (true + epsilon))) * 100
    
    # Maximum error: worst single prediction
    max_error = np.max(np.abs(pred - true))
    
    metrics = {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'median_ae': median_ae,  # add this
        'r2': float(r2),
        'mape': float(mape),
        'max_error': float(max_error)
    }
    
    return metrics


def test_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    test_dataset: AtomicDataset,
    config=None,
) -> tuple:
    """
    Evaluate model on test set.

    Single-task mode (multitask_gj=False):
        Returns: (metrics, predictions_cm, targets_cm, None)
        - metrics:        energy metrics dict
        - predictions_cm: energy predictions in original units (cm⁻¹)
        - targets_cm:     energy targets in original units (cm⁻¹)
        - gj_results:     None

    Multi-task mode (multitask_gj=True):
        Returns: (metrics, predictions_cm, targets_cm, gj_results)
        - gj_results: dict with keys
            'gj_predicted' (N,), 'gj_observed' (N,), 'gj_mask' (N,), 'metrics' dict

    Args:
        model:       Trained neural network
        test_loader: DataLoader for test data
        device:      CPU or GPU
        test_dataset: Test dataset (for inverse transform)
        config:      Config object (needed to detect multitask_gj)
    """
    # Set model to evaluation mode (disables dropout; batch norm uses running stats)
    model.eval()

    is_multitask = (config is not None) and config.training.get('multitask_gj', False)

    all_predictions = []    # energy predictions
    all_targets     = []    # energy targets
    all_gj_preds    = []    # gJ predictions  (multitask only)
    all_gj_targets  = []    # gJ true values  (multitask only)
    all_gj_masks    = []    # gJ mask         (multitask only)

    print("Evaluating on test set...")

    # No gradient computation needed for evaluation
    with torch.no_grad():
        for batch in test_loader:
            if is_multitask:
                features, targets_energy, targets_gj, gj_mask = batch
                features       = features.to(device)
                targets_energy = targets_energy.to(device)

                pred_energy, pred_gj = model(features)

                all_predictions.append(pred_energy.cpu().numpy())
                all_targets.append(targets_energy.cpu().numpy())
                all_gj_preds.append(pred_gj.cpu().numpy())
                all_gj_targets.append(targets_gj.numpy())
                all_gj_masks.append(gj_mask.numpy())

            else:
                features, targets = batch
                features = features.to(device)
                targets  = targets.to(device)

                predictions = model(features)
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

    # Combine all batches
    predictions = np.concatenate(all_predictions)
    targets     = np.concatenate(all_targets)

    # Convert energy predictions back to original scale (undo scaler + any target transform)
    predictions_cm = test_dataset.inverse_transform_target(predictions)
    targets_cm     = test_dataset.inverse_transform_target(targets)

    # Compute energy metrics
    metrics = compute_metrics(predictions_cm, targets_cm)

    # Build gJ results dict (multitask only)
    gj_results = None
    if is_multitask and all_gj_preds:
        gj_pred_all   = np.concatenate(all_gj_preds).flatten()    # (N,) model output
        gj_target_all = np.concatenate(all_gj_targets).flatten()   # (N,) stored target
        gj_mask_all   = np.concatenate(all_gj_masks).flatten()     # (N,)

        # Recover the physical obs_gj scale for BOTH predictions and targets.
        # In 'residual' mode the model predicts (obs_gj − calc_gj) AND the stored
        # target is that same residual, so inverse_transform_gj adds the Cowan
        # calc_gj baseline back to each; in 'raw' mode it is the identity.
        # Applying it to the target too is the piece that was missing — otherwise
        # gj_observed (and the gJ metrics) stayed in residual space.
        gj_pred_all = test_dataset.inverse_transform_gj(gj_pred_all)
        gj_obs_all  = test_dataset.inverse_transform_gj(gj_target_all)

        observed = gj_mask_all == 1.0
        n_observed = int(observed.sum())

        # Unobserved rows carry no experimental gJ; report NaN rather than the
        # restored fill value (0 + calc_gj) so the saved column is unambiguous.
        gj_obs_all = gj_obs_all.copy()
        gj_obs_all[~observed] = np.nan

        if n_observed > 0:
            # Compute gJ metrics on observed rows only, in obs_gj scale.
            gj_metrics = compute_metrics(
                gj_pred_all[observed].reshape(-1, 1),
                gj_obs_all[observed].reshape(-1, 1)
            )
        else:
            gj_metrics = {}

        gj_results = {
            'gj_predicted': gj_pred_all,
            'gj_observed':  gj_obs_all,
            'gj_mask':      gj_mask_all,
            'metrics':      gj_metrics,
            'n_observed':   n_observed,
        }

    return metrics, predictions_cm, targets_cm, gj_results


def save_predictions(
    predictions: np.ndarray,
    targets: np.ndarray,
    test_dataset: AtomicDataset,
    save_path: str = "predictions.csv"
):
    """
    Save predictions to CSV for analysis.
    
    This creates a file with:
    - True energy levels
    - Predicted energy levels
    - Absolute error
    - Percentage error
    - Feature values
    
    Args:
        predictions: Model predictions
        targets: True values
        test_dataset: Test dataset
        save_path: Where to save the CSV
    """
    # Get feature values for test samples
    feature_names = test_dataset.get_feature_names()
    X_test = test_dataset.df.loc[test_dataset.indices, feature_names]
    
    # Create results dataframe
    results = pd.DataFrame({
        'True_Energy_cm-1': targets.flatten(),
        'Predicted_Energy_cm-1': predictions.flatten(),
        'Absolute_Error_cm-1': np.abs(targets - predictions).flatten(),
        'Percentage_Error': (np.abs(targets - predictions) / (targets + 1e-8) * 100).flatten()
    })
    
    # Add feature columns
    for col in feature_names:
        results[col] = X_test[col].values
    
    # Add configuration and term info if available
    if 'Configuration' in test_dataset.df.columns:
        results['Configuration'] = test_dataset.df.loc[test_dataset.indices, 'Configuration'].values
    if 'Term' in test_dataset.df.columns:
        results['Term'] = test_dataset.df.loc[test_dataset.indices, 'Term'].values
    
    # Sort by absolute error (worst predictions first)
    results = results.sort_values('True_Energy_cm-1', ascending=True)
    
    # Save to CSV
    results.to_csv(save_path, index=False)
    print(f"\nSaved predictions to {save_path}")


def save_predictions_excel(
    predictions: np.ndarray,
    targets: np.ndarray,
    test_dataset: AtomicDataset,
    config,
    gj_results=None,
    model_tag=None,
    extra_columns=None,
):
    """
    Append a prediction column for the current run to results/predictions_{element}.xlsx.

    On the first run the file is created with fixed identifier/feature columns and
    True_Energy_cm-1.  Every subsequent run adds one new column named
    'Predicted_{model_tag}_{tags}_ev{max_valence_electrons}' (model_tag omitted for
    legacy callers that pass none), joined on the stable original DataFrame index so
    row order is never disturbed.

    Including model_tag in the column name is what lets a GPR (or baseline) run with
    the SAME target/weight tags as an NN run add its own column instead of being
    silently dropped by the "only add columns not already present" merge. If a
    column name still collides, a '_runK' suffix (next free K) is appended to ALL
    of this run's per-run columns (and a ⚠ is printed) rather than skipping silently.

    Args:
        predictions:   Model predictions in cm⁻¹ (after inverse transform)
        targets:       True values in cm⁻¹ (after inverse transform)
        test_dataset:  Test AtomicDataset (provides df, indices, feature names)
        config:        OmegaConf config
        gj_results:    optional multi-task gJ results (NN only)
        model_tag:     short model-identity tag inserted into the column names
                       (see utils.get_model_tag). None keeps the legacy naming.
        extra_columns: optional {prefix: 1-D array} of extra per-run columns, each
                       written as '{prefix}_{model_tag}_{tags}_ev{n}' aligned to
                       `predictions` (used by GPR for Std / Lower / Upper).
    """
    elements_str = _get_elements_str(config)
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"predictions_{elements_str}.xlsx")
    sheet_name = "predictions"

    max_val_e = config.dataset.get("max_valence_electrons", 1)
    tags = get_experiment_tags(config)
    # Suffix shared by every per-run column of this run.
    suffix = f"{model_tag}_{tags}_ev{max_val_e}" if model_tag else f"{tags}_ev{max_val_e}"
    pred_col = f"Predicted_{suffix}"

    feature_names = test_dataset.get_feature_names()
    indices = list(test_dataset.indices)

    # --- Build the current-run dataframe ---
    run_df = pd.DataFrame()
    run_df["_df_index"] = indices  # stable join key (fixed by JSON split file)

    for col in ["Configuration", "Term"]:
        if col in test_dataset.df.columns:
            run_df[col] = test_dataset.df.loc[indices, col].values

    for col in feature_names:
        run_df[col] = test_dataset.df.loc[indices, col].values

    run_df["True_Energy_cm-1"] = targets.flatten()
    run_df[pred_col] = predictions.flatten()

    # Per-run columns are the ones named with this run's suffix — they are the ones
    # that may need a _runK bump on collision. Ground-truth columns (True_Energy_cm-1,
    # gj_observed, gj_mask, features, identifiers) are shared and never bumped.
    per_run_cols = [pred_col]

    # Extra per-run columns (GPR uncertainty: Std / Lower / Upper).
    if extra_columns:
        for prefix, arr in extra_columns.items():
            col = f"{prefix}_{suffix}"
            run_df[col] = np.asarray(arr).flatten()
            per_run_cols.append(col)

    # Append gJ columns when running in multi-task mode. gj_observed / gj_mask are
    # run-independent ground truth (written once, like True_Energy_cm-1); the gJ
    # prediction is per-run — named with the model tags exactly like the energy
    # prediction column — so each test session adds its own gj column rather than
    # overwriting a shared one.
    gj_pred_col = None
    if gj_results is not None:
        gj_pred_col = f"gj_Predicted_{suffix}"
        run_df[gj_pred_col]   = gj_results["gj_predicted"]
        run_df["gj_observed"] = gj_results["gj_observed"]
        run_df["gj_mask"]     = gj_results["gj_mask"].astype(int)  # 1=observed, 0=missing
        per_run_cols.append(gj_pred_col)

    run_df = run_df.sort_values("True_Energy_cm-1", ascending=True).reset_index(drop=True)

    # --- Merge with existing file or create fresh ---
    if os.path.exists(results_path):
        try:
            existing_df = pd.read_excel(results_path, sheet_name=sheet_name)

            # Collision handling: if any per-run column already exists, bump ALL of
            # this run's per-run columns by the same '_runK' (next free K) so they
            # stay aligned, and warn — never skip a column silently.
            if any(c in existing_df.columns for c in per_run_cols):
                k = 2
                while any(f"{c}_run{k}" in existing_df.columns for c in per_run_cols):
                    k += 1
                rename_map = {c: f"{c}_run{k}" for c in per_run_cols}
                print(f"  ⚠ Prediction column(s) already present; appending '_run{k}' "
                      f"to this run's columns to avoid overwrite: "
                      f"{list(rename_map.values())}")
                run_df = run_df.rename(columns=rename_map)
                per_run_cols = [rename_map[c] for c in per_run_cols]

            # Bring in every column this run produced that the file does not already
            # have: the (possibly bumped) per-run columns and — the first time a
            # multi-task run is recorded — the gj_observed / gj_mask ground-truth
            # columns. Columns already present are left untouched.
            new_cols = [c for c in run_df.columns
                        if c != "_df_index" and c not in existing_df.columns]
            combined_df = existing_df.merge(
                run_df[["_df_index"] + new_cols],
                on="_df_index",
                how="left",
            )
        except Exception:
            combined_df = run_df
    else:
        combined_df = run_df

    # --- Write back ---
    try:
        if os.path.exists(results_path):
            with pd.ExcelWriter(results_path, engine="openpyxl", mode="a",
                                if_sheet_exists="replace") as writer:
                combined_df.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            with pd.ExcelWriter(results_path, engine="openpyxl") as writer:
                combined_df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"Appended prediction column(s) {per_run_cols} to {results_path}")
    except Exception as exc:
        fallback = results_path.replace(".xlsx", "_predictions.csv")
        combined_df.to_csv(fallback, index=False)
        print(f"Warning: could not write Excel ({exc}). Saved to {fallback} instead.")


def print_metrics(metrics: Dict[str, float], gj_results=None):
    """
    Print evaluation metrics in a formatted way.

    Args:
        metrics:    Energy metrics dict (from compute_metrics)
        gj_results: Optional dict returned by test_model in multi-task mode.
                    When provided, a second gJ section is printed below the energy section.
    """
    print("\n" + "="*60)
    print("TEST SET PERFORMANCE")
    print("="*60)
    print(f"Mean Squared Error (MSE):        {metrics['mse']:>12.2f}")
    print(f"Root Mean Squared Error (RMSE):  {metrics['rmse']:>12.2f} cm⁻¹")
    print(f"Mean Absolute Error (MAE):       {metrics['mae']:>12.2f} cm⁻¹")
    print(f"Median Absolute Error:           {metrics['median_ae']:>12.2f} cm⁻¹")
    print(f"R² Score:                        {metrics['r2']:>12.4f}")
    print(f"Mean Absolute % Error (MAPE):    {metrics['mape']:>12.2f}%")
    print(f"Maximum Error:                   {metrics['max_error']:>12.2f} cm⁻¹")
    print("="*60 + "\n")

    # gJ section — only printed in multi-task mode
    if gj_results is not None and gj_results.get('metrics'):
        gj_m = gj_results['metrics']
        n_obs = gj_results.get('n_observed', '?')
        print("GJ PREDICTION PERFORMANCE (observed rows only: N={})".format(n_obs))
        print("="*60)
        print(f"Mean Absolute Error (MAE):          {gj_m.get('mae', float('nan')):>10.4f}")
        print(f"Root Mean Squared Error (RMSE):     {gj_m.get('rmse', float('nan')):>10.4f}")
        print(f"R² Score:                           {gj_m.get('r2', float('nan')):>10.4f}")
        print()
        print("  Note: gJ values are dimensionless (typical range -1 to 4 for Co I)")
        print("="*60 + "\n")


def test_one_run(
    config,
    checkpoint_path: str = None,
    train_metrics: Dict[str, float] = None,
    val_metrics: Dict[str, float] = None,
) -> Dict[str, Any]:
    """
    Run evaluation on test set.
    
    Args:
        config: Configuration object
        checkpoint_path: Path to trained model checkpoint
    
    Returns:
        Dictionary of metrics
    """
    # Get device
    if config.general.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Load training dataset to get scalers
    print("\nLoading datasets...")
    train_dataset = AtomicDataset(config, subset='train')
    
    # Create test dataset with same scalers
    test_dataset = AtomicDataset(
        config,
        subset='test',
        scaler_features=train_dataset.scaler_features,
        scaler_target=train_dataset.scaler_target
    )
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.general.batch_size,
        shuffle=False,
        num_workers=config.general.num_workers
    )
    
    # Create model
    print("\nLoading model...")
    input_dim = test_dataset.get_input_dim()
    model = create_model(config, input_dim)
    model = model.to(device)
    
    # Load trained weights
    if checkpoint_path is None:
        # Auto-determine checkpoint path
        save_dir = config.logging.save_dir
        model_name = get_model_name_from_config(config)
        checkpoint_path = os.path.join(save_dir, model_name)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    
    optimizer = torch.optim.Adam(model.parameters())  # Dummy optimizer for loading
    load_checkpoint(model, optimizer, checkpoint_path, device)

    # Evaluate on test set.
    # test_model() calls test_dataset.inverse_transform_target() internally, which
    # inverts whichever target_feature was used (raw / binding / log / inverse) all
    # the way back to an absolute energy level, so predictions_cm and targets_cm are
    # always in physical cm⁻¹.
    # gj_results is None in single-task mode; a dict in multi-task mode.
    metrics, predictions_cm, targets_cm, gj_results = test_model(
        model, test_loader, device, test_dataset, config
    )

    # predictions_cm / targets_cm are already absolute energy levels in cm⁻¹:
    # AtomicDataset.inverse_transform_target() inverts whichever target_feature was
    # used (raw / binding / log / inverse) all the way back to OBS.LEVEL. No extra
    # binding→level conversion is needed here.

    # Print results — gJ section shown automatically when gj_results is not None
    print_metrics(metrics, gj_results=gj_results)

    features_config = {
        "n_features": test_dataset.get_input_dim(),
        "feature_names": test_dataset.get_feature_names(),
        "target_column": test_dataset.target_column,
    }

    # Model identity + split provenance (so NN rows carry the same annotation
    # columns as GPR / baseline rows and NN-vs-GPR split parity is auditable).
    nn_tag = get_model_tag(config, "nn")
    split_file, split_hash = load_split_info(test_dataset._get_split_file_path())

    # Append metrics + config settings to results Excel file
    append_metrics_to_excel(
        config, metrics,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        features=features_config,
        model_family="nn",
        model_tag=nn_tag,
        split_file=split_file,
        split_hash=split_hash,
    )

    # Save predictions (appended as a new column to the shared Excel file)
    # gj_results is forwarded so gJ columns are added when running in multi-task mode
    save_predictions_excel(predictions_cm, targets_cm, test_dataset, config,
                           gj_results=gj_results, model_tag=nn_tag)
    
    return metrics


def _extract_element_from_filename(filepath: str) -> str:
    """Extract element symbol from filename (same as in train_model.py)."""
    import os

    filename = os.path.basename(filepath)
    name_without_ext = os.path.splitext(filename)[0]

    if '_' in name_without_ext:
        parts = name_without_ext.split('_')
        if len(parts) >= 3 and parts[0].lower() == 'energy':
            return parts[1]
        elif len(parts) >= 2:
            return parts[0]

    return name_without_ext


if __name__ == "__main__":
    import argparse
    from utils import load_config, set_seed, check_cuda
    
    parser = argparse.ArgumentParser(description="Test atomic energy prediction model")
    parser.add_argument('--config', type=str, default='config_atomic.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    args = parser.parse_args()
    
    # Load config and setup
    config = load_config(args.config)
    set_seed(config.general.random_seed)
    check_cuda()
    
    # Run test
    metrics = test_one_run(config, args.checkpoint)
