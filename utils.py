"""
utils.py

Utility functions for the atomic energy prediction project.

Functions:
- load_config: Load configuration from YAML file
- set_seed: Set random seeds for reproducibility
- check_cuda: Check GPU availability
- get_device: Get PyTorch device (GPU or CPU)
- create_loss_function: Create the loss function for training

Author: Aga
"""

import yaml
import torch
import numpy as np
import random
import os
from omegaconf import OmegaConf, DictConfig
from typing import Optional


def load_config(config_path: str = "config_atomic.yaml") -> DictConfig:
    """
    Load configuration from YAML file.
    
    Uses OmegaConf for flexible configuration management. This allows:
    - Dot notation access (config.model.hidden_layers)
    - Type checking
    - Easy merging of configs
    
    Args:
        config_path: Path to YAML configuration file
    
    Returns:
        Configuration object
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    # Load YAML and convert to OmegaConf object. Force UTF-8 so comments with
    # non-ASCII characters (cm⁻¹, α, Landé, →) don't crash on Windows' cp1252.
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    config = OmegaConf.create(config_dict)
    
    print(f"Loaded configuration from {config_path}")
    return config


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    This ensures that experiments can be reproduced exactly - the same seed
    will produce the same random numbers across runs. This affects:
    - NumPy random operations (data splitting, shuffling)
    - PyTorch random operations (weight initialization, dropout)
    - Python's random module
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # If using GPU, also set CUDA seeds
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
        
        # Make CUDA operations deterministic (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"Set random seed to {seed}")


def check_cuda():
    """
    Check CUDA (GPU) availability and print information.
    
    GPUs dramatically speed up neural network training through parallel computation.
    This function checks if a GPU is available and prints useful information.
    """
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"CUDA available! Using GPU: {device_name}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"PyTorch version: {torch.__version__}")
    else:
        print("CUDA not available. Using CPU.")
        print("Note: Training will be slower on CPU. Consider using Google Colab for free GPU access.")


def get_device(config) -> torch.device:
    """
    Get the PyTorch device (GPU or CPU) for training.
    
    Args:
        config: Configuration object
    
    Returns:
        PyTorch device object
    """
    if config.general.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device('cpu')
        print(f"Using device: {device}")
    
    return device


def create_loss_function(criterion_name: str, reduction: str = 'none'):
    """
    Create the loss function for training.
    
    Loss functions measure how far the model's predictions are from the true values.
    During training, we minimize this loss.
    
    Common options for regression:
    - MSE (Mean Squared Error): Penalizes large errors heavily
    - MAE (Mean Absolute Error): More robust to outliers
    - Huber: Combination of MSE and MAE (smooth, robust)
    
    Args:
        criterion_name: Name of the loss function
    
    Returns:
        PyTorch loss function
    """
    if criterion_name == 'MSE':
        # Mean Squared Error: (prediction - target)²
        # Good for most regression tasks, penalizes large errors
        criterion = torch.nn.MSELoss(reduction=reduction)
    
    elif criterion_name == 'MAE':
        # Mean Absolute Error: |prediction - target|
        # More robust to outliers than MSE
        criterion = torch.nn.L1Loss(reduction=reduction)
    
    elif criterion_name == 'Huber':
        # Huber loss: MSE for small errors, MAE for large errors
        # Best of both worlds - smooth and robust
        criterion = torch.nn.SmoothL1Loss(reduction=reduction)
        
    elif criterion_name == 'SmoothL1':
        # SmoothL1 loss: Similar to Huber loss, but with a tunable beta parameter
        # Determines the transition point between L1 and L2 loss regions
        criterion = torch.nn.SmoothL1Loss(reduction=reduction, beta=20.0)
    
    else:
        raise ValueError(f"Unknown criterion: {criterion_name}")
    
    print(f"Using loss function: {criterion_name}")
    return criterion


def _get_elements_str(config) -> str:
    """Return a string identifying the element(s) and dataset source.

    For the default NIST source the string is just the element name(s), e.g.
    'Co'.  For any other source a suffix is appended so that model checkpoints,
    metrics files, and results workbooks are kept separate per source:
        'nist'   → 'Co'
        'kurucz' → 'Co_kurucz'
    """
    if hasattr(config.dataset, 'elements') and config.dataset.elements:
        base = '_'.join(sorted(config.dataset.elements))
    elif hasattr(config.dataset, 'data_file') and config.dataset.data_file:
        base = extract_element_from_filename(config.dataset.data_file)
    else:
        base = ''

    source = config.dataset.get('dataset_source', 'nist') if hasattr(config, 'dataset') else 'nist'
    if source != 'nist' and base:
        return f"{base}_{source}"
    return base


# Short target tag per target_feature column (rich-file architecture). Mirrors the
# labels generate_report.py expects ('raw' / 'binded' / 'log-binded' / 'inv-binded').
_TARGET_TAG_BY_COLUMN = {
    'OBS.LEVEL':                   'raw',
    'Binding_Energy_cm-1':         'binded',
    'Log_Binding_Energy_cm-1':     'log-binded',
    'Inverse_Binding_Energy_cm-1': 'inv-binded',
}


def get_experiment_tags(config) -> str:
    """
    Build a short tag string encoding target type and sample-weighting strategy.

    Target tag (transformations applied in order: binding → inverse → log):
        raw             – absolute E_level
        binded          – E_ion - E_level
        inv-raw         – A / E_level
        inv-binded      – A / (E_ion - E_level)
        log-raw         – log(E_level)
        log-binded      – log(E_ion - E_level)
        log-inv-raw     – log(A / E_level)
        log-inv-binded  – log(A / (E_ion - E_level))

    Weight tag:
        no-weights  – no sample weighting
        bins        – energy_bins strategy
        distance    – distance_to_ground strategy
        kde         – KDE strategy

    Returns:
        Tag string, e.g. 'log-binded_no-weights' or 'inv-binded_bins'
    """
    # Target type is selected by the target_feature COLUMN NAME (the rich-file
    # architecture), not by the legacy use_*_target boolean flags.
    target_tag = _TARGET_TAG_BY_COLUMN.get(config.dataset.target_feature, 'raw')

    use_weights = config.dataset.get('use_sample_weights', False)
    if use_weights:
        strategy = config.dataset.get('weight_strategy', 'energy_bins')
        weight_tag = {
            'energy_bins': 'bins',
            'distance_to_ground': 'distance',
            'kde': 'kde',
        }.get(strategy, strategy)
    else:
        weight_tag = 'no-weights'

    use_rydberg = config.dataset.get('use_rydberg_features', False)
    if use_rydberg:
        rydberg_tag = 'ryd'
    else:
        rydberg_tag = 'no-ryd'

    return f"{target_tag}_{weight_tag}_{rydberg_tag}"


def get_gpr_tag(config) -> str:
    """
    Build the short kernel tag for a GPR run, e.g. 'matern2.5-ard', 'rbf-iso',
    'matern1.5-ard-trval'.

    Encodes:
        kernel            rbf / matern{nu} / rq
        ard vs isotropic  '-ard' / '-iso'
        fit_on            '-trval' appended when fit_on == 'train_val'

    Used by get_model_tag() and get_gpr_model_path() so the model tag, checkpoint
    name, prediction columns and length-scale sheet all agree.
    """
    gcfg = config.get("gpr", {}) or {}
    kernel = str(gcfg.get("kernel", "matern")).lower()

    if kernel == "matern":
        nu = gcfg.get("matern_nu", 2.5)
        # 2.5 → '2.5', 2.0 → '2' (drop a trailing .0 for readability)
        nu_str = (f"{float(nu):g}")
        kernel_tag = f"matern{nu_str}"
    elif kernel == "rational_quadratic":
        kernel_tag = "rq"
    else:  # rbf (and any unknown kernel falls back to its own name)
        kernel_tag = kernel

    ard_tag = "ard" if gcfg.get("ard", True) else "iso"
    tag = f"{kernel_tag}-{ard_tag}"

    if str(gcfg.get("fit_on", "train")).lower() == "train_val":
        tag += "-trval"
    return tag


def get_model_tag(config, family: str) -> str:
    """
    Return a short, model-identifying tag used in prediction-column names and the
    results sheet so runs from different model families with the SAME target /
    weight tags are never silently merged into one column.

    family:
        'nn'       → 'nn-128-64-32'   (hidden-layer sizes)
        'baseline' → 'rf' / 'xgb' / 'gb' / 'lin'
        'gpr'      → 'gpr-matern2.5-ard[-trval]'  (see get_gpr_tag)
    """
    if family == "nn":
        layers_str = "-".join(str(h) for h in config.model.hidden_layers)
        return f"nn-{layers_str}"

    if family == "baseline":
        baseline_short = {
            "random_forest": "rf",
            "xgboost": "xgb",
            "gradient_boosting": "gb",
            "linear_reg": "lin",
        }
        model_type = config.model.get("baseline_model", "baseline")
        return baseline_short.get(model_type, model_type)

    if family == "gpr":
        return f"gpr-{get_gpr_tag(config)}"

    raise ValueError(f"Unknown model family '{family}'. Use 'nn' / 'baseline' / 'gpr'.")


def model_family_from_config(config) -> str:
    """Map config.model.architecture to a model family ('nn' / 'baseline' / 'gpr')."""
    arch = str(config.model.get("architecture", "dense_nn"))
    if arch == "baseline_ml":
        return "baseline"
    if arch == "gpr":
        return "gpr"
    return "nn"


def get_model_name_from_config(config) -> str:
    """
    Generate model checkpoint filename from configuration.

    Encodes element(s), optimizer, learning rate, batch size, architecture,
    dropout, target type, and sample-weighting strategy.

    Returns:
        Filename, e.g. 'best_model_K_Adam_lr0.001_bs16_128-64-32_drop0.3_binded_no_weights.pt'
    """
    elements_str = _get_elements_str(config)
    layers_str = '-'.join(str(h) for h in config.model.hidden_layers)
    tags = get_experiment_tags(config)
    # Append _mtask so multi-task checkpoints are distinct from single-task ones
    mtask_suffix = '_mtask' if config.training.get('multitask_gj', False) else ''
    return (
        f"best_model_{elements_str}"
        f"_{config.general.optimizer}"
        f"_lr{config.general.lr}"
        f"_bs{config.general.batch_size}"
        f"_{layers_str}"
        f"_drop{config.model.dropout}"
        f"_{tags}{mtask_suffix}.pt"
    )


def get_predictions_filename(config) -> str:
    """
    Generate predictions CSV filename from configuration.

    Returns:
        Filename, e.g. 'predictions_K_binded_no_weights.csv'
    """
    elements_str = _get_elements_str(config)
    tags = get_experiment_tags(config)
    return f"predictions_{elements_str}_{tags}.csv"


def get_metrics_filename(config) -> str:
    """
    Generate metrics CSV filename from configuration.

    Returns:
        Filename, e.g. 'metrics_K_binded_no_weights.csv'
    """
    elements_str = _get_elements_str(config)
    tags = get_experiment_tags(config)
    return f"metrics_{elements_str}_{tags}.csv"


def append_metrics_to_excel(config, test_metrics, train_metrics=None, val_metrics=None, features=None,
                            model_family=None, model_tag=None, split_file=None, split_hash=None,
                            gpr_info=None):
    """
    Append one experiment row (config settings + metrics) to results Excel file.

    File: results/results_{element}.xlsx, sheet: 'metrics'
    Each call appends a new row — existing rows are never overwritten.

    Args:
        config:        OmegaConf config object
        test_metrics:  dict of test-set metrics (keys without prefix)
        train_metrics: optional dict of best-epoch training metrics
        val_metrics:   optional dict of best-epoch validation metrics
        features:      optional dict with int — number of input features used by the model, and list[str] — names
                        of input features
        model_family:  'nn' / 'baseline' / 'gpr'. If None, derived from
                       config.model.architecture. Drives which NN-only config
                       fields are written (they are left BLANK for baseline / gpr
                       rows rather than copied from a config GPR never used).
        model_tag:     short model identity tag (see get_model_tag). If None it is
                       derived from the family.
        split_file:    path to the train/val/test split JSON used by this run.
        split_hash:    hash of the train/val/test index lists (identical runs on
                       the same split share it — used to confirm NN vs GPR parity).
        gpr_info:      optional dict of GPR-specific fields (written only for gpr
                       rows): gpr_kernel, gpr_ard, gpr_fit_on, gpr_n_restarts,
                       gpr_fitted_kernel, gpr_log_marginal_likelihood,
                       gpr_noise_level, fit_time_s.
    """
    import pandas as pd
    from datetime import datetime

    elements_str = _get_elements_str(config)
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"results_{elements_str}.xlsx")
    sheet_name = "metrics"

    # --- Build the new row ---
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    row["experiment_tag"] = get_experiment_tags(config)

    # Metrics (prefixed by split)
    if train_metrics:
        for k, v in train_metrics.items():
            row[f"train_{k}"] = v

    if val_metrics:
        for k, v in val_metrics.items():
            row[f"val_{k}"] = v

    for k, v in test_metrics.items():
        row[f"test_{k}"] = v

    # Config: dataset
    # Use the actual column name from the dataset (may differ from config base value
    # when use_binding_energy / use_inverse_target / use_log_target are active).
    row["target_feature"] = (
        features.get("target_column") if features is not None else None
    ) or config.dataset.target_feature
    # Target type is now driven by target_feature; derive the legacy boolean labels
    # from it so the results sheet / generate_report.py keep labelling runs correctly.
    _tf = config.dataset.target_feature
    row["use_binding_energy"] = (_tf == "Binding_Energy_cm-1")
    row["use_inverse_target"] = (_tf == "Inverse_Binding_Energy_cm-1")
    row["use_log_target"] = (_tf == "Log_Binding_Energy_cm-1")
    row["normalize_features"] = config.dataset.normalize_features
    row["normalize_target"] = config.dataset.normalize_target
    row["use_sample_weights"] = config.dataset.get("use_sample_weights", False)
    row["weight_strategy"] = config.dataset.get("weight_strategy", "")
    row["encode_valence_electrons"] = config.dataset.get("encode_valence_electrons", True)
    row["max_valence_electrons"] = config.dataset.get("max_valence_electrons", 10)
    row["add_derived_features"] = config.dataset.get("add_derived_features", False)
    row["use_rydberg_features"] = config.dataset.get("use_rydberg_features", False)

    # Input features (populated from the dataset object)
    row["n_features"] = features.get("n_features", None) if features is not None else None
    feature_names = features.get("feature_names", None) if features is not None else None
    row["feature_names"] = ", ".join(feature_names) if feature_names is not None else None

    # Config: general
    row["elements"] = elements_str

    # Model family / identity (NEW) — so rows from different families with the same
    # target/weight tags are distinguishable and NN vs GPR split parity is auditable.
    family = model_family or model_family_from_config(config)
    row["model_family"] = family
    if model_tag is None:
        try:
            model_tag = get_model_tag(config, family)
        except Exception:
            model_tag = None
    row["model_tag"] = model_tag
    row["split_file"] = split_file
    row["split_hash"] = split_hash

    is_nn = (family == "nn")

    # Config: general — NN-only training hyperparameters. Left BLANK ("") for
    # baseline / gpr rows instead of copying values those models never used.
    row["max_epochs"] = config.general.epochs if is_nn else ""
    row["optimizer"] = config.general.optimizer if is_nn else ""
    row["lr"] = config.general.lr if is_nn else ""
    row["weight_decay"] = config.general.weight_decay if is_nn else ""
    row["batch_size"] = config.general.batch_size if is_nn else ""
    row["patience"] = config.general.patience if is_nn else ""

    # Config: model
    if family == "baseline":
        row["architecture"] = config.model.get("baseline_model", "baseline_ml")
    elif family == "gpr":
        row["architecture"] = "gpr"
    else:
        row["architecture"] = config.model.architecture
    # NN-only architecture fields (blank for baseline / gpr).
    row["hidden_layers"] = "-".join(str(h) for h in config.model.hidden_layers) if is_nn else ""
    row["dropout"] = config.model.dropout if is_nn else ""
    row["activation"] = config.model.activation if is_nn else ""
    row["use_batch_norm"] = config.model.use_batch_norm if is_nn else ""

    # Config: training — NN-only loss / optimisation settings (blank otherwise).
    row["criterion"] = config.training.criterion if is_nn else ""
    row["use_focal_loss"] = config.training.get("use_focal_loss", False) if is_nn else ""
    row["gradient_clip"] = config.training.gradient_clip if is_nn else ""
    row["lr_scheduler"] = config.training.lr_scheduler if is_nn else ""

    # GPR-specific fields (written for gpr rows only; blank for nn / baseline).
    gpr_fields = ["gpr_kernel", "gpr_ard", "gpr_fit_on", "gpr_n_restarts",
                  "gpr_fitted_kernel", "gpr_log_marginal_likelihood",
                  "gpr_noise_level", "fit_time_s"]
    gpr_info = gpr_info or {}
    for f in gpr_fields:
        row[f] = gpr_info.get(f, "") if family == "gpr" else ""

    new_df = pd.DataFrame([row])

    # --- Append to existing sheet (or create) ---
    if os.path.exists(results_path):
        try:
            existing_df = pd.read_excel(results_path, sheet_name=sheet_name)
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        except Exception:
            combined_df = new_df
    else:
        combined_df = new_df

    try:
        if os.path.exists(results_path):
            from openpyxl import load_workbook  # noqa: F401 — ensures openpyxl is present
            with pd.ExcelWriter(results_path, engine="openpyxl", mode="a",
                                if_sheet_exists="replace") as writer:
                combined_df.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            with pd.ExcelWriter(results_path, engine="openpyxl") as writer:
                combined_df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"Appended metrics to {results_path} (sheet: '{sheet_name}')")
    except Exception as exc:
        fallback = results_path.replace(".xlsx", "_metrics.csv")
        combined_df.to_csv(fallback, index=False)
        print(f"Warning: could not write Excel ({exc}). Saved to {fallback} instead.")


def compute_split_hash(split_lists: dict) -> str:
    """
    Return an md5 hash of the train/val/test index lists.

    Two runs that share a split file produce the same hash, so NN and GPR runs can
    be confirmed to have used identical train/val/test rows.
    """
    import hashlib
    import json as _json
    payload = {k: list(split_lists.get(k, [])) for k in ("train", "val", "test")}
    return hashlib.md5(_json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_split_info(split_file: str):
    """
    Return (split_file, split_hash) for a split-indices JSON path.

    If the file is missing/unreadable the hash is None (the caller still records
    the intended path).
    """
    import json as _json
    if split_file and os.path.exists(split_file):
        try:
            with open(split_file, "r") as f:
                return split_file, compute_split_hash(_json.load(f))
        except Exception:
            return split_file, None
    return split_file, None


def extract_element_from_filename(filepath: str) -> str:
    """
    Extract element symbol from filename.

    Args:
        filepath: Path to data file

    Returns:
        Element symbol
    """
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


def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, save_path):
    """
    Save a model checkpoint.
    
    Checkpoints allow you to:
    - Resume training if interrupted
    - Load the best model for evaluation
    - Track training progress over time
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        epoch: Current epoch number
        train_loss: Training loss at this epoch
        val_loss: Validation loss at this epoch
        save_path: Where to save the checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
    }
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    torch.save(checkpoint, save_path)
    # print(f"Saved checkpoint to {save_path}")


def load_checkpoint(model, optimizer, checkpoint_path, device):
    """
    Load a model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        checkpoint_path: Path to checkpoint file
        device: PyTorch device
    
    Returns:
        Tuple of (epoch, train_loss, val_loss)
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint['epoch']
    train_loss = checkpoint['train_loss']
    val_loss = checkpoint['val_loss']
    
    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"  Epoch: {epoch}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    return epoch, train_loss, val_loss


def count_parameters(model):
    """
    Count trainable parameters in a PyTorch model.
    
    Args:
        model: PyTorch model
    
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted string (e.g., "2h 15m 30s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"
