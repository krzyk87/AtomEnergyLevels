"""
main_gpr.py

Entry point for Gaussian Process Regression (GPR) on atomic energy levels.

GPR is a SEPARATE model family whose results are directly comparable to the MLP
(main.py) and the sklearn baselines (run_experiments_baseline.py): same data, same
train/val/test split JSON, same metrics, same result files. In addition it reports
a calibrated predictive uncertainty (σ, prediction intervals, coverage, NLPD).

Usage:
    # Train and test in one go (Co, merged source, current config)
    python main_gpr.py

    # Train only / test only
    python main_gpr.py --train_only
    python main_gpr.py --test_only

    # Custom config / explicit checkpoint
    python main_gpr.py --config my_config.yaml
    python main_gpr.py --test_only --checkpoint saved_models/gpr_Co_merged_matern2.5-ard_binded_no-weights_no-ryd.pkl

    # Permit creating a split via the normal AtomicDataset logic when none exists
    python main_gpr.py --allow_new_split

GPR reuses the split created by the NN pipeline — it never writes a new split
silently. If the split file is missing it stops with a clear message (unless
--allow_new_split is given).

Author: Aga
For: Physics project on atomic energy level prediction (GPR + uncertainty)
"""

import argparse
import os
import sys

from utils import load_config, set_seed, get_gpr_tag, _get_elements_str, get_experiment_tags
from gpr_model import train_gpr_run, test_gpr_run, get_gpr_model_path
from AtomicDataset import with_source_suffix


def parse_args():
    """Parse command line arguments (mirrors main.py, plus --allow_new_split)."""
    parser = argparse.ArgumentParser(
        description="Train and test a Gaussian Process Regression model for atomic energy levels"
    )
    parser.add_argument('--config', type=str, default='config_atomic.yaml',
                        help='Path to configuration file (default: config_atomic.yaml)')
    parser.add_argument('--train_only', action='store_true',
                        help='Only run training (skip testing)')
    parser.add_argument('--test_only', action='store_true',
                        help='Only run testing (skip training)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to a fitted GPR .pkl for testing')
    parser.add_argument('--allow_new_split', action='store_true',
                        help='Permit creating the split via the normal AtomicDataset '
                             'logic when the split file does not exist (default: refuse '
                             'and tell the user to run the NN pipeline first)')
    return parser.parse_args()


def _resolve_split_file(config):
    """
    Best-effort resolution of the split-indices JSON path WITHOUT loading data.

    Works when dataset.split_file is set (the usual case): the active source suffix
    is injected exactly as AtomicDataset does. Returns None when the path can only
    be derived from the loaded Element column (then the existence check is skipped).
    """
    source = config.dataset.get('dataset_source', 'nist')
    split_file = config.dataset.get('split_file', None)
    if split_file:
        return with_source_suffix(split_file, source)
    return None


def check_split_exists(config, allow_new_split: bool) -> bool:
    """
    Enforce Step 6: reuse the NN split; never create one silently.

    Returns True if it is safe to proceed. Prints a clear error and returns False
    if the split file is missing and --allow_new_split was not given.
    """
    split_file = _resolve_split_file(config)

    if split_file is None:
        print("  ℹ️  Could not resolve the split-file path from config without loading "
              "data (dataset.split_file is not set). Proceeding; AtomicDataset will "
              "locate or (if --allow_new_split) create the split.")
        return True

    print(f"Split file: {split_file}")
    if os.path.exists(split_file):
        print("  ✓ Reusing the existing split (shared with the NN / baseline pipelines).")
        return True

    if allow_new_split:
        print(f"  ⚠ Split file not found: {split_file}")
        print("    --allow_new_split given → it will be created via the normal "
              "AtomicDataset logic (same seed / stratification as the NN pipeline).")
        return True

    print(f"\n✗ Split file not found: {split_file}")
    print("  GPR must reuse the SAME train/val/test split as the NN so results are")
    print("  directly comparable, and it never writes a new split silently.")
    print("  Fix one of:")
    print("    • run the NN pipeline first to create it:  python main.py --train_only")
    print("    • or re-run with --allow_new_split to create it here.")
    return False


def print_gpr_configuration(config):
    """Print a GPR-specific configuration block."""
    gcfg = config.gpr
    print("\n" + "-" * 60)
    print("GPR CONFIGURATION")
    print("-" * 60)
    print(f"Kernel:            {gcfg.kernel}"
          + (f" (nu={gcfg.matern_nu})" if str(gcfg.kernel).lower() == 'matern' else ""))
    print(f"ARD:               {gcfg.ard}")
    print(f"Restarts:          {gcfg.n_restarts_optimizer}")
    print(f"normalize_y:       {gcfg.normalize_y}")
    print(f"fit_on:            {gcfg.fit_on}")
    print(f"Confidence level:  {gcfg.confidence_level}")
    print(f"Run tag:           {get_gpr_tag(config)}")
    print(f"Elements / source: {_get_elements_str(config)}")
    print(f"Target feature:    {config.dataset.target_feature}")
    print(f"Experiment tags:   {get_experiment_tags(config)}")
    print("-" * 60)
    # The stratification-scheme warning from AtomicDataset._create_splits appears
    # because the saved split was built with multitask gJ stratification on; GPR
    # reads the same split regardless, so the mismatch is expected and harmless.
    print("Note: if a 'different stratification scheme' warning appears below, it is")
    print("      expected and harmless here — GPR reuses the saved NN split as-is and")
    print("      does not re-stratify or regenerate it.")
    print("-" * 60 + "\n")


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("ATOMIC ENERGY LEVEL PREDICTION — GAUSSIAN PROCESS REGRESSION")
    print("=" * 60 + "\n")

    config = load_config(args.config)
    set_seed(config.general.random_seed)  # no CUDA check needed — sklearn GPR is CPU

    if "gpr" not in config:
        print("✗ Config has no 'gpr:' section. Add it (see config_atomic.yaml) and retry.")
        return 1

    print_gpr_configuration(config)

    # Step 6: reuse the NN split; refuse to create one silently.
    if not check_split_exists(config, args.allow_new_split):
        return 1

    model_path = None
    train_metrics = None
    val_metrics = None

    # ── Training phase ───────────────────────────────────────────────────────────
    if not args.test_only:
        print("=" * 60)
        print("TRAINING PHASE")
        print("=" * 60 + "\n")
        try:
            model_path, train_metrics, val_metrics = train_gpr_run(config)
            print("\n✓ GPR training completed successfully")
        except Exception as e:
            print(f"\n✗ GPR training failed with error: {e}")
            import traceback
            traceback.print_exc()
            return 1

    # ── Testing phase ────────────────────────────────────────────────────────────
    if not args.train_only:
        print("\n" + "=" * 60)
        print("TESTING PHASE")
        print("=" * 60 + "\n")

        checkpoint = args.checkpoint if args.checkpoint else model_path
        if checkpoint is None:
            checkpoint = get_gpr_model_path(config)

        if not os.path.exists(checkpoint):
            print(f"✗ GPR checkpoint not found: {checkpoint}")
            print("  Train a model first (python main_gpr.py --train_only) or pass --checkpoint.")
            return 1

        try:
            metrics = test_gpr_run(
                config, checkpoint,
                train_metrics=train_metrics, val_metrics=val_metrics,
            )
            print("✓ GPR testing completed successfully")

            # ── Summary ──────────────────────────────────────────────────────────
            model = None
            try:
                import joblib
                model = joblib.load(checkpoint)
            except Exception:
                pass

            print("\n" + "=" * 60)
            print("SUMMARY")
            print("=" * 60)
            print(f"GPR model:  {checkpoint}")
            print(f"Test RMSE:      {metrics['rmse']:.2f} cm⁻¹")
            print(f"Test MAE:       {metrics['mae']:.2f} cm⁻¹")
            print(f"Test median AE: {metrics['median_ae']:.2f} cm⁻¹")
            print(f"Test R²:        {metrics['r2']:.4f}")
            print(f"Mean σ:         {metrics['mean_pred_std']:.2f} cm⁻¹")
            print(f"Coverage ±1σ:   {metrics['coverage_1sigma']:.3f}  (ideal ≈ 0.68)")
            print(f"Coverage ±2σ:   {metrics['coverage_2sigma']:.3f}  (ideal ≈ 0.95)")
            if model is not None and hasattr(model, "kernel_"):
                print(f"Fitted kernel:  {model.kernel_}")
            print("=" * 60 + "\n")

        except Exception as e:
            print(f"\n✗ GPR testing failed with error: {e}")
            import traceback
            traceback.print_exc()
            return 1

    print("All tasks completed successfully! 🎉\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
