"""
preprocess/merge_features.py

Merge the Kurucz and NIST "rich feature" workbooks for one element into a
single input file, favouring Kurucz as the more reliable source.

Input:  data/<El>_features_rich_kurucz.xlsx   ("features" sheet)
        data/<El>_features_rich_nist.xlsx     ("features" sheet)

Output: data/<El>_features_rich_merged.xlsx
            sheet 'features'       — merged level table + provenance columns
            sheet 'summary'        — per-feature numeric summary (as in the
                                     single-source workbooks)
            sheet 'duplicates'     — one row per level found in BOTH databases
            sheet 'discrepancies'  — long-format list of every column whose
                                     value differs between the two sources for
                                     a shared level
        data/<El>_features_rich_merged_merge_log.json
            machine-readable summary of the merge (counts, tolerances, top
            discrepant features).

Level identity across databases
-------------------------------
The two databases write the electron configuration in different notations
(Kurucz ``3d7(4P)4s2(1S)`` vs NIST ``3p6.3d7.4s2``), so ``Configuration_raw``
cannot be matched literally.  A physical level is instead identified by its
*observed* energy together with its term and total angular momentum:

    (species, Term_raw, J, parity_flag)  +  OBS.LEVEL within --energy_tol

Observed energies agree to ~0.06 cm-1 between the two sources for the same
level, with a clean gap before the next level, so a small tolerance
(default 0.5 cm-1) matches shared levels unambiguously.  Matching is greedy
nearest-energy and one-to-one within each (species, Term_raw, J, parity_flag)
group.

Merge policy
------------
  * Every Kurucz level is kept verbatim (Kurucz is favoured).
  * NIST levels that match no Kurucz level are appended unchanged.
  * For a level present in both, the Kurucz row's values are used; the NIST
    values are not merged in, but every differing column is recorded in the
    'discrepancies' sheet so nothing is silently dropped.

Provenance columns added to the 'features' sheet
    source_db     'kurucz' or 'nist' — which source the row's values come from
    in_both_dbs   True when the level was found in both databases

Usage
    python preprocess/merge_features.py
    python preprocess/merge_features.py --data_dir data --element Co
    python preprocess/merge_features.py --energy_tol 1.0
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

# Reuse the formatting + summary helpers from the single-source pipeline so the
# merged workbook looks identical to the per-database ones.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_atomic import (  # noqa: E402
    IDENTIFIER_COLUMNS,
    build_summary_df,
    write_rich_xlsx,
)

# Columns that identify a level across the two databases.  OBS.LEVEL is handled
# separately (tolerance match) because the two sources round it differently.
_MATCH_KEY = ['species', 'Term_raw', 'J', 'parity_flag']

# Columns excluded from the per-column discrepancy comparison: either they are
# the match key / provenance, or they are expected to carry source-specific
# bookkeeping rather than physics.
_DISCREPANCY_EXCLUDE = set(_MATCH_KEY) | {'Reference'}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_features(path: str) -> pd.DataFrame:
    """Load the 'features' sheet of a rich workbook and sanity-check it."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input workbook not found: {path}")
    df = pd.read_excel(path, sheet_name='features')
    missing = [c for c in _MATCH_KEY + ['OBS.LEVEL'] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    return df


# ---------------------------------------------------------------------------
# Cross-database level matching
# ---------------------------------------------------------------------------

def _group_key(df: pd.DataFrame) -> pd.Series:
    """Stable string key over the exact-match columns (NaN-safe)."""
    return df[_MATCH_KEY].astype(str).agg('|'.join, axis=1)


def match_levels(kur: pd.DataFrame, nist: pd.DataFrame, energy_tol: float):
    """
    Pair Kurucz and NIST rows that describe the same physical level.

    Within each (species, Term_raw, J, parity_flag) group the candidate pairs
    are ranked by |dE| and assigned greedily, nearest first, one-to-one, while
    |dE| <= energy_tol.

    Returns a list of (kurucz_index, nist_index, abs_energy_diff) tuples using
    the DataFrames' own index labels.
    """
    kur_key = _group_key(kur)
    nist_key = _group_key(nist)

    pairs = []
    for key in set(kur_key) & set(nist_key):
        k_rows = kur.loc[kur_key[kur_key == key].index]
        n_rows = nist.loc[nist_key[nist_key == key].index]

        # All within-tolerance candidate pairs for this group, nearest first.
        cand = []
        for ki, ke in k_rows['OBS.LEVEL'].items():
            for ni, ne in n_rows['OBS.LEVEL'].items():
                d = abs(float(ke) - float(ne))
                if d <= energy_tol:
                    cand.append((d, ki, ni))
        cand.sort()

        used_k, used_n = set(), set()
        for d, ki, ni in cand:
            if ki in used_k or ni in used_n:
                continue
            used_k.add(ki)
            used_n.add(ni)
            pairs.append((ki, ni, d))

    return pairs


# ---------------------------------------------------------------------------
# Discrepancy detection
# ---------------------------------------------------------------------------

def _values_differ(a, b, rtol: float, atol: float):
    """
    Compare two scalar cell values.

    Returns (differ: bool, kind: str).  ``kind`` is one of
    'value_mismatch', 'missing_in_nist', 'missing_in_kurucz'.
    Two NaNs are considered equal.  Numbers use np.isclose; everything else
    is compared as strings.
    """
    a_na = a is None or (isinstance(a, float) and np.isnan(a)) or pd.isna(a)
    b_na = b is None or (isinstance(b, float) and np.isnan(b)) or pd.isna(b)

    if a_na and b_na:
        return False, ''
    if a_na != b_na:
        # One source has a value, the other does not.
        return True, 'missing_in_nist' if b_na else 'missing_in_kurucz'

    # Both present.
    if isinstance(a, (int, float, np.integer, np.floating)) and \
       isinstance(b, (int, float, np.integer, np.floating)):
        if np.isclose(float(a), float(b), rtol=rtol, atol=atol):
            return False, ''
        return True, 'value_mismatch'

    return (str(a) != str(b)), 'value_mismatch'


def compare_pairs(kur, nist, pairs, rtol, atol):
    """
    Build the long-format discrepancy table for every matched pair.

    One output row per (level, column) where the two sources differ.
    """
    compare_cols = [c for c in kur.columns
                    if c in nist.columns and c not in _DISCREPANCY_EXCLUDE]

    records = []
    for ki, ni, de in pairs:
        krow, nrow = kur.loc[ki], nist.loc[ni]
        for col in compare_cols:
            differ, kind = _values_differ(krow[col], nrow[col], rtol, atol)
            if not differ:
                continue
            kv, nv = krow[col], nrow[col]
            try:
                absdiff = abs(float(kv) - float(nv))
            except (TypeError, ValueError):
                absdiff = np.nan
            records.append({
                'Term_raw': krow['Term_raw'],
                'J': krow['J'],
                'parity_flag': krow['parity_flag'],
                'kurucz_OBS.LEVEL': krow['OBS.LEVEL'],
                'nist_OBS.LEVEL': nrow['OBS.LEVEL'],
                'feature': col,
                'kurucz_value': kv,
                'nist_value': nv,
                'abs_diff': absdiff,
                'kind': kind,
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Merge assembly
# ---------------------------------------------------------------------------

def build_merged(kur, nist, pairs):
    """
    Assemble the merged feature table, favouring Kurucz.

    All Kurucz rows are kept; NIST rows that matched nothing are appended.
    Adds 'source_db' and 'in_both_dbs' provenance columns.
    """
    matched_k = {ki for ki, _, _ in pairs}
    matched_n = {ni for _, ni, _ in pairs}

    kur_out = kur.copy()
    kur_out['source_db'] = 'kurucz'
    kur_out['in_both_dbs'] = kur_out.index.isin(matched_k)

    nist_only = nist.loc[~nist.index.isin(matched_n)].copy()
    nist_only['source_db'] = 'nist'
    nist_only['in_both_dbs'] = False

    merged = pd.concat([kur_out, nist_only], ignore_index=True)

    # Keep OBS.LEVEL ordering for readability.
    merged = merged.sort_values('OBS.LEVEL', kind='stable').reset_index(drop=True)
    return merged


def duplicates_table(kur, nist, pairs):
    """One row per level present in both databases (the shared/duplicate set)."""
    rows = []
    for ki, ni, de in pairs:
        krow, nrow = kur.loc[ki], nist.loc[ni]
        rows.append({
            'Term_raw': krow['Term_raw'],
            'J': krow['J'],
            'parity_flag': krow['parity_flag'],
            'kurucz_Configuration_raw': krow.get('Configuration_raw'),
            'nist_Configuration_raw': nrow.get('Configuration_raw'),
            'kurucz_OBS.LEVEL': krow['OBS.LEVEL'],
            'nist_OBS.LEVEL': nrow['OBS.LEVEL'],
            'abs_energy_diff': de,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values('kurucz_OBS.LEVEL', kind='stable').reset_index(drop=True)
    return df


def intra_source_label_collisions(df):
    """
    Count rows that share (Configuration_raw, Term_raw, J, parity_flag) within a
    single database.  These are NOT errors — they are distinct physical levels
    (different OBS.LEVEL) that carry the same configuration/term/J label — but
    they are reported so the user is aware the label alone is not a unique key.
    """
    key = ['Configuration_raw', 'Term_raw', 'J', 'parity_flag']
    key = [c for c in key if c in df.columns]
    return int(df.duplicated(subset=key, keep=False).sum())


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_merged_workbook(merged, dup_df, disc_df, output_path):
    """Write features + summary via the shared helper, then append the report sheets."""
    summary_df = build_summary_df(merged)
    write_rich_xlsx(merged, summary_df, output_path)

    # Append the two report sheets to the workbook written above.
    with pd.ExcelWriter(output_path, engine='openpyxl',
                        mode='a', if_sheet_exists='replace') as writer:
        (dup_df if not dup_df.empty
         else pd.DataFrame(columns=['(no shared levels)'])
         ).to_excel(writer, sheet_name='duplicates', index=False)
        (disc_df if not disc_df.empty
         else pd.DataFrame(columns=['(no discrepancies)'])
         ).to_excel(writer, sheet_name='discrepancies', index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def merge_features(data_dir='data', element='Co', energy_tol=0.5,
                   float_rtol=1e-5, float_atol=1e-8):
    """Full merge pipeline.  Returns the merged feature DataFrame."""
    kur_path = os.path.join(data_dir, f'{element}_features_rich_kurucz.xlsx')
    nist_path = os.path.join(data_dir, f'{element}_features_rich_nist.xlsx')
    out_path = os.path.join(data_dir, f'{element}_features_rich_merged.xlsx')
    log_path = os.path.join(data_dir, f'{element}_features_rich_merged_merge_log.json')

    print(f"\nMerging {element} feature workbooks (favouring Kurucz)")
    print(f"  Kurucz : {kur_path}")
    print(f"  NIST   : {nist_path}")

    kur = _load_features(kur_path)
    nist = _load_features(nist_path)
    print(f"  Loaded  — kurucz: {len(kur)} levels, nist: {len(nist)} levels")

    # Match shared levels.
    pairs = match_levels(kur, nist, energy_tol)
    print(f"\n  Shared levels (in both, |dE| <= {energy_tol} cm-1): {len(pairs)}")
    print(f"  Kurucz-only levels : {len(kur) - len(pairs)}")
    print(f"  NIST-only levels   : {len(nist) - len(pairs)}")

    # Intra-database label collisions (informational).
    k_coll = intra_source_label_collisions(kur)
    n_coll = intra_source_label_collisions(nist)
    print(f"\n  Intra-source (Configuration,Term,J,parity) label collisions "
          f"[distinct levels, not errors] — kurucz: {k_coll}, nist: {n_coll}")

    # Discrepancies on shared levels.
    disc_df = compare_pairs(kur, nist, pairs, float_rtol, float_atol)
    dup_df = duplicates_table(kur, nist, pairs)

    if disc_df.empty:
        print("\n  No column-level discrepancies on shared levels.")
    else:
        n_levels_affected = disc_df[['kurucz_OBS.LEVEL', 'Term_raw', 'J']] \
            .drop_duplicates().shape[0]
        print(f"\n  Discrepancies: {len(disc_df)} differing cells across "
              f"{n_levels_affected} shared levels.")
        feat_counts = disc_df['feature'].value_counts()
        print("  Top discrepant features (feature: #levels):")
        for feat, cnt in feat_counts.head(15).items():
            print(f"    {feat:<28} {cnt}")

    # Build merged table.
    merged = build_merged(kur, nist, pairs)
    print(f"\n  Merged total: {len(merged)} levels "
          f"({(merged['source_db'] == 'kurucz').sum()} from kurucz, "
          f"{(merged['source_db'] == 'nist').sum()} nist-only)")

    # Write workbook + log.
    write_merged_workbook(merged, dup_df, disc_df, out_path)
    print(f"\n  Merged workbook : {out_path}")

    log = {
        'element': element,
        'favoured_source': 'kurucz',
        'energy_tol_cm-1': energy_tol,
        'float_rtol': float_rtol,
        'float_atol': float_atol,
        'kurucz_levels': int(len(kur)),
        'nist_levels': int(len(nist)),
        'shared_levels': int(len(pairs)),
        'kurucz_only_levels': int(len(kur) - len(pairs)),
        'nist_only_levels': int(len(nist) - len(pairs)),
        'merged_total': int(len(merged)),
        'intra_source_label_collisions': {'kurucz': k_coll, 'nist': n_coll},
        'discrepancy_cells': int(len(disc_df)),
        'discrepant_feature_counts':
            (disc_df['feature'].value_counts().to_dict() if not disc_df.empty else {}),
    }
    with open(log_path, 'w', encoding='utf-8') as fh:
        json.dump(log, fh, indent=2)
    print(f"  Merge log       : {log_path}")

    return merged


def main():
    parser = argparse.ArgumentParser(
        description='Merge Kurucz and NIST rich-feature workbooks (favour Kurucz).'
    )
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory holding the input workbooks (default: data)')
    parser.add_argument('--element', type=str, default='Co',
                        help='Element symbol / file prefix (default: Co)')
    parser.add_argument('--energy_tol', type=float, default=0.5,
                        help='Max |dE| (cm-1) for two levels to be the same '
                             '(default: 0.5)')
    parser.add_argument('--float_rtol', type=float, default=1e-5,
                        help='Relative tolerance when comparing numeric cells '
                             'for discrepancies (default: 1e-5)')
    parser.add_argument('--float_atol', type=float, default=1e-8,
                        help='Absolute tolerance when comparing numeric cells '
                             'for discrepancies (default: 1e-8)')
    args = parser.parse_args()

    merge_features(
        data_dir=args.data_dir,
        element=args.element,
        energy_tol=args.energy_tol,
        float_rtol=args.float_rtol,
        float_atol=args.float_atol,
    )
    print('\nDone.')


if __name__ == '__main__':
    main()
