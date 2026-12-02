"""
generate_report.py

Generates a standalone HTML experiment report from results/results_[ELEMENT].xlsx.
Place this script in your project root and run:

    python generate_report.py              # defaults to K
    python generate_report.py --element Na
    python generate_report.py --element K --out my_report.html

The output file opens in any browser with no dependencies.

Author: Aga (atomic energy level ML project)
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Generate HTML experiment report")
    parser.add_argument("--element", default="K", help="Element symbol (default: K)")
    parser.add_argument(
        "--results-dir", default="results",
        help="Directory containing results_[ELEMENT].xlsx (default: results/)"
    )
    parser.add_argument(
        "--out", default=None,
        help="Output HTML path (default: results/report_[ELEMENT].html)"
    )
    parser.add_argument(
        "--experiments-tag", default="",
        help="Experiment tag to include in the report (default: None)"
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results(results_dir: str, element: str, experiments_tag: str = None) -> pd.DataFrame:
    xlsx_path = os.path.join(results_dir, f"results_{element}{experiments_tag}.xlsx")
    if not os.path.exists(xlsx_path):
        sys.exit(f"ERROR: Results file not found: {xlsx_path}")

    df = pd.read_excel(xlsx_path, sheet_name="metrics")

    # Derive human-readable target label
    def _target_label(row):
        if row.get("use_inverse_target"):
            return "inv-binded"
        if row.get("use_log_target"):
            return "log-binded"
        if row.get("use_binding_energy"):
            return "binded"
        return "raw"

    df["target"] = df.apply(_target_label, axis=1)
    df["weight"] = df["weight_strategy"].fillna("no-weights")
    df["n_features"] = pd.to_numeric(df["n_features"], errors="coerce").fillna(0).astype(int)
    df["max_valence_electrons"] = pd.to_numeric(
        df["max_valence_electrons"], errors="coerce"
    ).fillna(1).astype(int)

    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

WEIGHT_LABELS = {
    "no-weights": "no weights",
    "energy_bins": "energy bins",
    "distance_to_ground": "distance",
    "kde": "KDE",
}
TARGET_ORDER = ["raw", "binded", "log-binded", "inv-binded"]
WEIGHT_ORDER = ["no-weights", "energy_bins", "distance_to_ground", "kde"]


def safe_val(v, decimals=1):
    """Return a rounded numeric string or em-dash for NaN/None."""
    try:
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return "—"
        return f"{f:.{decimals}f}"
    except (TypeError, ValueError):
        return "—"


def best_subset(df: pd.DataFrame, exclude_targets=("inv-binded",)) -> pd.DataFrame:
    """Return rows filtered to the most meaningful subset for headline stats."""
    mask = ~df["target"].isin(exclude_targets)
    return df[mask].copy()


def build_pivot_json(df: pd.DataFrame, value_col: str) -> str:
    """Build a JSON array of {target, weight, value} dicts for Chart.js."""
    rows = []
    for _, r in df.iterrows():
        try:
            v = float(r[value_col])
            if np.isnan(v) or np.isinf(v):
                v = None
        except (TypeError, ValueError):
            v = None
        rows.append({
            "target": r["target"],
            "weight": r["weight"],
            "value": round(v, 2) if v is not None else None,
        })
    return json.dumps(rows)


def build_ev_json(df: pd.DataFrame) -> str:
    """Mean test_mae by (target, n_features) for the ev-effect chart."""
    rows = []
    for (target, nf), grp in df.groupby(["target", "n_features"]):
        mae = grp["test_mae"].mean()
        if not np.isnan(mae):
            rows.append({"target": target, "n_features": int(nf), "mae": round(mae, 1)})
    return json.dumps(rows)


def build_table_rows(df: pd.DataFrame, best_mae: float) -> str:
    """Build HTML <tr> rows for the full results table."""
    TAG_CLASS = {"binded": "binded", "log-binded": "log", "raw": "raw", "inv-binded": "inv"}
    html = []
    for _, r in df.sort_values(["target", "n_features", "weight"]).iterrows():
        mae = r["test_mae"]
        try:
            mae_f = float(mae)
        except (TypeError, ValueError):
            mae_f = float("inf")

        is_best = abs(mae_f - best_mae) < 0.01
        row_cls = ' class="best-row"' if is_best else ""
        tag_cls = TAG_CLASS.get(r["target"], "raw")
        mae_cls = _color_class(mae_f, df["test_mae"].min(), df["test_mae"].max())

        html.append(f"""
        <tr{row_cls}>
          <td><span class="tag {tag_cls}">{r['target']}</span></td>
          <td class="dim">{WEIGHT_LABELS.get(r['weight'], r['weight'])}</td>
          <td class="num">{r.get('n_features', '—')}</td>
          <td class="num {mae_cls}">{safe_val(r['test_mae'])}</td>
          <td class="num">{safe_val(r['test_median_ae'], 2)}</td>
          <td class="num">{safe_val(r['test_r2'], 4)}</td>
          <td class="num">{safe_val(r['test_max_error'])}</td>
          <td class="dim" style="font-size:11px">{r.get('experiment_tag', '')}</td>
        </tr>""")
    return "\n".join(html)


def _derive_architecture(df: pd.DataFrame) -> str:
    """
    Human-readable "Architecture" summary for the report header.

    Uses the model_tag / model_family columns written by the current pipeline when
    present (so GPR and baseline runs are labelled correctly), and falls back to the
    old hidden_layers mode for legacy rows that lack those columns.
    """
    def _mode(series):
        s = series.dropna()
        s = s[s.astype(str).str.strip() != ""]
        return s.mode()[0] if not s.empty else None

    if "model_tag" in df.columns:
        tag = _mode(df["model_tag"])
        if tag is not None:
            families = (df["model_family"].dropna().unique().tolist()
                        if "model_family" in df.columns else [])
            if len(families) > 1:
                return f"mixed ({', '.join(sorted(map(str, families)))})"
            return str(tag)

    if "hidden_layers" in df.columns:
        hl = _mode(df["hidden_layers"])
        if hl is not None:
            return str(hl)
    return "—"


def _color_class(v, vmin, vmax):
    if vmax == vmin:
        return ""
    t = (v - vmin) / (vmax - vmin)
    if t < 0.25:
        return "good"
    if t > 0.65:
        return "bad"
    return "mid"


# ---------------------------------------------------------------------------
# HTML generation
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{element} — ML Experiment Results</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');
:root {{
  --bg:#f7f6f2;--surface:#fff;--border:#e2e0da;--text:#1a1917;--muted:#6b6860;
  --accent:#1a4a8a;--accent-bg:#e8f0fc;
  --green:#1a6b3a;--green-bg:#e6f5ec;
  --amber:#7a4a00;--amber-bg:#fef3e0;
  --red:#8a1a1a;--red-bg:#fce8e8;
  --mono:'DM Mono',monospace;--sans:'DM Sans',sans-serif;
}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:var(--sans);background:var(--bg);color:var(--text);font-size:15px;line-height:1.6}}
.page{{max-width:1120px;margin:0 auto;padding:48px 32px 80px}}
header{{margin-bottom:44px;border-bottom:1px solid var(--border);padding-bottom:28px}}
.eyebrow{{font-family:var(--mono);font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin-bottom:10px}}
h1{{font-size:30px;font-weight:600;letter-spacing:-.02em;line-height:1.2;margin-bottom:6px}}
.subtitle{{color:var(--muted);font-weight:300}}
.meta{{margin-top:14px;display:flex;gap:20px;flex-wrap:wrap}}
.meta-item{{font-family:var(--mono);font-size:12px;color:var(--muted)}}
.meta-item span{{color:var(--text);font-weight:500}}
.section{{margin-bottom:48px}}
.section-title{{
  font-family:var(--mono);font-size:11px;letter-spacing:.1em;text-transform:uppercase;
  color:var(--muted);margin-bottom:14px;display:flex;align-items:center;gap:10px
}}
.section-title::after{{content:'';flex:1;height:1px;background:var(--border)}}
.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin-bottom:20px}}
.kpi{{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:16px 18px}}
.kpi.best{{border-color:#1a6b3a;background:var(--green-bg)}}
.kpi.warn{{border-color:#c47a00;background:var(--amber-bg)}}
.kpi-label{{font-size:11px;font-family:var(--mono);text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin-bottom:3px}}
.kpi-value{{font-size:24px;font-weight:600;letter-spacing:-.02em}}
.kpi.best .kpi-value{{color:var(--green)}}
.kpi.warn .kpi-value{{color:var(--amber)}}
.kpi-sub{{font-size:12px;color:var(--muted);margin-top:2px}}
.card{{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:22px;margin-bottom:14px}}
.card-title{{font-size:13px;font-weight:600;margin-bottom:3px}}
.card-sub{{font-size:12px;color:var(--muted);margin-bottom:16px}}
.charts-2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:680px){{.charts-2{{grid-template-columns:1fr}}}}
.chart-wrap{{position:relative}}
.insight{{background:var(--accent-bg);border-left:3px solid var(--accent);border-radius:0 6px 6px 0;padding:12px 16px;font-size:13px;margin:14px 0;color:#1a3060;line-height:1.65}}
.insight.amber{{background:var(--amber-bg);border-color:#c47a00;color:var(--amber)}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
thead th{{font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);padding:7px 10px;text-align:left;border-bottom:1px solid var(--border)}}
tbody td{{padding:8px 10px;border-bottom:1px solid #f0ede7}}
tbody tr:last-child td{{border-bottom:none}}
tbody tr:hover td{{background:#faf9f6}}
.best-row td{{background:var(--green-bg)!important;font-weight:500}}
.tag{{display:inline-block;font-family:var(--mono);font-size:11px;padding:2px 7px;border-radius:4px;border:1px solid var(--border);background:var(--bg)}}
.tag.binded{{background:var(--accent-bg);border-color:#b0c8f0;color:var(--accent)}}
.tag.log{{background:#f0e8f8;border-color:#d0b0e8;color:#5a2080}}
.tag.raw{{background:#f5f0e8;border-color:#d8d0c0;color:#5a4a30}}
.tag.inv{{background:var(--red-bg);border-color:#f0b0b0;color:var(--red)}}
.num{{font-family:var(--mono)}}
.dim{{color:var(--muted);font-size:12px}}
.good{{color:var(--green)}}.mid{{color:var(--amber)}}.bad{{color:var(--red)}}
.legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin-top:10px;font-family:var(--mono)}}
.legend-item{{display:flex;align-items:center;gap:5px}}
.legend-swatch{{width:10px;height:10px;border-radius:2px}}
footer{{border-top:1px solid var(--border);padding-top:20px;font-size:12px;color:var(--muted);font-family:var(--mono)}}
</style>
</head>
<body>
<div class="page">

<header>
  <div class="eyebrow">Neural Network · Atomic Spectroscopy · {element_full}</div>
  <h1>{element} I Energy Level Prediction — Results</h1>
  <div class="subtitle">MLP trained on NIST ASD data · {n_total} configurations · {split_info}</div>
  <div class="meta">
    <div class="meta-item">Architecture <span>{architecture}</span></div>
    <div class="meta-item">Optimizer <span>{optimizer_info}</span></div>
    <div class="meta-item">Experiments <span>{n_experiments} runs</span></div>
  </div>
</header>

<!-- KPIs -->
<div class="section">
  <div class="section-title">Best achieved results</div>
  <div class="kpi-grid">
    <div class="kpi best">
      <div class="kpi-label">Best test MAE</div>
      <div class="kpi-value">{best_mae} cm⁻¹</div>
      <div class="kpi-sub">{best_config}</div>
    </div>
    <div class="kpi best">
      <div class="kpi-label">Median abs error</div>
      <div class="kpi-value">{best_median} cm⁻¹</div>
      <div class="kpi-sub">same run</div>
    </div>
    <div class="kpi best">
      <div class="kpi-label">Best R²</div>
      <div class="kpi-value">{best_r2}</div>
      <div class="kpi-sub">same run</div>
    </div>
    <div class="kpi warn">
      <div class="kpi-label">Max single error</div>
      <div class="kpi-value">{best_max_err} cm⁻¹</div>
      <div class="kpi-sub">worst test sample</div>
    </div>
  </div>
</div>

<!-- Target × weighting charts -->
<div class="section">
  <div class="section-title">Test MAE by target and weighting strategy</div>
  <div class="charts-2">
    <div class="card">
      <div class="card-title">MAE — all runs</div>
      <div class="card-sub">grouped by target variable</div>
      <div class="chart-wrap" style="height:220px">
        <canvas id="maeChart" role="img" aria-label="Grouped bar chart of test MAE by target and weighting strategy">Test MAE by experiment configuration.</canvas>
      </div>
      <div class="legend" id="weightLegend"></div>
    </div>
    <div class="card">
      <div class="card-title">Median absolute error — all runs</div>
      <div class="card-sub">reflects typical (not outlier-driven) accuracy</div>
      <div class="chart-wrap" style="height:220px">
        <canvas id="medChart" role="img" aria-label="Grouped bar chart of median absolute error">Median absolute error by experiment configuration.</canvas>
      </div>
    </div>
  </div>
</div>

<!-- ev effect -->
<div class="section">
  <div class="section-title">Effect of valence electron encoding depth</div>
  <div class="card">
    <div class="card-title">Mean test MAE vs max_valence_electrons</div>
    <div class="card-sub">averaged over weighting strategies per target</div>
    <div class="chart-wrap" style="height:200px">
      <canvas id="evChart" role="img" aria-label="Line chart showing test MAE vs max valence electrons for each target type">MAE trend with increasing valence electron encoding depth.</canvas>
    </div>
  </div>
</div>

<!-- Full table -->
<div class="section">
  <div class="section-title">All experiments</div>
  <div class="card" style="padding:0;overflow:hidden">
    <table>
      <thead>
        <tr>
          <th>Target</th><th>Weight</th><th>Features</th>
          <th>Test MAE</th><th>Median AE</th><th>R²</th><th>Max err</th><th>Tag</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </div>
</div>

<footer>
  {element} I · NIST ASD · {n_experiments} experiments logged · report auto-generated by generate_report.py
</footer>
</div>

<script>
const DATA_MAE  = {data_mae_json};
const DATA_MED  = {data_med_json};
const DATA_EV   = {data_ev_json};
const TARGETS   = {targets_json};
const WEIGHTS   = {weights_json};
const W_LABELS  = {w_labels_json};
const T_COLORS  = {t_colors_json};
const W_COLORS  = {w_colors_json};

Chart.defaults.font.family = 'DM Mono, monospace';
Chart.defaults.color = '#6b6860';

function buildGrouped(canvasId, dataArr, field) {{
  const datasets = WEIGHTS.map((w, wi) => ({{
    label: W_LABELS[w] || w,
    data: TARGETS.map(t => {{
      const r = dataArr.find(d => d.target === t && d.weight === w);
      return r ? r.value : null;
    }}),
    backgroundColor: W_COLORS[wi] + 'cc',
    borderColor: W_COLORS[wi],
    borderWidth: 1.5,
    borderRadius: 3,
  }}));
  return new Chart(document.getElementById(canvasId), {{
    type: 'bar',
    data: {{ labels: TARGETS, datasets }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{ callbacks: {{ label: c => `${{W_LABELS[WEIGHTS[c.datasetIndex]] || WEIGHTS[c.datasetIndex]}}: ${{c.raw != null ? c.raw.toFixed(2) : '—'}} cm⁻¹` }} }}
      }},
      scales: {{
        x: {{ grid: {{ display: false }} }},
        y: {{ title: {{ display: true, text: 'cm⁻¹', font: {{ size: 10 }} }}, grid: {{ color: '#f0ede7' }} }}
      }}
    }}
  }});
}}

buildGrouped('maeChart', DATA_MAE, 'value');
buildGrouped('medChart', DATA_MED, 'value');

// Legend
const leg = document.getElementById('weightLegend');
WEIGHTS.forEach((w, i) => {{
  const item = document.createElement('span');
  item.className = 'legend-item';
  item.innerHTML = `<span class="legend-swatch" style="background:${{W_COLORS[i]}}"></span>${{W_LABELS[w] || w}}`;
  leg.appendChild(item);
}});

// EV chart
(function() {{
  const featureSets = [...new Set(DATA_EV.map(d => d.n_features))].sort((a,b)=>a-b);
  const datasets = TARGETS.filter(t => DATA_EV.some(d => d.target === t)).map((t, ti) => ({{
    label: t,
    data: featureSets.map(nf => {{
      const r = DATA_EV.find(d => d.target === t && d.n_features === nf);
      return r ? r.mae : null;
    }}),
    borderColor: T_COLORS[ti],
    backgroundColor: T_COLORS[ti] + '22',
    pointBackgroundColor: T_COLORS[ti],
    pointRadius: 5, borderWidth: 2,
    fill: ti === 0,
    tension: 0.3,
    spanGaps: true,
  }}));
  new Chart(document.getElementById('evChart'), {{
    type: 'line',
    data: {{ labels: featureSets.map(n => `ev — ${{n}} feat`), datasets }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{
        legend: {{ display: true, position: 'top', labels: {{ font: {{ size: 11 }}, boxWidth: 12 }} }},
        tooltip: {{ callbacks: {{ label: c => `${{c.dataset.label}}: ${{c.raw?.toFixed(1)}} cm⁻¹` }} }}
      }},
      scales: {{
        x: {{ grid: {{ display: false }} }},
        y: {{ title: {{ display: true, text: 'Mean test MAE (cm⁻¹)', font: {{ size: 10 }} }}, grid: {{ color: '#f0ede7' }} }}
      }}
    }}
  }});
}})();
</script>
</body>
</html>
"""


def generate_report(element: str, results_dir: str, out_path: str, experiments_tag: str = None):
    df = load_results(results_dir, element, experiments_tag)

    useful = best_subset(df)

    # Best run
    best_row = useful.loc[useful["test_mae"].idxmin()]
    best_mae  = safe_val(best_row["test_mae"])
    best_med  = safe_val(best_row["test_median_ae"], 2)
    best_r2   = safe_val(best_row["test_r2"], 4)
    best_mxe  = safe_val(best_row["test_max_error"])
    best_cfg  = (f"{best_row['target']} + {WEIGHT_LABELS.get(best_row['weight'], best_row['weight'])}, "
                 f"{best_row['n_features']} features")

    # Config summary from most common values.
    # Prefer the model identity columns (model_tag / model_family) written by the
    # current pipeline; fall back to the NN hidden-layers mode for older rows that
    # predate those columns.
    arch = _derive_architecture(df)
    optim = df["optimizer"].mode()[0] if "optimizer" in df.columns else "Adam"
    lr    = df["lr"].mode()[0] if "lr" in df.columns else "—"
    wd    = df["weight_decay"].mode()[0] if "weight_decay" in df.columns else "—"

    # Targets / weights actually present
    targets_present = [t for t in TARGET_ORDER if t in df["target"].unique()]
    weights_present = [w for w in WEIGHT_ORDER if w in df["weight"].unique()]

    # Colors
    t_colors = ["#BA7517", "#1D9E75", "#7F77DD", "#D4537E"]
    w_colors = ["#378ADD", "#1D9E75", "#BA7517", "#D4537E"]

    # Build data for charts - use all data (including inv-binded) for table, useful for charts
    def _pivot_json(col):
        rows = []
        for _, r in df.iterrows():
            try:
                v = float(r[col])
                v = None if (np.isnan(v) or np.isinf(v) or abs(v) > 1e9) else round(v, 2)
            except (TypeError, ValueError):
                v = None
            rows.append({"target": r["target"], "weight": r["weight"], "value": v})
        return json.dumps(rows)

    # Split info from metadata if available
    split_str = "60/20/20 split"  # default
    elem_z = {'Li':3,'Na':11,'K':19,'Rb':37,'Cs':55}.get(element,'?')

    html = HTML_TEMPLATE.format(
        element=element,
        element_full=f"{element} I (Z={elem_z})",
        n_total=len(df),
        split_info=split_str,
        architecture=arch,
        optimizer_info=f"{optim}, lr={lr}, wd={wd}",
        n_experiments=len(df),
        best_mae=best_mae,
        best_config=best_cfg,
        best_median=best_med,
        best_r2=best_r2,
        best_max_err=best_mxe,
        table_rows=build_table_rows(df, float(best_row["test_mae"])),
        data_mae_json=_pivot_json("test_mae"),
        data_med_json=_pivot_json("test_median_ae"),
        data_ev_json=build_ev_json(df),
        targets_json=json.dumps(targets_present),
        weights_json=json.dumps(weights_present),
        w_labels_json=json.dumps(WEIGHT_LABELS),
        t_colors_json=json.dumps(t_colors[:len(targets_present)]),
        w_colors_json=json.dumps(w_colors[:len(weights_present)]),
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Report written to: {out_path}")
    print(f"  {len(df)} experiments · best MAE: {best_mae} cm⁻¹ ({best_cfg})")


if __name__ == "__main__":
    args = parse_args()
    out = args.out or os.path.join(args.results_dir, f"report_{args.element}{args.experiments_tag}.html")
    os.makedirs(args.results_dir, exist_ok=True)
    generate_report(args.element, args.results_dir, out, args.experiments_tag)
