
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch-convert a folder of PKLs to a single Excel with columns:
A: idex (numeric sorted 1,2,3,...)
B: (empty)
C: (empty)
D: prediction

It extracts (index/idex/idx/id, prediction/pred/output/answer/text/caption/value) from each PKL.
Supports PKL shapes:
- dict with 'index' & 'prediction' arrays
- dict mapping id -> record dict (with a prediction-like field)
- pandas DataFrame with 'index' and 'prediction' columns
- other: best-effort coercion

Optional:
--pattern to filter PKLs
--collapse-per-idex to merge multiple predictions of the same idex into a single row (joined by a delimiter)
--delimiter to choose how merged predictions are separated (default blank line)
--prefix-filename to prefix predictions with [filename] (useful when collapsing)

Usage:
python folder_pkls_to_xlsx.py \
  --input-dir /path/to/pkls \
  --out /path/to/output.xlsx \
  [--pattern "*.pkl"] \
  [--collapse-per-idex] \
  [--delimiter "\\n\\n"] \
  [--prefix-filename]
"""
import argparse
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment

IDX_NAMES  = ["index","idex","idx","id"]
PRED_NAMES = ["prediction","pred","output","answer","text","caption","value","content"]


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]


def clean(x):
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    return x


def load_any_pkl(path: Path) -> Any:
    try:
        return pd.read_pickle(path)
    except Exception:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)


def dict_of_arrays_pairs(d: Dict[str, Any]) -> Optional[List[Tuple[Any, Any]]]:
    low = {k.lower(): k for k in d.keys() if isinstance(k, str)}
    if "index" in low and "prediction" in low:
        idx = list(d[low["index"]])
        pred = list(d[low["prediction"]])
        n = min(len(idx), len(pred))
        return list(zip(idx[:n], pred[:n]))
    return None


def extract_pairs(obj: Any) -> List[Tuple[Any, Any]]:
    """
    Extract (idex, prediction) pairs from obj using heuristics.
    """
    pairs: List[Tuple[Any, Any]] = []

    if isinstance(obj, dict):
        # 1) dict with arrays 'index' & 'prediction'
        got = dict_of_arrays_pairs(obj)
        if got is not None:
            return [(clean(k), clean(v)) for k, v in got]

        # 2) dict mapping id -> record
        for k in sorted(obj.keys(), key=natural_key):
            v = obj[k]
            if isinstance(v, dict):
                low = {str(kk).lower(): kk for kk in v.keys()}
                chosen = None
                for name in PRED_NAMES:
                    if name in low:
                        chosen = v[low[name]]
                        break
                if chosen is None:
                    # fallback stringify
                    chosen = str(v)
                pairs.append((clean(k), clean(chosen)))
            else:
                pairs.append((clean(k), clean(v)))
        return pairs

    if isinstance(obj, pd.DataFrame):
        # Prefer named columns
        low = {c.lower(): c for c in obj.columns.map(str)}
        idx_col = None; pred_col = None
        for nm in IDX_NAMES:
            if nm in low:
                idx_col = low[nm]; break
        for nm in PRED_NAMES:
            if nm in low:
                pred_col = low[nm]; break
        if idx_col is not None and pred_col is not None:
            return [(clean(i), clean(p)) for i, p in zip(obj[idx_col], obj[pred_col])]
        # fallback: first two columns if present
        if obj.shape[1] >= 2:
            return [(clean(i), clean(p)) for i, p in zip(obj.iloc[:,0], obj.iloc[:,1])]
        if obj.shape[1] == 1:
            return [(i+1, clean(v)) for i, v in enumerate(obj.iloc[:,0])]
        return []

    # Other types: best-effort via DataFrame
    try:
        df = pd.DataFrame(obj)
        if df.shape[1] >= 2:
            return [(clean(i), clean(p)) for i, p in zip(df.iloc[:,0], df.iloc[:,1])]
        if df.shape[1] == 1:
            return [(i+1, clean(v)) for i, v in enumerate(df.iloc[:,0])]
    except Exception:
        pass

    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pattern", default="*.pkl")
    ap.add_argument("--collapse-per-idex", action="store_true",
                    help="Merge multiple predictions of same idex into one row (joined by delimiter).")
    ap.add_argument("--delimiter", default="\\n\\n",
                    help="Separator when collapsing predictions (default blank line).")
    ap.add_argument("--prefix-filename", action="store_true",
                    help="Prefix each segment with [filename] when collapsing.")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    files = sorted([p for p in in_dir.glob(args.pattern)], key=lambda p: natural_key(p.name))
    if not files:
        raise SystemExit(f"No files matched: {in_dir / args.pattern}")

    rows: List[Dict[str, Any]] = []

    for p in files:
        obj = load_any_pkl(p)
        pairs = extract_pairs(obj)
        for k, v in pairs:
            rows.append({"__file__": p.stem, "idex": k, "prediction": v})

    if not rows:
        raise SystemExit("No (idex, prediction) pairs extracted from PKLs.")

    df = pd.DataFrame(rows)

    # Convert idex to numeric for sorting; non-numeric -> NaN
    df["_id_num"] = pd.to_numeric(df["idex"], errors="coerce")

    if args.collapse_per_idex:
        # group by idex (numeric-aware), aggregate predictions
        # keep numeric sort for idex where possible; fallback to natural sort for NaNs
        delim = args.delimiter.encode("utf-8").decode("unicode_escape")

        def agg_func(g):
            parts = []
            for _, r in g.iterrows():
                seg = str(r["prediction"]).strip()
                if seg == "":
                    continue
                if args.prefix_filename:
                    seg = f"[{r['__file__']}] {seg}"
                parts.append(seg)
            return delim.join(parts)

        collapsed = df.groupby(["idex","_id_num"], dropna=False).apply(agg_func).reset_index(name="prediction")
        # sort: numeric first ascending, then non-numeric by natural key
        numeric = collapsed[collapsed["_id_num"].notna()].sort_values("_id_num", kind="mergesort")
        nonnum = collapsed[collapsed["_id_num"].isna()].copy()
        nonnum["_nat"] = nonnum["idex"].astype(str).map(lambda x: natural_key(x))
        nonnum = nonnum.sort_values("_nat", kind="mergesort").drop(columns="_nat")
        final = pd.concat([numeric, nonnum], axis=0, ignore_index=True)
        out_df = pd.DataFrame({
            "idex": final["idex"].astype(str).tolist(),
            "": ["" for _ in range(len(final))],
            "  ": ["" for _ in range(len(final))],
            "prediction": final["prediction"].tolist(),
        })
    else:
        # just stack; sort by numeric idex (with fallback)
        numeric = df[df["_id_num"].notna()].sort_values("_id_num", kind="mergesort")
        nonnum = df[df["_id_num"].isna()].copy()
        nonnum["_nat"] = nonnum["idex"].astype(str).map(lambda x: natural_key(x))
        nonnum = nonnum.sort_values("_nat", kind="mergesort").drop(columns="_nat")
        ordered = pd.concat([numeric, nonnum], axis=0, ignore_index=True)
        out_df = pd.DataFrame({
            "idex": ordered["idex"].astype(str).tolist(),
            "": ["" for _ in range(len(ordered))],
            "  ": ["" for _ in range(len(ordered))],
            "prediction": ordered["prediction"].tolist(),
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        out_df.to_excel(w, index=False, sheet_name="Sheet1")

    wb = load_workbook(out_path)
    ws = wb.active
    for r in range(2, ws.max_row + 1):
        ws.cell(row=r, column=4).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 3
    ws.column_dimensions["C"].width = 3
    ws.column_dimensions["D"].width = 100
    wb.save(out_path)

    print(f"✅ Done. Wrote {len(out_df)} rows to {out_path}")
    print("Columns: A=idex, B=empty, C=empty, D=prediction")

if __name__ == "__main__":
    main()
