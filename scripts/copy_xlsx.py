
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copy columns B and C from a source .xlsx into a destination .xlsx (robust version).

Fixes:
- pandas.read_excel(sheet_name=None) returns a dict of DataFrames (per sheet). We now resolve the sheet explicitly,
  defaulting to the FIRST sheet if --src-sheet is not specified.

Usage:
python copy_xlsx_v2.py \
  --src "/pfs/lichenyi/station/VLMEval/outputs/coco_val/UnifyModelEval/train_qwendit_unify_stage1/0000082000/T20251014_G78f0a75a/UnifyModelEval_COCO_VAL.xlsx" \
  --dst "/path/to/destination.xlsx" \
  [--src-sheet "Sheet1"] \
  [--dst-sheet "Sheet1"] \
  [--start-row 1]
"""
import argparse
from pathlib import Path
from typing import Optional, List, Union

import pandas as pd
import numpy as np
from openpyxl import load_workbook, Workbook


def resolve_sheet_name(xlsx_path: Path, sheet: Optional[Union[str,int]]) -> Union[str,int]:
    """Return a concrete sheet identifier for pandas.read_excel.
       - If sheet is None: return the FIRST sheet name.
       - If sheet is an int: return that index (0-based for pandas).
       - If sheet is a str: return as-is (pandas will validate)."""
    with pd.ExcelFile(xlsx_path, engine="openpyxl") as xls:
        if sheet is None:
            return xls.sheet_names[0]
        return sheet


def read_column_as_list(xlsx_path: Path, sheet_name: Optional[str], col_letter: str) -> List:
    # Ensure we read a single DataFrame, not a dict
    resolved = resolve_sheet_name(xlsx_path, sheet_name)
    df = pd.read_excel(xlsx_path, sheet_name=resolved, header=None, engine="openpyxl")
    # Now df is a DataFrame
    col_idx = ord(col_letter.upper()) - ord('A')  # 0-based
    if col_idx >= df.shape[1]:
        return []
    series = df.iloc[:, col_idx]
    vals = [None if (isinstance(x, float) and np.isnan(x)) else x for x in series.tolist()]
    # Trim trailing Nones
    while vals and vals[-1] is None:
        vals.pop()
    return vals


def write_columns_to_dest(dst_path: Path, sheet_name: Optional[str], start_row: int, col_letters: List[str], data_cols: List[List]):
    if dst_path.exists():
        wb = load_workbook(dst_path)
        ws = wb[sheet_name] if (sheet_name and sheet_name in wb.sheetnames) else wb.active
    else:
        wb = Workbook()
        ws = wb.active
        if sheet_name:
            ws.title = sheet_name

    max_len = max((len(col) for col in data_cols), default=0)
    for offset, col_letter in enumerate(col_letters):
        col_data = data_cols[offset] if offset < len(data_cols) else []
        for i in range(max_len):
            val = col_data[i] if i < len(col_data) else None
            ws[f"{col_letter}{start_row + i}"] = val

    if "B" in col_letters:
        ws.column_dimensions["B"].width = 20
    if "C" in col_letters:
        ws.column_dimensions["C"].width = 20

    wb.save(dst_path)


def main():
    parser = argparse.ArgumentParser(description="Copy columns B & C from a source Excel into a destination Excel.")
    parser.add_argument("--src", required=True, help="Source .xlsx path")
    parser.add_argument("--dst", required=True, help="Destination .xlsx path")
    parser.add_argument("--src-sheet", default=None, help="Source sheet name or 0-based index (default: first sheet)")
    parser.add_argument("--dst-sheet", default=None, help="Destination sheet name (default: active sheet)")
    parser.add_argument("--start-row", type=int, default=1, help="Destination start row for writing (default: 1)")
    args = parser.parse_args()

    src_path = Path(args.src)
    dst_path = Path(args.dst)

    if not src_path.exists():
        raise SystemExit(f"Source not found: {src_path}")

    # Read B and C from source
    colB = read_column_as_list(src_path, args.src_sheet, "B")
    colC = read_column_as_list(src_path, args.src_sheet, "C")

    # Write into destination B and C
    write_columns_to_dest(dst_path, args.dst_sheet, args.start_row, ["B","C"], [colB, colC])

    print(f"✅ Copied B({len(colB)} rows) and C({len(colC)} rows) from {src_path} to {dst_path} (starting at row {args.start_row}).")


if __name__ == "__main__":
    main()
