"""Prepare current project CSV files for KPGT downstream preprocessing.

KPGT's downstream preprocessing expects each split CSV to contain a `smiles`
column and one or more label columns. This script converts the drug-response
CSV files used by this project, typically `SMILES` + `Classification`, into
the compact `smiles` + `Class` format described in KPGT.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export SMILES/Class CSVs for KPGT.")
    parser.add_argument(
        "--input-root",
        default="Data/processed_data",
        help="Root containing <dataset>/<domain>/<part>.csv files.",
    )
    parser.add_argument(
        "--output-root",
        default="Data/KPGT_downstream_csv",
        help="Root where KPGT-formatted CSVs will be written.",
    )
    parser.add_argument("--dataset", default="PRISM_AUC_crossdomain")
    parser.add_argument("--domains", nargs="+", default=["s1", "t1"])
    parser.add_argument("--parts", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument("--label-column", default="Classification")
    parser.add_argument("--output-label-column", default="Class")
    parser.add_argument(
        "--val-output-name",
        default="valid",
        choices=["val", "valid"],
        help="KPGT examples use valid.csv; keep this default unless your KPGT args use val.",
    )
    return parser.parse_args()


def output_part_name(part: str, val_output_name: str) -> str:
    if part in {"val", "valid"}:
        return val_output_name
    return part


def export_part(
    input_root: Path,
    output_root: Path,
    dataset: str,
    domain: str,
    part: str,
    smiles_column: str,
    label_column: str,
    output_label_column: str,
    val_output_name: str,
) -> Path:
    input_path = input_root / dataset / domain / f"{part}.csv"
    if not input_path.exists() and part == "valid":
        input_path = input_root / dataset / domain / "val.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    missing = [col for col in [smiles_column, label_column] if col not in df.columns]
    if missing:
        raise KeyError(f"{input_path} missing columns: {missing}")

    output_df = df[[smiles_column, label_column]].rename(
        columns={smiles_column: "smiles", label_column: output_label_column}
    )
    output_df = output_df.dropna(subset=["smiles", output_label_column]).reset_index(drop=True)

    out_part = output_part_name(part, val_output_name)
    output_dir = output_root / dataset / domain
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{out_part}.csv"
    output_df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    for domain in args.domains:
        for part in args.parts:
            output_path = export_part(
                input_root=input_root,
                output_root=output_root,
                dataset=args.dataset,
                domain=domain,
                part=part,
                smiles_column=args.smiles_column,
                label_column=args.label_column,
                output_label_column=args.output_label_column,
                val_output_name=args.val_output_name,
            )
            print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
