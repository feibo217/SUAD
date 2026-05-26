"""Run KPGT drug-feature extraction for datasets in this project.

This script is the single entry point from the current project:

1. Convert project split CSVs, e.g. `SMILES` + `Classification`, into KPGT's
   downstream format, `smiles` + `Class`.
2. Call KPGT's `preprocess_downstream_dataset.py`.
3. Call KPGT's `extract_features.py` and write npz files back to this project.

Example:
    python scripts/extract_kpgt_drug_features.py --dataset PRISM_AUC_crossdomain --domains s1 t1
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KPGT_ROOT = Path(r"D:\AL_FB\药物反应_主动迁移\预训练提表征\KPGT-main\KPGT-main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract KPGT drug features for a project dataset.")
    parser.add_argument("--dataset", default="GDSC2_AUC_crossdomain", help="Dataset name under Data/processed_data.")
    parser.add_argument("--domains", nargs="+", default=["s1", "t1"], help="Domain folders, e.g. s1 t1.")
    parser.add_argument("--parts", nargs="+", default=["train", "val", "test"], help="Split files to process.")
    parser.add_argument("--input-root", default=str(PROJECT_ROOT / "Data" / "processed_data"))
    parser.add_argument("--work-root", default=str(PROJECT_ROOT / "Data" / "KPGT_downstream_csv"))
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "Data" / "KPGT_npz_file"))
    parser.add_argument("--kpgt-root", default=str(DEFAULT_KPGT_ROOT), help="Path to KPGT-main project root.")
    parser.add_argument("--model-path", default="src/model/pretrained/base/base.pth", help="KPGT checkpoint path.")
    parser.add_argument("--config", default="base", help="KPGT model config name.")
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument("--label-column", default="Classification")
    parser.add_argument("--output-label-column", default="Class")
    parser.add_argument("--val-output-name", default="valid", choices=["val", "valid"])
    parser.add_argument("--path-length", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=1000,
                        help="Max rows per chunk for preprocess/inference.")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Workers for KPGT preprocessing (use 1 on Windows if memory is tight).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers for feature extraction (0 is safest on Windows).")
    parser.add_argument("--force-cpu", action="store_true",
                        help="Force CPU inference to avoid CUDA DLL / page-file errors.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used to run KPGT scripts.")
    parser.add_argument("--skip-prepare", action="store_true", help="Use existing KPGT-formatted CSV files.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Skip KPGT graph/fingerprint/descriptor preprocessing.")
    return parser.parse_args()


def output_part_name(part: str, val_output_name: str) -> str:
    if part in {"val", "valid"}:
        return val_output_name
    return part


def prepare_kpgt_csvs(args: argparse.Namespace) -> None:
    input_root = Path(args.input_root)
    work_root = Path(args.work_root)

    for domain in args.domains:
        for part in args.parts:
            input_path = input_root / args.dataset / domain / f"{part}.csv"
            if not input_path.exists() and part == "valid":
                input_path = input_root / args.dataset / domain / "val.csv"
            if not input_path.exists():
                raise FileNotFoundError(f"Input CSV not found: {input_path}")

            df = pd.read_csv(input_path)
            missing = [col for col in [args.smiles_column, args.label_column] if col not in df.columns]
            if missing:
                raise KeyError(f"{input_path} missing columns: {missing}")

            out_df = df[[args.smiles_column, args.label_column]].rename(
                columns={
                    args.smiles_column: "smiles",
                    args.label_column: args.output_label_column,
                }
            )
            out_df = out_df.dropna(subset=["smiles", args.output_label_column]).reset_index(drop=True)

            out_part = output_part_name(part, args.val_output_name)
            output_dir = work_root / args.dataset / domain
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{out_part}.csv"
            out_df.to_csv(output_path, index=False)
            print(f"[prepare] wrote {output_path} ({len(out_df)} rows)")


def run_command(command: list[str], cwd: Path, env: dict | None = None) -> None:
    print("[run] " + " ".join(f'"{item}"' if " " in item else item for item in command))
    subprocess.run(command, cwd=str(cwd), check=True, env=env)


def main() -> None:
    args = parse_args()
    kpgt_root = Path(args.kpgt_root)
    if not kpgt_root.exists():
        raise FileNotFoundError(f"KPGT root not found: {kpgt_root}")

    dataparts = [output_part_name(part, args.val_output_name) for part in args.parts]
    child_env = os.environ.copy()
    if args.force_cpu:
        child_env["CUDA_VISIBLE_DEVICES"] = ""

    if not args.skip_prepare:
        prepare_kpgt_csvs(args)

    if not args.skip_preprocess:
        run_command(
            [
                args.python,
                "scripts/preprocess_downstream_dataset.py",
                "--data_path",
                str(Path(args.work_root)),
                "--dataset",
                args.dataset,
                "--tasks",
                *args.domains,
                "--dataparts",
                *dataparts,
                "--smiles_column",
                "smiles",
                "--label_columns",
                args.output_label_column,
                "--path_length",
                str(args.path_length),
                "--chunk_size",
                str(args.chunk_size),
                "--n_jobs",
                str(args.n_jobs),
            ],
            cwd=kpgt_root,
            env=child_env,
        )

    run_command(
        [
            args.python,
            "scripts/extract_features.py",
            "--data_path",
            str(Path(args.work_root)),
            "--output_path",
            str(Path(args.output_root)),
            "--dataset",
            args.dataset,
            "--tasks",
            *args.domains,
            "--dataparts",
            *dataparts,
            "--config",
            args.config,
            "--model_path",
            args.model_path,
            "--batch_size",
            str(args.batch_size),
            "--num_workers",
            str(args.num_workers),
            "--chunk_size",
            str(args.chunk_size),
        ],
        cwd=kpgt_root,
        env=child_env,
    )

    print(f"[done] KPGT features saved under {Path(args.output_root)}")


if __name__ == "__main__":
    main()
