"""Demo: Generate all mock data + produce all figures.

Run this single script to see all visualization outputs:
    python scripts/demo_all_figures.py

Output figures will appear in figures/ directory.
"""

import subprocess
import sys
import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 60)
print("SUAD-NR v3.2 — Full Figure Demo (Mock Data)")
print("=" * 60)

scripts = [
    ("Step 1: Generating mock experiment results...",
     [sys.executable, "scripts/generate_mock_results.py"]),
    
    ("Step 2: Fig 5.5 — AL curves (Cell2Cell, GDSC2)...",
     [sys.executable, "notebooks/fig5_5_curves.py",
      "--results", "results/mock/exp1_cell2cell",
      "--output", "figures/fig5_5_cell2cell.png",
      "--title", "Experiment 1: Cell-to-Cell (GDSC2 s1→t1)"]),
    
    ("Step 3: Fig 5.6 — AL curves (Cell2Organoid)...",
     [sys.executable, "notebooks/fig5_5_curves.py",
      "--results", "results/mock/exp2_cell2organoid",
      "--output", "figures/fig5_6_cell2organoid.png",
      "--title", "Experiment 2: Cell-to-Organoid (GDSC→COAD)"]),
    
    ("Step 4: Fig 5.7 — Patient inference bootstrap...",
     [sys.executable, "notebooks/fig5_7_patient_bars.py",
      "--results", "results/mock/exp3_patient",
      "--output", "figures/fig5_7_patient_inference.png"]),
    
    ("Step 5: Fig 5.12 — t-SNE sample selection...",
     [sys.executable, "scripts/fig5_12_tsne.py",
      "--results", "results/mock/tsne",
      "--output", "figures/fig5_12_tsne.png"]),
    
    ("Step 6: Fig 5.13 — Case study heatmap...",
     [sys.executable, "scripts/fig5_13_case_study.py",
      "--output", "figures/fig5_13_case_study.png"]),
    
    ("Step 7: Fig ablation — Ablation study...",
     [sys.executable, "notebooks/fig5_ablation.py",
      "--results", "results/mock/ablation",
      "--output", "figures/fig5_ablation.png"]),
]

for desc, cmd in scripts:
    print(f"\n{desc}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR: {result.stderr}")
    else:
        print(f"  {result.stdout.strip()}")

print("\n" + "=" * 60)
print("Done! All figures saved to figures/ directory.")
print("=" * 60)
print("\nGenerated figures:")
if os.path.exists("figures"):
    for f in sorted(os.listdir("figures")):
        if f.endswith(('.png', '.pdf')):
            print(f"  - figures/{f}")
