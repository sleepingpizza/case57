#!/usr/bin/env python3
# clean_sweep.py
import os
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--data_dir", default="data")
    # Model Architecture (Must match pre-training)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=4)
    
    # Training Hyperparameters
    parser.add_argument("--ft_epochs", type=int, default=50)
    parser.add_argument("--subset_size", type=int, default=1000, help="Size of labeled data")
    parser.add_argument("--lambda_phys", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=5)
    
    args = parser.parse_args()

    results_path = Path(args.results_dir)
    experiments = list(results_path.glob("n_*_m_*_mask_*"))
    
    print(f"Found {len(experiments)} experiments.")

    for exp_dir in experiments:
        # 1. Identify Checkpoints and Data
        mae_ckpt = exp_dir / "mae_best.pt"
        
        # Parse M from folder name to find the matching Labeled Dataset
        try:
            m_val = int(exp_dir.name.split('_')[3])
        except:
            continue
        
        labeled_data = Path(args.data_dir) / f"m_{m_val}.npz"
        unlabeled_data = Path(args.data_dir) / "unlabeled_10k.npz"
        
        # Output Folders
        stage1_out = exp_dir / "stage1_supervised"
        stage2_out = exp_dir / "stage2_unsupervised"
        
        stage1_ckpt = stage1_out / "solver_best.pt"
        stage2_ckpt = stage2_out / "solver_best.pt"

        if not mae_ckpt.exists():
            continue

        print(f"\n=== Processing {exp_dir.name} ===")

        # ---------------------------------------------------------
        # STAGE 1: SUPERVISED WARM-UP
        # Train on Labeled Data, Validate on Labeled Data
        # ---------------------------------------------------------
        if not stage1_ckpt.exists():
            print(">> Running Stage 1 (Supervised)...")
            cmd_s1 = [
                sys.executable, "clean_final.py",
                "--checkpoint", str(mae_ckpt),
                "--data_path", str(labeled_data),
                "--val_data_path", str(labeled_data),
                "--outdir", str(stage1_out),
                "--subset_size", str(args.subset_size), # e.g. 1000
                "--epochs", str(args.ft_epochs),
                "--lambda_phys", str(args.lambda_phys),
                "--embed_dim", str(args.embed_dim),
                "--num_layers", str(args.num_layers),
                "--steps", str(args.steps)
            ]
            try:
                subprocess.run(cmd_s1, check=True)
            except subprocess.CalledProcessError:
                print("Stage 1 Failed.")
                continue
        else:
            print(">> Stage 1 already done.")

        # ---------------------------------------------------------
        # STAGE 2: UNSUPERVISED REFINEMENT (The Nuclear Option)
        # Train on Unlabeled Data (10k)
        # Normalize using Labeled Stats (--stats_path)
        # Validate on Labeled Data (to track true accuracy)
        # ---------------------------------------------------------
        if stage1_ckpt.exists() and not stage2_ckpt.exists():
            print(">> Running Stage 2 (Unsupervised)...")
            cmd_s2 = [
                sys.executable, "clean_final.py",
                "--checkpoint", str(stage1_ckpt),      # Start from Stage 1 result
                "--data_path", str(unlabeled_data),    # Train on 10k Unlabeled
                "--val_data_path", str(labeled_data),  # Validate on Truth
                "--stats_path", str(labeled_data),     # <--- CRITICAL FIX: Freeze Stats
                "--outdir", str(stage2_out),
                "--subset_size", "10000",              # Use all unlabeled data
                "--epochs", str(args.ft_epochs),
                "--unsupervised",                      # Flag: Ignore dummy targets
                "--embed_dim", str(args.embed_dim),
                "--num_layers", str(args.num_layers),
                "--steps", str(args.steps)
            ]
            try:
                subprocess.run(cmd_s2, check=True)
            except subprocess.CalledProcessError:
                print("Stage 2 Failed.")
        else:
            print(">> Stage 2 already done (or Stage 1 missing).")

if __name__ == "__main__":
    main()