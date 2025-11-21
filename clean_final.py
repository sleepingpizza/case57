#!/usr/bin/env python3
# clean_final.py

import argparse
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import logging
import sys
import pandapower as pp
import pandapower.networks as pn
import copy


def inverse_permutation(tensor, perms):
    
    undo_inds = torch.argsort(perms, dim=1)
    
    # Expand to match feature dim if necessary
    if tensor.dim() == 3:
        undo_inds = undo_inds.unsqueeze(-1).expand(-1, -1, tensor.shape[-1])
    
    return torch.gather(tensor, 1, undo_inds)

class PowerFlowLoss(nn.Module):
    def __init__(self, net_name="case14", device="cpu"):
        super().__init__()
        logging.info(f"Initializing Physics Engine for {net_name}...")
        if net_name == "case14": net = pn.case14()
        else: raise ValueError(f"Unknown network: {net_name}")
        
        # Run once to initialize Ybus structure
        pp.runpp(net) 
        Y = net._ppc["internal"]["Ybus"]
        
        # Sparse to Dense for PyTorch (assuming small grids like case14/30)
        # For very large grids, sparse tensor ops are better.
        G = torch.from_numpy(Y.real.toarray()).float().to(device)
        B = torch.from_numpy(Y.imag.toarray()).float().to(device)
        
        self.register_buffer("G", G)
        self.register_buffer("B", B)

    def forward(self, v_mag_pu, v_ang_rad, p_target_pu, q_target_pu):
        """
        Args:
            v_mag_pu: Voltage Magnitude (per unit) [Batch, N]
            v_ang_rad: Voltage Angle (RADIANS) [Batch, N]
            p_target_pu: Net Active Power Injection [Batch, N]
            q_target_pu: Net Reactive Power Injection [Batch, N]
        """
        # Create theta difference matrix: theta_i - theta_j
        theta_ij = v_ang_rad.unsqueeze(2) - v_ang_rad.unsqueeze(1)
        
        # Power flow equations
        term_p = self.G * torch.cos(theta_ij) + self.B * torch.sin(theta_ij)
        term_q = self.G * torch.sin(theta_ij) - self.B * torch.cos(theta_ij)
        
        v_j = v_mag_pu.unsqueeze(1) # [B, 1, N]
        
        # P = Vi * sum(Vj * (Gcos + Bsin))
        p_calc = v_mag_pu * torch.sum(v_j * term_p, dim=2)
        q_calc = v_mag_pu * torch.sum(v_j * term_q, dim=2)
        
        # MSE Loss on power mismatch
        loss_p = (p_calc - p_target_pu) ** 2
        loss_q = (q_calc - q_target_pu) ** 2
        
        return loss_p.mean() + loss_q.mean()



class FinetuneDataset(Dataset):
    def __init__(self, X, Y, indices, means, stds):
        """
        X: [TotalSamples, N, TokenDim] (P, Q, Types)
        Y: [TotalSamples, N, 2]        (V, Theta)
        indices: List of indices to use (subsetting)
        means, stds: Global normalization stats
        """
        self.X = torch.from_numpy(X[indices]).float()
        self.Y = torch.from_numpy(Y[indices]).float()
        
        # Store RAW injections (Canonical Order) for Physics Loss
        self.raw_P_canonical = self.X[:, :, 0].clone()
        self.raw_Q_canonical = self.X[:, :, 1].clone()
        
        # Normalize Inputs
        self.in_means = torch.from_numpy(means[:-2]).float() # P, Q, Types
        self.in_stds = torch.from_numpy(stds[:-2]).float()
        self.X = (self.X - self.in_means) / (self.in_stds + 1e-8)
        
        # Normalize Targets (V, Theta)
        self.out_means = torch.from_numpy(means[-2:]).float()
        self.out_stds = torch.from_numpy(stds[-2:]).float()
        # Note: Y is usually stored as [V_pu, Theta_deg] in the npz
        self.Y = (self.Y - self.out_means) / (self.out_stds + 1e-8)

        self.num_buses = self.X.shape[1]

    def __len__(self): 
        return self.X.shape[0]

    def __getitem__(self, idx):
        x_sample = self.X[idx]  # [N, Din]
        y_sample = self.Y[idx]  # [N, 2]
        
        # Canonical Injections (Do not shuffle these!)
        p_raw = self.raw_P_canonical[idx]
        q_raw = self.raw_Q_canonical[idx]
        
        # Permute the Input/Target for the Model
        perm = torch.randperm(self.num_buses)
        x_shuffled = x_sample[perm]
        y_shuffled = y_sample[perm]
        
        return x_shuffled, perm, y_shuffled, p_raw, q_raw

def load_data(npz_path):
    data = np.load(npz_path)
    X = data['X_tokens']
    Y = data['Y_targets'] 
    
    full_state = np.concatenate([X, Y], axis=-1)
    means = full_state.mean(axis=(0,1))
    stds = full_state.std(axis=(0,1))
    
    # --- CRITICAL FIX: PREVENT EXPLODING LOSS ---
    # If std is too small (near 0), normalization blows up. 
    # We clamp the minimum std to 0.001.
    stds = np.maximum(stds, 1e-3)
    
    # Debugging: Print stats to confirm they look healthy
    print(f"DEBUG: Means: {means}")
    print(f"DEBUG: Stds:  {stds}")
    
    return X, Y, means, stds

# ==========================================
# 3. MODEL ARCHITECTURE
# ==========================================

class MAEModel(nn.Module):
    def __init__(self, token_dim, embed_dim, num_buses, num_layers=6, num_heads=8):
        super().__init__()
        self.token_embedding = nn.Linear(token_dim, embed_dim)
        self.node_embedding = nn.Embedding(num_buses, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # No decoder here, the Solver acts as the decoder

    def forward(self, x, node_ids):
        x_emb = self.token_embedding(x)
        node_emb = self.node_embedding(node_ids)
        return self.encoder(x_emb + node_emb)

class IterativeSolver(nn.Module):
    def __init__(self, pretrained_mae: MAEModel, embed_dim: int, out_dim: int = 2, steps=5):
        super().__init__()
        self.steps = steps
        # Borrow weights from Pretrained MAE
        self.token_embedding = pretrained_mae.token_embedding
        self.node_embedding = pretrained_mae.node_embedding
        self.encoder = pretrained_mae.encoder
        
        # Lightweight Solution Head
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, out_dim)
        )
        
        # Zero-init the final layer to start with small updates
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x_static, node_ids):
        """
        x_static: [B, N, In_Features] (P, Q, Type) - Normalized
        node_ids: [B, N] - Permutation indices
        """
        B, N, _ = x_static.shape
        device = x_static.device
        
        # Initial Guess (Zero or Mean)
        curr_v = torch.zeros((B, N, 1), device=device) 
        curr_theta = torch.zeros((B, N, 1), device=device)
        
        all_steps = []
        
        for _ in range(self.steps):
            # Concatenate static inputs with current guess
            # Shapes: x_static [B,N,D], curr_v [B,N,1], curr_theta [B,N,1]
            x_in = torch.cat([x_static, curr_v, curr_theta], dim=-1)
            
            # Embed and Encode
            x_emb = self.token_embedding(x_in)
            node_emb = self.node_embedding(node_ids)
            latents = self.encoder(x_emb + node_emb)
            
            # Predict Update
            delta = self.head(latents)
            
            # Update State
            curr_v = curr_v + delta[:, :, 0:1]
            curr_theta = curr_theta + delta[:, :, 1:2]
            
            all_steps.append(torch.cat([curr_v, curr_theta], dim=-1))
            
        return all_steps

# ==========================================
# 4. MAIN EXECUTION
# ==========================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to pre-trained MAE or previous stage solver")
    p.add_argument("--data_path", required=True, help="Path to training .npz")
    p.add_argument("--val_data_path", type=str, default=None, help="Path to validation .npz (ground truth)")
    p.add_argument("--stats_path", type=str, default=None, help="Path to .npz containing normalization stats")
    p.add_argument("--outdir", required=True)
    p.add_argument("--subset_size", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--embed_dim", type=int, default=64) 
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--lambda_phys", type=float, default=0.1, help="Weight of physics loss")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grid_name", type=str, default="case14") 
    p.add_argument("--unsupervised", action="store_true", help="If true, ignore MSE loss and use only Physics")
    
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.StreamHandler(sys.stdout)])

    # --- 1. Load Statistics (Crucial for Denormalization) ---
    stats_source = args.stats_path if args.stats_path else args.data_path
    logging.info(f"Loading Normalization Stats from: {stats_source}")
    _, _, means, stds = load_data(stats_source)

    # --- 2. Load Training Data ---
    logging.info(f"Loading Training Data from: {args.data_path}")
    X_train, Y_train, _, _ = load_data(args.data_path)
    
    rng = np.random.RandomState(args.seed)
    indices = np.arange(X_train.shape[0])
    rng.shuffle(indices)
    
    # If unsupervised, we might be using 10k unlabeled samples
    actual_subset = min(args.subset_size, len(indices))
    train_ds = FinetuneDataset(X_train, Y_train, indices[:actual_subset], means, stds)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    # --- 3. Load Validation Data ---
    if args.val_data_path:
        logging.info(f"Loading Validation Data from: {args.val_data_path}")
        X_val, Y_val, _, _ = load_data(args.val_data_path)
        val_ds = FinetuneDataset(X_val, Y_val, np.arange(len(X_val))[:200], means, stds)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    else:
        val_loader = train_loader 

    # --- 4. Setup Device & Stats ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Prepare Denormalization tensors
    # Means shape: [P, Q, Type..., V, Theta]
    # We need the last two for V and Theta
    out_means_gpu = torch.tensor(means[-2:], device=device).float().view(1, 1, 2)
    out_stds_gpu  = torch.tensor(stds[-2:],  device=device).float().view(1, 1, 2)

    # --- 5. Initialize Models ---
    # Token Dim = P + Q + TypeDims + V + Theta. 
    # Note: IterativeSolver inputs [P, Q, Type, V_guess, Th_guess], so input dim matches full token dim.
    token_dim = X_train.shape[2] + Y_train.shape[2] 
    
    mae = MAEModel(token_dim=token_dim, embed_dim=args.embed_dim, num_buses=X_train.shape[1], num_layers=args.num_layers).to(device)
    solver = IterativeSolver(mae, args.embed_dim, steps=args.steps).to(device)
    
    logging.info(f"Loading Checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    
    # Flexible Loading (Can load MAE-only or Full-Solver checkpoints)
    if 'model_state' in ckpt: 
        state_dict = ckpt['model_state']
    else:
        state_dict = ckpt

    try:
        solver.load_state_dict(state_dict, strict=True)
        logging.info("Loaded Full Solver Checkpoint.")
    except:
        logging.info("Key mismatch (likely loading MAE into Solver). Loading strictly matching keys...")
        # Filter keys
        model_dict = solver.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        solver.load_state_dict(model_dict)

    # --- 6. Loss & Optimizer ---
    phys_criterion = PowerFlowLoss(net_name=args.grid_name, device=device)
    mse_criterion = nn.MSELoss()
    
    optimizer = optim.AdamW(solver.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- 7. Training Loop ---
    best_val_metric = float('inf')

    for epoch in range(args.epochs):
        solver.train()
        
        # Freeze encoder for first few epochs to stabilize the Head
        if epoch < 5:
            solver.encoder.requires_grad_(False)
            solver.token_embedding.requires_grad_(False)
            solver.node_embedding.requires_grad_(False)
        else:
            solver.encoder.requires_grad_(True)
            solver.token_embedding.requires_grad_(True)
            solver.node_embedding.requires_grad_(True)

        train_loss_accum = 0.0
        
        for batch_idx, (x_shuffled, perms, y_shuffled, p_raw, q_raw) in enumerate(train_loader):
            # Move to Device
            x_shuffled = x_shuffled.to(device)
            perms = perms.to(device)
            y_shuffled = y_shuffled.to(device) # Normalized Targets
            p_raw = p_raw.to(device)           # Canonical, Physical P
            q_raw = q_raw.to(device)           # Canonical, Physical Q
            
            optimizer.zero_grad()
            
            # Forward Pass (returns list of intermediate steps)
            step_outputs = solver(x_shuffled, perms)
            
            total_loss = 0.0
            
            # Calculate Loss for each step (improves gradient flow)
            for i, preds_shuffled_norm in enumerate(step_outputs):
                step_weight = (i + 1) / len(step_outputs)
                
                # A. Supervised Loss (MSE)
                # Compare Normalized Output vs Normalized Ground Truth
                loss_sup = mse_criterion(preds_shuffled_norm, y_shuffled)
                
                # B. Physics Loss (Unsupervised)
                loss_phys = torch.tensor(0.0, device=device)
                
                if args.unsupervised or (epoch > 5): # Delay physics loss slightly
                    # 1. Un-shuffle (Inverse Permutation) -> Canonical Order
                    preds_canonical_norm = inverse_permutation(preds_shuffled_norm, perms)
                    
                    # 2. Denormalize -> Physical Units
                    # preds are [B, N, 2] (V, Theta)
                    preds_phys = preds_canonical_norm * out_stds_gpu + out_means_gpu
                    
                    v_pu = preds_phys[:, :, 0]       # Magnitude
                    theta_deg = preds_phys[:, :, 1]  # Angle (Degree)
                    theta_rad = torch.deg2rad(theta_deg) # Convert to Radians
                    
                    # 3. Physics Engine
                    loss_phys = phys_criterion(v_pu, theta_rad, p_raw, q_raw)

                # Combine
                if args.unsupervised:
                    total_loss += step_weight * loss_phys
                else:
                    total_loss += step_weight * (loss_sup + args.lambda_phys * loss_phys)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(solver.parameters(), 1.0)
            optimizer.step()
            
            train_loss_accum += total_loss.item()

        # --- Validation ---
        solver.eval()
        val_phys, val_v_err, val_ang_err = 0.0, 0.0, 0.0
        
        with torch.no_grad():
            for x_shuffled, perms, y_shuffled, p_raw, q_raw in val_loader:
                x_shuffled, perms = x_shuffled.to(device), perms.to(device)
                y_shuffled = y_shuffled.to(device)
                p_raw, q_raw = p_raw.to(device), q_raw.to(device)
                
                # Get final step only
                final_preds_shuffled = solver(x_shuffled, perms)[-1]
                
                # 1. Physics Validation
                preds_canonical = inverse_permutation(final_preds_shuffled, perms)
                preds_phys = preds_canonical * out_stds_gpu + out_means_gpu
                v_rad = torch.deg2rad(preds_phys[:,:,1])
                val_phys += phys_criterion(preds_phys[:,:,0], v_rad, p_raw, q_raw).item()
                
                # 2. MAE Validation (Normalized Space)
                # Comparing Shuffled Output vs Shuffled Ground Truth is valid for MAE
                # But usually we want physical error
                
                # Denormalize Targets for true error
                y_phys = y_shuffled * out_stds_gpu + out_means_gpu
                
                # Since both preds and targets are shuffled same way, we can compare directly
                # But preds_phys is un-shuffled. Let's just use the un-shuffled version for clarity
                
                # Un-shuffle targets too for consistent metric calculation
                y_canonical = inverse_permutation(y_shuffled, perms)
                y_phys_canonical = y_canonical * out_stds_gpu + out_means_gpu
                
                abs_err = torch.abs(preds_phys - y_phys_canonical)
                val_v_err += abs_err[:, :, 0].mean().item()
                val_ang_err += abs_err[:, :, 1].mean().item()

        num_batches = len(val_loader)
        avg_phys = val_phys / num_batches
        avg_v = val_v_err / num_batches
        avg_ang = val_ang_err / num_batches
        
        scheduler.step()
        
        logging.info(f"Epoch {epoch+1:03d} | Loss: {train_loss_accum/len(train_loader):.4f} | "
                     f"Phys: {avg_phys:.5f} | V_Err: {avg_v:.4f} pu | Ang_Err: {avg_ang:.4f} deg")

        # Save Best
        metric = avg_phys if args.unsupervised else avg_v
        if metric < best_val_metric:
            best_val_metric = metric
            torch.save({"model_state": solver.state_dict()}, os.path.join(args.outdir, "solver_best.pt"))

if __name__ == "__main__":
    main()