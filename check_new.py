# check_new.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import random
import math
import matplotlib.pyplot as plt
import time
import logging
import sys
import argparse
import json
import datetime

# --- Argument Parsing ---
parser = argparse.ArgumentParser()
parser.add_argument("--num_views", type=int, default=4, help="N = number of masks/views")
parser.add_argument("--seed", type=int, default=42, help="Random seed")
parser.add_argument("--outdir", type=str, default="grid_results", help="Where to write all outputs")
parser.add_argument("--epochs", type=int, default=1500, help="Max pretraining epochs")
parser.add_argument("--data_path", type=str, default=None, help="Path to dataset .npz")
parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
parser.add_argument("--mask_ratio", type=float, default=0.75, help="Masking ratio")
parser.add_argument("--embed_dim", type=int, default=64, help="Embedding dimension")
parser.add_argument("--num_layers", type=int, default=4, help="Number of transformer layers")
parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")
args = parser.parse_args()

os.makedirs(args.outdir, exist_ok=True)

# --- Logging Setup ---
for h in logging.root.handlers[:]:
    logging.root.removeHandler(h)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(args.outdir, "training_log.log")),
        logging.StreamHandler(sys.stdout)
    ]
)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def plot_losses(train_mse, val_mse, title="Loss Curve", save_path="loss_curve.png"):
    plt.figure(figsize=(12, 7))
    plt.plot(train_mse, label="Train masked MSE")
    plt.plot(val_mse, label="Val masked MSE")
    plt.yscale("log")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (Log Scale)", fontsize=12)
    plt.title(title, fontsize=16)
    plt.legend(fontsize=10)
    plt.grid(True, which="both", linestyle='--', linewidth=0.5)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Loss curve saved to {save_path}")

# --- Dataset with Permutation (Shuffling) ---
class PretrainingDataset(Dataset):
    def __init__(self, data):
        self.data = torch.from_numpy(data.astype(np.float32))
        self.num_buses = data.shape[1]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        sample = self.data[idx]  # Shape: [num_buses, token_dim]
        
        # CRITICAL FIX: Randomly permute (shuffle) the buses
        # This forces the model to learn physics, not "Row 0 is Slack Bus"
        perm_indices = torch.randperm(self.num_buses)
        shuffled_sample = sample[perm_indices]
        
        return shuffled_sample, perm_indices

# --- Collate Function ---
def make_multi_view_collate_maskV(mask_ratio=0.75, num_views=2):
    def collate_fn(batch):
        # Batch is a list of tuples: [(tokens, perm), (tokens, perm), ...]
        tokens_list, perms_list = zip(*batch)
        
        batch_tokens = torch.stack(tokens_list, dim=0) # [B, N, D]
        batch_perms = torch.stack(perms_list, dim=0)   # [B, N]
        
        B, nb, td = batch_tokens.shape
        
        # Generate Masks (applied to the already shuffled sequence)
        masks = torch.zeros((num_views, B, nb), dtype=torch.bool)
        num_to_mask = max(1, int(math.floor(mask_ratio * nb)))
        
        for v in range(num_views):
            for i in range(B):
                # We mask random indices in the shuffled sequence
                idxs = np.random.choice(nb, size=num_to_mask, replace=False)
                masks[v, i, idxs] = True
                
        mask_feat = torch.zeros((num_views, B, nb, td), dtype=torch.bool)
        # We only want to reconstruct Vmag (-2) and Vang (-1)
        mask_feat[..., -2:] = masks.unsqueeze(-1).expand(-1, -1, -1, 2)
        
        return {
            "tokens": batch_tokens, 
            "perms": batch_perms,     # Pass the node IDs to the model
            "masks": masks, 
            "mask_feat": mask_feat, 
            "targets": batch_tokens.clone()
        }
    return collate_fn

# --- Model Architecture ---
class MAEModel(nn.Module):
    def __init__(self, token_dim, embed_dim, num_buses, num_layers=8, num_heads=8):
        super().__init__()
        self.token_embedding = nn.Linear(token_dim, embed_dim)
        
        # CRITICAL FIX: Use explicit Node Embeddings instead of Positional Embeddings
        # This allows us to identify "Bus 0" even if it appears at Index 5.
        self.node_embedding = nn.Embedding(num_buses, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Linear(embed_dim, token_dim)

    def forward(self, x, node_ids):
        # x: [Batch, Seq_Len, Token_Dim]
        # node_ids: [Batch, Seq_Len] (The original indices of the buses)
        
        # 1. Embed features
        x_emb = self.token_embedding(x)
        
        # 2. Add Node Identity Embedding (Lookup based on original ID)
        node_emb = self.node_embedding(node_ids)
        x_in = x_emb + node_emb
        
        # 3. Encode
        x_out = self.encoder(x_in)
        
        # 4. Decode
        return self.decoder(x_out)

# --- Training Loop ---
def train_one_epoch_maskV_packed(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    for batch in dataloader:
        tokens  = batch["tokens"].to(device, non_blocking=True)
        perms   = batch["perms"].to(device, non_blocking=True) # Get Node IDs
        maskf   = batch["mask_feat"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        K = maskf.shape[0]

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0

        for v in range(K):
            # BERT-style masking: Set masked tokens to 0 (Mean)
            masked = tokens.masked_fill(maskf[v], 0.0)
            
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                # Pass 'perms' so model knows which bus is which
                preds = model(masked, perms)
                
                denom = maskf[v].float().sum() + 1e-8
                loss_v = (((preds - targets) ** 2) * maskf[v].float()).sum() / denom

            scaler.scale(loss_v / float(K)).backward()
            loss_sum += loss_v.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        total_loss += (loss_sum / float(K))
    return total_loss / len(dataloader)

# --- Validation Loop ---
@torch.no_grad()
def validate_maskV_packed(model, dataloader, device):
    model.eval()
    total_mse, total_mae = 0.0, 0.0
    for batch in dataloader:
        tokens  = batch["tokens"].to(device, non_blocking=True)
        perms   = batch["perms"].to(device, non_blocking=True)
        maskf   = batch["mask_feat"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        K = maskf.shape[0]

        mse_sum, mae_sum = 0.0, 0.0
        for v in range(K):
            # We must pass perms (node IDs) here too!
            preds = model(tokens.masked_fill(maskf[v], 0.0), perms)
            
            denom = maskf[v].float().sum() + 1e-8
            mse_sum += ((((preds - targets) ** 2) * maskf[v].float()).sum() / denom).item()
            mae_sum += ((torch.abs(preds - targets) * maskf[v].float()).sum() / denom).item()

        total_mse += mse_sum / float(K)
        total_mae += mae_sum / float(K)
    return total_mse / len(dataloader), total_mae / len(dataloader)

# --- Data Loading ---
def get_dataloaders(npz_path, pretrain_frac=0.9, batch_size_pre=128, mask_ratio=0.75, num_views=2, seed=42):
    data = np.load(npz_path)
    full_tokens = np.concatenate([data['X_tokens'], data['Y_targets']], axis=-1).astype(np.float32)

    num_samples = full_tokens.shape[0]
    indices = np.arange(num_samples)
    np.random.RandomState(seed).shuffle(indices)

    # Normalization (Calculate statistics on training set only)
    num_pretrain_pool = max(1, int(pretrain_frac * num_samples))
    pretrain_pool_indices = indices[:num_pretrain_pool]
    
    means = full_tokens[pretrain_pool_indices].mean(axis=(0, 1))
    stds = full_tokens[pretrain_pool_indices].std(axis=(0, 1)) + 1e-8
    full_tokens = (full_tokens - means[None, None, :]) / stds[None, None, :]

    # Split Train/Val
    num_train = int(0.9 * len(pretrain_pool_indices))
    train_indices = pretrain_pool_indices[:num_train]
    val_indices = pretrain_pool_indices[num_train:]

    train_ds = PretrainingDataset(full_tokens[train_indices])
    val_ds = PretrainingDataset(full_tokens[val_indices])

    collate_fn = make_multi_view_collate_maskV(mask_ratio=mask_ratio, num_views=num_views)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size_pre, shuffle=True,
                              collate_fn=collate_fn, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size_pre, shuffle=False,
                            collate_fn=collate_fn, pin_memory=True, drop_last=True)

    metadata = {"means": means, "stds": stds}
    return {"pretrain_loader": train_loader, "pretrain_val_loader": val_loader, "metadata": metadata}

# --- Main Training Routine ---
def pretrain_main(dataloaders, token_dim, num_buses, outdir, embed_dim, num_layers, epochs, lr, weight_decay, patience, device):
    model = MAEModel(token_dim, embed_dim, num_buses, num_layers=num_layers).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    best_val, patience_count = float('inf'), 0
    training_losses, val_mse_losses, val_mae_losses = [], [], []
    
    logging.info("--- Starting Pre-training ---")
    start_time = time.time()
    
    for epoch in range(epochs):
        train_loss = train_one_epoch_maskV_packed(model, dataloaders['pretrain_loader'], optimizer, device)
        val_mse, val_mae = validate_maskV_packed(model, dataloaders['pretrain_val_loader'], device)

        training_losses.append(train_loss)
        val_mse_losses.append(val_mse)
        val_mae_losses.append(val_mae)
        
        if epoch % 10 == 0:
            logging.info(f"Epoch {epoch+1:03d}/{epochs} | Train Loss: {train_loss:.6e} | Val MSE: {val_mse:.6e}")

        scheduler.step(val_mse)

        if val_mse < best_val:
            best_val = val_mse
            patience_count = 0
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch
            }, os.path.join(outdir, "mae_best.pt"))
        else:
            patience_count += 1
            if patience_count >= patience:
                logging.info(f"Early stopping at epoch {epoch+1}")
                break

    total_time = time.time() - start_time
    logging.info(f"Training finished in {total_time/60:.1f} min.")
    plot_losses(training_losses, val_mse_losses, save_path=os.path.join(outdir, "pretraining_loss_curve.png"))
    
    return {"best_val_mse": float(best_val), "final_val_mse": float(val_mse_losses[-1])}

# --- Analysis ---
def analyze_model_performance(model, dataloader, device, metadata, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    all_preds, all_targets, all_masks = [], [], []
    
    with torch.no_grad():
        for batch in dataloader:
            tokens = batch["tokens"].to(device)
            perms = batch["perms"].to(device)
            mask_feat = batch["mask_feat"][0] # Analyze first view
            targets = batch["targets"].to(device)
            
            masked_tokens = tokens.clone().masked_fill_(mask_feat.to(tokens.device), 0.0)
            preds = model(masked_tokens, perms)
            
            means = torch.tensor(metadata['means'], device=device)
            stds = torch.tensor(metadata['stds'], device=device)

            all_preds.append((preds * stds + means).cpu().numpy())
            all_targets.append((targets * stds + means).cpu().numpy())
            all_masks.append(mask_feat.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    all_masks = np.concatenate(all_masks).astype(bool)
    
    # Voltage Magnitude (index -2) and Angle (index -1)
    vmag_preds = all_preds[:, :, -2][all_masks[:, :, -2]]
    vmag_actuals = all_targets[:, :, -2][all_masks[:, :, -2]]
    vang_preds = all_preds[:, :, -1][all_masks[:, :, -1]]
    vang_actuals = all_targets[:, :, -1][all_masks[:, :, -1]]

    # Plot Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    ax1.scatter(vmag_actuals, vmag_preds, alpha=0.3, s=15)
    ax1.plot([vmag_actuals.min(), vmag_actuals.max()], [vmag_actuals.min(), vmag_actuals.max()], 'r--')
    ax1.set_title("Voltage Magnitude |V|")
    ax1.set_xlabel("Actual"); ax1.set_ylabel("Predicted")

    ax2.scatter(vang_actuals, vang_preds, alpha=0.3, s=15)
    ax2.plot([vang_actuals.min(), vang_actuals.max()], [vang_actuals.min(), vang_actuals.max()], 'r--')
    ax2.set_title("Voltage Angle theta")
    ax2.set_xlabel("Actual"); ax2.set_ylabel("Predicted")
    plt.savefig(os.path.join(save_dir, "reconstruction_scatter.png"))
    plt.close()

# --- Entry Point ---
def main():
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Device: {device}")

    data_path = args.data_path or "dataset_ieee57.npz"
    if not os.path.exists(data_path):
        from generate_data_new import generate_data
        generate_data(num_samples=2000, output_path=data_path, seed=args.seed)

    data_archive = np.load(data_path)
    token_dim = data_archive["X_tokens"].shape[2] + data_archive["Y_targets"].shape[2]
    num_buses = data_archive["X_tokens"].shape[1]

    loaders = get_dataloaders(data_path, batch_size_pre=args.batch_size, mask_ratio=args.mask_ratio, num_views=args.num_views, seed=args.seed)

    metrics = pretrain_main(loaders, token_dim, num_buses, args.outdir, args.embed_dim, args.num_layers, args.epochs, args.lr, args.weight_decay, args.patience, device)

    # Post-training
    best_model = MAEModel(token_dim, args.embed_dim, num_buses, args.num_layers).to(device)
    checkpoint = torch.load(os.path.join(args.outdir, "mae_best.pt"), map_location=device)
    best_model.load_state_dict(checkpoint["model_state"])

    analyze_model_performance(best_model, loaders["pretrain_val_loader"], device, loaders["metadata"], os.path.join(args.outdir, "analysis_plots"))

    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()