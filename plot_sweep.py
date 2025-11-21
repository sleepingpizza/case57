"""
plot_sweep.py

Aggregate experiment `metrics.json` files produced by `run_grid.py` and plot best validation MSE
across (n, m, mask) combinations.

Outputs:
 - results/sweep_plots/heatmap_mask_<mask>.png  (heatmap of best_val_mse with n on y, m on x)
 - results/sweep_plots/lines_by_n.png          (line plot: x=m, y=best_val_mse, one line per mask, faceted by n)

Usage:
    python plot_sweep.py --results_dir results --out_dir results/sweep_plots

The script only requires matplotlib and the Python standard library. If pandas/seaborn are installed
it will use them for nicer plots, but they are optional.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any
import math

# plotting libs (optional)
try:
    import pandas as pd
except Exception:
    pd = None

try:
    import seaborn as sns
except Exception:
    sns = None

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def find_metrics_files(results_dir: Path) -> List[Path]:
    return list(results_dir.rglob('metrics.json'))


def parse_metrics_file(path: Path) -> Dict[str, Any]:
    try:
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to read {path}: {e}")

    # prefer fields in the metrics file, fall back to file path
    n = data.get('num_views')
    mask = data.get('mask_ratio')
    best_val_mse = data.get('best_val_mse')
    m = None

    # try to infer m from data_path
    data_path = data.get('data_path')
    if data_path:
        # expect something like .../data/m_500.npz
        try:
            name = Path(data_path).name
            if name.startswith('m_') and name.endswith('.npz'):
                m = int(name[len('m_'):-len('.npz')])
        except Exception:
            m = None

    # fallback parse path components (folder name like n_1_m_500_mask_0.75)
    if (n is None) or (m is None) or (mask is None):
        # inspect parent directories for patterns
        for part in path.parents:
            p = part.name
            if p.startswith('n_') and 'm_' in p:
                # split by underscores
                parts = p.split('_')
                try:
                    for i, tok in enumerate(parts):
                        if tok == 'n' or parts[i].startswith('n'):
                            # formats: n_25 OR n_25_m_500_mask_0.75
                            pass
                except Exception:
                    pass
                # simple parsing using known keys
                try:
                    for seg in parts:
                        if seg.startswith('n') and seg[1:].isdigit():
                            n = n or int(seg[1:])
                        if seg.startswith('m') and seg[1:].isdigit():
                            m = m or int(seg[1:])
                        if seg.startswith('mask'):
                            # mask_0.75
                            try:
                                mask = mask or float(seg.split('mask')[-1].lstrip('_'))
                            except Exception:
                                pass
                except Exception:
                    pass

    final_val_mse = data.get('final_val_mse')

    return {'path': str(path), 'n': n, 'm': m, 'mask': mask, 'best_val_mse': best_val_mse, 'final_val_mse': final_val_mse, 'raw': data}


def aggregate_metrics(results_dir: Path) -> List[Dict[str, Any]]:
    files = find_metrics_files(results_dir)
    rows = []
    for f in files:
        try:
            row = parse_metrics_file(f)
            # only keep rows with numeric best_val_mse and n/m/mask
            if row['best_val_mse'] is None:
                continue
            if row['n'] is None or row['m'] is None or row['mask'] is None:
                # still include but skip later; for now try to coerce types
                continue
            rows.append(row)
        except Exception as e:
            print(f"Warning: skipping {f}: {e}")
    return rows


def plot_heatmaps(df, out_dir: Path):
    masks = sorted(df['mask'].unique())
    out_dir.mkdir(parents=True, exist_ok=True)
    for mask in masks:
        sub = df[df['mask'] == mask]
        pivot = sub.pivot_table(index='n', columns='m', values='best_val_mse', aggfunc='mean')
        # sort axes
        pivot = pivot.sort_index(axis=0).sort_index(axis=1)

        plt.figure(figsize=(max(6, pivot.shape[1]*0.5), max(4, pivot.shape[0]*0.5)))
        title = f'Best val MSE (mask={mask})'
        if sns is not None:
            sns.heatmap(pivot, annot=True, fmt='.4f', cmap='viridis')
            plt.title(title)
        else:
            plt.imshow(pivot.values, aspect='auto', cmap='viridis')
            plt.colorbar()
            plt.yticks(range(len(pivot.index)), pivot.index)
            plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45)
            plt.title(title)
        fname = out_dir / f'heatmap_mask_{str(mask).replace('.', '_')}.png'
        plt.tight_layout()
        plt.savefig(fname)
        plt.close()
        print(f'Saved {fname}')


def plot_lines(df, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # line plot: for each n, plot best_val_mse vs m, with one line per mask
    ns = sorted(df['n'].unique())
    masks = sorted(df['mask'].unique())

    # create a subplot grid
    cols = min(4, len(ns))
    rows = math.ceil(len(ns) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows), squeeze=False)

    for idx, n in enumerate(ns):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]
        sub = df[df['n'] == n]
        for mask in masks:
            sub2 = sub[sub['mask'] == mask]
            sub2 = sub2.sort_values('m')
            if sub2.empty:
                continue
            ax.plot(sub2['m'], sub2['best_val_mse'], marker='o', label=str(mask))
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('m (num samples)')
        ax.set_ylabel('best_val_mse (log scale)')
        ax.set_title(f'n={n}')
        ax.grid(True)
        ax.legend(title='mask')

    # hide empty axes
    total = rows*cols
    for idx in range(len(ns), total):
        r = idx // cols
        c = idx % cols
        axes[r][c].axis('off')

    plt.tight_layout()
    fname = out_dir / 'lines_by_n.png'
    plt.savefig(fname)
    plt.close()
    print(f'Saved {fname}')


def plot_lines_by_mask(df, out_dir: Path):
    """One subplot per mask: plot best_val_mse vs m with one line per n."""
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = sorted(df['mask'].unique())
    ns = sorted(df['n'].unique())

    cols = min(4, len(masks))
    rows = math.ceil(len(masks) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows), squeeze=False)

    for idx, mask in enumerate(masks):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]
        sub = df[df['mask'] == mask]
        for n in ns:
            sub2 = sub[sub['n'] == n].sort_values('m')
            if sub2.empty:
                continue
            ax.plot(sub2['m'], sub2['best_val_mse'], marker='o', label=f'n={n}')
        ax.set_xscale('log')
        ax.set_xlabel('m (num samples)')
        ax.set_ylabel('best_val_mse')
        ax.set_title(f'mask={mask}')
        ax.grid(True)
        ax.legend(title='n')

    # hide empty axes
    total = rows*cols
    for idx in range(len(masks), total):
        r = idx // cols
        c = idx % cols
        axes[r][c].axis('off')

    plt.tight_layout()
    fname = out_dir / 'lines_by_mask.png'
    plt.savefig(fname)
    plt.close()
    print(f'Saved {fname}')


def plot_best_and_final_vs_n_by_m(df, out_dir: Path):
    """Plot two panels: left = best_val_mse vs N, right = final_val_mse vs N.
    Each line corresponds to a different m (num samples). If multiple mask values
    exist for the same (n,m) pair the function averages them.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ms = sorted(df['m'].unique())
    ns = sorted(df['n'].unique())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    panels = [('best_val_mse', 'Best MSE vs Number of Views'), ('final_val_mse', 'Final MSE vs Number of Views')]

    for ax, (col, title) in zip(axes, panels):
        for m in ms:
            sub = df[df['m'] == m]
            # group by n and average across masks if needed
            grouped = sub.groupby('n')[col].mean().reindex(ns)
            if grouped.isna().all():
                continue
            ax.plot(ns, grouped.values, marker='o', label=f'M={m}')
        ax.set_xscale('linear')
        ax.set_yscale('log')
        ax.set_xlabel('N (Number of Views)')
        ax.set_ylabel(col.replace('_', ' ').title())
        ax.set_title(title)
        ax.grid(True)

    # put legend to the right
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title='M (num samples)', loc='center right')

    plt.tight_layout(rect=[0, 0, 0.88, 1.0])
    fname = out_dir / 'best_and_final_vs_n.png'
    plt.savefig(fname)
    plt.close()
    print(f'Saved {fname}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', type=str, default='results')
    p.add_argument('--out_dir', type=str, default=None)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / 'sweep_plots'

    rows = aggregate_metrics(results_dir)
    if not rows:
        print('No metrics found or none with complete fields (n,m,mask,best_val_mse).')
        return

    if pd is not None:
        df = pd.DataFrame(rows)
    else:
        # fallback: build simple lists
        import statistics
        cols = ['n', 'm', 'mask', 'best_val_mse']
        data = {c: [r[c] for r in rows] for c in cols}
        # simple conversion to a minimal DataFrame-like object using pandas if available
        try:
            import numpy as np
            class SimpleDF:
                def __init__(self, data):
                    self._data = data
                def __getitem__(self, k):
                    return self._data[k]
                def sort_values(self, col):
                    idx = sorted(range(len(self._data['m'])), key=lambda i: self._data[col][i])
                    return SimpleDF({c: [self._data[c][i] for i in idx] for c in self._data})
                def pivot_table(self, index, columns, values, aggfunc=None):
                    raise RuntimeError('pivot_table requires pandas')
            df = SimpleDF(data)
            print('Note: pandas not installed; many plotting features will be limited.')
        except Exception:
            print('Install pandas for better aggregation and plotting: pip install pandas')
            return

    # ensure numeric types
    df['n'] = df['n'].astype(float).astype(int)
    df['m'] = df['m'].astype(int)
    df['mask'] = df['mask'].astype(float)
    df['best_val_mse'] = df['best_val_mse'].astype(float)

    plot_out = out_dir
    plot_heatmaps(df, plot_out)
    plot_lines(df, plot_out)
    plot_lines_by_mask(df, plot_out)
    plot_best_and_final_vs_n_by_m(df, plot_out)


if __name__ == '__main__':
    main()
