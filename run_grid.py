#fix parallelism asap asap
#!/usr/bin/env python3
#run_grid.py
import argparse
import subprocess
import sys
import os
import time
import datetime
import json
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

LOCK_WAIT = 0.5 

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def acquire_lock(lock_path: Path, wait_interval=LOCK_WAIT, timeout=600):
    
    start = time.time()
    while True:
        try:
            # exclusive create (fail if exists)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            
            return True
        except FileExistsError:
            
            if time.time() - start > timeout:
                return False
            time.sleep(wait_interval)

def release_lock(lock_path: Path):
    try:
        lock_path.unlink()
    except Exception:
        pass

def run_cmd(cmd, cwd=None, env=None, capture=True):
   
    if capture:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return proc.returncode, proc.stdout
    else:
        proc = subprocess.run(cmd, cwd=cwd, env=env)
        return proc.returncode, None

def generate_dataset_if_needed(m: int, data_file: Path, python_exec: str, seed: int, force_regen: bool, runlog_file: Path):
    
    data_file.parent.mkdir(parents=True, exist_ok=True)
    if data_file.exists() and not force_regen:
        with runlog_file.open("a", encoding="utf-8") as f:
            f.write(f"[DATA] exists, skipping generation: {data_file}\n")
        return True, "exists"

    lock_path = data_file.with_suffix(data_file.suffix + ".lock")
    got_lock = acquire_lock(lock_path)
    if not got_lock:
        with runlog_file.open("a", encoding="utf-8") as f:
            f.write(f"[DATA][ERROR] could not acquire lock for {data_file}\n")
        return False, "lock_error"

    try:
      
        if data_file.exists() and not force_regen:
            with runlog_file.open("a", encoding="utf-8") as f:
                f.write(f"[DATA] created by another worker while waiting: {data_file}\n")
            return True, "created_by_other"

        cmd = [
            python_exec, "generate_data_new.py",
            "--num_samples", str(m),
            "--output_path", str(data_file),
            "--seed", str(seed)
        ]
        with runlog_file.open("a", encoding="utf-8") as f:
            f.write(f"[DATA][CMD] {' '.join(cmd)} at {datetime.datetime.now().isoformat()}\n")
            f.flush()

        rc, out = run_cmd(cmd, capture=True)
        with runlog_file.open("a", encoding="utf-8") as f:
            f.write(out + "\n")
            f.write(f"[DATA] rc={rc}\n")
        if rc != 0:
            return False, f"gen_failed_rc_{rc}"
        # success
        return True, "generated"
    finally:
        release_lock(lock_path)

def run_single_run(n: int, m: int, mask_ratio: float, args, runlog_lock, top_runlog_path: Path):
    
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    data_file = data_dir / f"m_{m}.npz"
    outdir = results_dir / f"n_{n}_m_{m}_mask_{mask_ratio}"
    outdir.mkdir(parents=True, exist_ok=True)
    per_run_log = outdir / "run.log"

    metrics_path = outdir / "metrics.json"
    if metrics_path.exists() and args.skip_completed and not args.force_rerun:
        summary = {"n": n, "m": m, "status": "skipped_existing_metrics", "outdir": str(outdir)}
        with runlog_lock:
            with top_runlog_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")
        return summary

    
    gen_ok, gen_msg = generate_dataset_if_needed(m, data_file, args.python, args.seed, args.force_regen, top_runlog_path)
    if not gen_ok:
        summary = {"n": n, "m": m, "status": "gen_failed", "reason": gen_msg, "outdir": str(outdir)}
        with runlog_lock:
            with top_runlog_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")
        return summary

    
    try:
        sha = sha256_of_file(data_file)
    except Exception as e:
        sha = None

   
    check_cmd = [
        args.python, "check_new.py",
        "--num_views", str(n),
        "--data_path", str(data_file),
        "--outdir", str(outdir),
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--mask_ratio", str(mask_ratio),
        "--embed_dim", str(args.embed_dim),
        "--num_layers", str(args.num_layers),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--patience", str(args.patience),
    ]

    with per_run_log.open("w", encoding="utf-8") as prunef:
        prunef.write(f"[RUN] start n={n} m={m} at {datetime.datetime.now().isoformat()}\n")
        prunef.write(f"[RUN][CMD] {' '.join(check_cmd)}\n")
        prunef.flush()

        rc, out = run_cmd(check_cmd, capture=True)
        prunef.write(out + "\n")
        prunef.write(f"[RUN] rc={rc}\n")
        prunef.flush()

    status = "ok" if rc == 0 else "train_failed"
    summary = {
        "n": n,
        "m": m,
        "status": status,
        "rc": rc,
        "outdir": str(outdir),
        "dataset_sha256": sha,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    with runlog_lock:
        with top_runlog_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    return summary

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--m_list", nargs="+", type=int,
                   default=[10000, 9000, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1000, 500, 200, 100])
    p.add_argument("--n_list", nargs="+", type=int, default=[1,2,3,4,5])
    p.add_argument("--mask_list", nargs="+", type=float, default=[0.75],
                   help="List of mask ratios to sweep over (e.g. 0.5 0.75)")
    p.add_argument("--python", type=str, default=sys.executable, help="Python interpreter to use for child scripts")
    p.add_argument("--force_regen", action="store_true", help="Force regenerate datasets even if cached")
    p.add_argument("--force_rerun", action="store_true", help="Force re-run training even if metrics.json exists (overrides skip_completed)")
    p.add_argument("--skip_completed", action="store_true", help="Skip runs where metrics.json already exists in outdir (safe resume)")
    p.add_argument("--max_workers", type=int, default=1, help="Number of parallel workers to run ")
    p.add_argument("--epochs", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--mask_ratio", type=float, default=0.75)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=25)

    args = p.parse_args()

    data_dir = Path(args.data_dir); data_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir); results_dir.mkdir(parents=True, exist_ok=True)

    top_runlog_path = results_dir / f"runlog_{datetime.datetime.now().strftime('%Y%m%dT%H%M%S')}.log"
    with top_runlog_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({
            "seed": args.seed,
            "m_list": args.m_list,
            "n_list": args.n_list,
            "mask_list": args.mask_list,
            "started": datetime.datetime.now().isoformat()
        }, indent=2) + "\n")

    # n ko bahar, m and mask inside
    tasks = [(n, m, mask) for n in args.n_list for m in args.m_list for mask in args.mask_list]

    runlog_lock = threading.Lock()

    results = []
    if args.max_workers == 1:
        
        for (n, m, mask) in tasks:
            summary = run_single_run(n, m, mask, args, runlog_lock, top_runlog_path)
            results.append(summary)
    else:
        
        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            future_to_task = {ex.submit(run_single_run, n, m, mask, args, runlog_lock, top_runlog_path): (n, m, mask) for (n, m, mask) in tasks}
            for fut in as_completed(future_to_task):
                (n, m, mask) = future_to_task[fut]
                try:
                    summary = fut.result()
                except Exception as e:
                    summary = {"n": n, "m": m, "mask_ratio": mask, "status": "exception", "error": str(e)}
                    with runlog_lock:
                        with top_runlog_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(summary) + "\n")
                results.append(summary)

    
    summary_path = results_dir / "sweep_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"completed_at": datetime.datetime.now().isoformat(), "results": results}, f, indent=2)

    print(f"Sweep finished. Top-level runlog: {top_runlog_path}")


if __name__ == "__main__":
    main()