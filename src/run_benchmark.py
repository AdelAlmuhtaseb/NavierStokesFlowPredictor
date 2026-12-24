"""Reproduce the benchmark with one command (resumable).

For each AirfRANS task and random seed: convert the data (once), train on the task's TRAINING split only
(80/20 train/validation inside train.py), then evaluate ONCE on the task's untouched test split, and append a row to
results/benchmark.csv.

  full      in-distribution test split
  reynolds  test cases at Reynolds numbers outside the training range   (extrapolation)
  aoa       test cases at angles of attack outside the training range   (extrapolation)

Example (needs the AirfRANS data; the first run downloads/converts it, training then takes a while):
  python src/run_benchmark.py --tasks full reynolds aoa --seeds 0 1 2 --epochs 100 --base 16
"""
from __future__ import annotations
import argparse, csv, re, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["task", "seed", "base", "epochs", "div_weight", "n_train", "n_val", "n_test", "rel_l2_u", "rel_l2_v", "rel_l2_cp", "rel_l2_mean", "ms_per_sample", "checkpoint"]

def split_file(data_dir: Path, task: str, split: str, grid: int) -> Path:
    return data_dir / (f"airfrans_{split}_g{grid}.npz" if task == "full" else f"airfrans_{task}_{split}_g{grid}.npz")

def run(cmd, capture=False):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, text=True, capture_output=capture)

def done_keys(path: Path):
    if not path.exists(): return set()
    with path.open(newline="") as f:
        return {(r["task"], r["seed"], r["base"], r["epochs"], f"{float(r.get('div_weight') or 0):g}") for r in csv.DictReader(f)}

def ensure_schema(path: Path):
    """Older benchmark.csv files have no div_weight column: add it (value 0) so old and new rows can share one file."""
    if not path.exists(): return
    with path.open(newline="") as f: rows = list(csv.DictReader(f))
    if not rows or "div_weight" in rows[0]: return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for r in rows: r["div_weight"] = "0"; w.writerow({k: r.get(k, "") for k in FIELDS})

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=["full", "reynolds", "aoa"], choices=["full", "scarce", "reynolds", "aoa"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--base", type=int, default=16); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--div-weight", type=float, default=0.0, help="weight of the zero-divergence (incompressibility) training penalty; 0 = off")
    ap.add_argument("--grid", type=int, default=64); ap.add_argument("--root", default="data/Dataset", help="folder with the raw AirfRANS data")
    ap.add_argument("--data-dir", default="data"); ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--out", default="results/benchmark.csv"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    data_dir, out = ROOT / a.data_dir, ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    py = sys.executable; ensure_schema(out); finished = done_keys(out)
    for task in a.tasks:
        tr, te = split_file(data_dir, task, "train", a.grid), split_file(data_dir, task, "test", a.grid)
        if not (tr.exists() and te.exists()):
            if not a.skip_convert and not a.dry_run and not (ROOT / a.root).exists():
                sys.exit(f"The AirfRANS data was not found at {a.root}. Download it first with:  python src/download.py")
            if a.skip_convert: sys.exit(f"Missing {tr} or {te}. Run without --skip-convert to create them.")
            conv = [py, "src/convert_airfrans.py", "--root", a.root, "--out-dir", a.data_dir, "--grid", a.grid, "--task", task]
            if a.dry_run: print("$", " ".join(map(str, conv)))
            else: run(conv)
        for seed in a.seeds:
            key = (task, str(seed), str(a.base), str(a.epochs), f"{a.div_weight:g}")
            if key in finished: print(f"skip {key}: already in {out.name}"); continue
            name = f"bench_{task}_b{a.base}_e{a.epochs}" + (f"_div{a.div_weight:g}" if a.div_weight > 0 else "") + f"_s{seed}"; ckpt = f"results/{name}.pt"; per = f"results/{name}_test.csv"
            train = [py, "src/train.py", "--model", "unet", "--data", tr.relative_to(ROOT), "--epochs", a.epochs, "--batch", a.batch,
                     "--lr", a.lr, "--sched", "cosine", "--base", a.base, "--seed", seed, "--name", name]
            if a.div_weight > 0: train += ["--div-weight", a.div_weight]
            ev = [py, "src/evaluate_airfrans_test.py", "--data", te.relative_to(ROOT), "--checkpoint", ckpt, "--out", per]
            if a.dry_run: print("$", " ".join(map(str, train))); print("$", " ".join(map(str, ev))); continue
            t0 = time.time(); run(train); print(f"training took {time.time() - t0:.0f}s")
            text = run(ev, capture=True).stdout; print(text)
            ms = float(re.search(r"Mean inference time: ([0-9.]+) ms/sample", text).group(1))
            with open(ROOT / per, newline="") as f: rows = list(csv.reader(f))
            mean_row = next(r for r in rows if r[0] == "MEAN"); n_test = sum(1 for r in rows[1:] if r[0] not in ("MEAN", "MEDIAN", "P90"))
            n_all = int(np.load(tr)["imgs"].shape[0]); n_tr = int(0.8 * n_all)
            new = not out.exists()
            with out.open("a", newline="") as f:
                w = csv.writer(f)
                if new: w.writerow(FIELDS)
                w.writerow([task, seed, a.base, a.epochs, f"{a.div_weight:g}", n_tr, n_all - n_tr, n_test, *[f"{float(v):.6f}" for v in mean_row[1:5]], f"{ms:.4f}", ckpt])
            print(f"recorded {task} seed {seed}: mean relative L2 {float(mean_row[4]) * 100:.2f}%")
if __name__ == "__main__": main()
