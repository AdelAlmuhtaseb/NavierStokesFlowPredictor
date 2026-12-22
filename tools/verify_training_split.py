"""Which simulations was this checkpoint trained on?

train.py normalises the outputs with a mean and std computed over the fluid cells of exactly the training samples,
and stores them in the checkpoint. Recomputing them from the first N samples of the official training file and getting
the same numbers proves the model was trained on those N samples (and so never saw a test simulation).
A "last N" control must NOT match, which shows the check can tell data apart.
  python tools/verify_training_split.py --checkpoint results/unet_airfrans_g64_b32_e300.pt
Writes results/training_split_check.csv.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]

def stats(imgs, fields):
    X = torch.tensor(imgs); Y = torch.tensor(fields)
    if X.ndim == 3: X = X.unsqueeze(1)
    fl = 1 - X[:, :1]; cnt = fl.sum()
    mean = (Y * fl).sum((0, 2, 3), keepdim=True) / cnt
    std = (((Y - mean) ** 2 * fl).sum((0, 2, 3), keepdim=True) / cnt).sqrt()
    return mean.flatten(), std.flatten()

def close(a, b): return bool(torch.allclose(a, b, rtol=1e-4, atol=1e-6))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "results/unet_airfrans_g64_b32_e300.pt"))
    ap.add_argument("--train-data", default=str(ROOT / "data/airfrans_train_g64.npz")); ap.add_argument("--out", default=str(ROOT / "results/training_split_check.csv"))
    a = ap.parse_args()
    try: ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    except TypeError: ck = torch.load(a.checkpoint, map_location="cpu")
    mean, std = torch.as_tensor(ck["mean"]).flatten().float(), torch.as_tensor(ck["std"]).flatten().float()
    d = np.load(a.train_data); n_file = len(d["imgs"]); imgs, fields = d["imgs"], d["fields"]
    cand = []                                       # prefixes to test: the recorded count, plus the 80 % train.py default split
    if "ntrain" in ck: cand.append(int(ck["ntrain"]))
    cand += [int(0.8 * n_file), n_file]
    matched = next((n for n in dict.fromkeys(cand) if 0 < n <= n_file and close(*[t for t in (stats(imgs[:n], fields[:n])[0], mean)]) and close(stats(imgs[:n], fields[:n])[1], std)), 0)
    n_ctrl = matched or cand[0]; ctrl = close(stats(imgs[-n_ctrl:], fields[-n_ctrl:])[0], mean) and close(stats(imgs[-n_ctrl:], fields[-n_ctrl:])[1], std) if n_ctrl < n_file else False
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["checkpoint", "recorded_ntrain", "train_file_size", "matched_first_n", "control_last_n_matches"])
        w.writerow([Path(a.checkpoint).name, ck.get("ntrain", ""), n_file, matched, ctrl])
    print(f"checkpoint: {a.checkpoint}\nrecorded ntrain in checkpoint: {ck.get('ntrain', 'not stored')}\ntraining file holds {n_file} simulations (official training split)")
    if matched: print(f"MATCH: the stored normalisation statistics equal those of the FIRST {matched} simulations of the official training split.\n"
                      f"       So this model was trained on those {matched} simulations only; it never saw a test simulation.")
    else: print("NO MATCH with any first-N prefix of the official training file. Do NOT claim this model was trained only on the official training split.")
    print(f"control (last {n_ctrl} simulations) matches: {ctrl}  (should be False)")

if __name__ == "__main__": main()
