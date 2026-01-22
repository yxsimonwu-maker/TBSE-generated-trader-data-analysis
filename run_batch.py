import os
import random
import time
import subprocess
from pathlib import Path


def unique_seed():
    # NumPy-friendly: [0, 2**32-2]
    return (int(time.time() * 1_000_000) ^ random.getrandbits(31)) % (2**32 - 1)


def build_outfile(cfg_name, counts, run_idx, seed, out_dir: Path) -> Path:
    # counts are in TBSE order: ZIC, ZIP, GDX, AA, GVWY, SHVR
    zic, zip_, gdx, aa, gvwy, shvr = counts
    sched = f"{zic}-{zip_}-{gdx}-{aa}-{gvwy}-{shvr}"
    # Example:
    # trades_A_baseline_sched_0-0-0-9-9-0__run01__seed123456.csv
    fname = (
        f"trades_{cfg_name}_sched_{sched}__"
        f"run{run_idx:02d}__seed{seed}.csv"
    )
    return out_dir / fname


def run_one(cfg_name, cfg_counts, run_idx):
    out_dir = Path("batch_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = unique_seed()
    out_path = build_outfile(cfg_name, cfg_counts, run_idx, seed, out_dir)

    print(f"=== Running {cfg_name} run {run_idx:02d} seed={seed} -> {out_path.name} ===")

    env = os.environ.copy()
    env["TBSE_SEED"] = str(seed)
    env["TBSE_OUTFILE"] = str(out_path)

    # remove stale output from any previous attempt
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)

    # TBSE CLI expects exactly 6 integers
    cmd = ["python3", "tbse.py", *[str(x) for x in cfg_counts]]
    res = subprocess.run(cmd, env=env)

    if res.returncode != 0:
        raise RuntimeError(f"TBSE failed with return code {res.returncode}")

    if not out_path.exists():
        # Fallback: TBSE might still be writing to trades.csv (if tbse.py wasn't patched yet)
        fallback = Path("trades.csv")
        if fallback.exists():
            fallback.rename(out_path)
        else:
            raise FileNotFoundError(f"Expected output CSV was not created: {out_path}")

    print(f"Saved: {out_path}")


# TBSE expects 6 integers: ZIC, ZIP, GDX, AA, GVWY, SHVR
CONFIGS = {
    # Moderate configs (same total traders = 12) in TBSE order: ZIC, ZIP, GDX, AA, GVWY, SHVR
    "C_heavy2":    [3, 3, 0, 3, 3, 0],  # ZIP + SHVR
    "A_baseline2": [0, 0, 0, 6, 6, 0],  # AA + GVWY
    "B_mixed2":    [4, 0, 4, 0, 0, 4],  # ZIC + GDX + AA
}


if __name__ == "__main__":
    for cfg_name, cfg_counts in CONFIGS.items():
        for i in range(1, 6):
            run_one(cfg_name, cfg_counts, i)