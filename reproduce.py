"""Rebuild the final submission (v15) from the cached stage-0 measurements, and check every stage against its saved output.

    python reproduce.py            # stages 1-3, about 5 minutes on a laptop CPU
    python reproduce.py --full     # also re-run the stage-1 simulation from scratch (adds about 2 minutes)

Each stage overwrites its output files in place. The script compares them with copies taken before the run and stops at
the first mismatch. Run it from the repository root.
"""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "SOIL_ROOT": str(ROOT).replace("\\", "/")}
PY = [sys.executable, "-B"]


def run(cmd, cwd):
    print(f"$ {' '.join(cmd[2:])}   (in {Path(cwd).relative_to(ROOT) or '.'})", flush=True)
    subprocess.run(PY + cmd[2:] if cmd[:2] == PY else cmd, cwd=cwd, env=ENV, check=True,
                   stdout=subprocess.DEVNULL)


def snapshot(paths, tmp):
    for p in paths:
        shutil.copy2(ROOT / p, Path(tmp) / Path(p).name)


def check(paths, tmp):
    for p in paths:
        a = pd.read_csv(ROOT / p).set_index("sample_id").select_dtypes("number")
        b = pd.read_csv(Path(tmp) / Path(p).name).set_index("sample_id").select_dtypes("number")
        diff = float((a - b).abs().max().max())
        print(f"  {p}: max difference {diff:.6f}")
        if diff > 0:
            sys.exit(f"MISMATCH in {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="re-run research/codex9/factor.py (the stage-1 simulation)")
    args = ap.parse_args()
    if not (ROOT / "sample_submission.csv").exists():
        sys.exit("Copy sample_submission.csv from the competition's Data page into the repository root first.")
    with tempfile.TemporaryDirectory() as tmp:
        print("Stage 1: scenario model -> research/codex9/candidate_private_median.csv (submitted as v11)")
        out1 = ["research/codex9/candidate_private_median.csv"]
        snapshot(out1, tmp)
        if args.full:
            run(PY + ["research/codex9/factor.py", "--draws", "1500000", "--pairs", "420000", "--keep", "1300"], ROOT)
        run(PY + ["research/codex9/decision.py"], ROOT)
        check(out1, tmp)

        print("Stage 2: second sand set -> research/opus7/sand_rows.csv")
        out2 = ["research/opus7/rows_final_pooled.csv", "research/opus7/rows_shared_2.csv", "research/opus7/sand_rows.csv"]
        snapshot(out2, tmp)
        for script in ("p04_final.py", "p05_shared.py", "p06_write.py"):
            run(PY + [script], ROOT / "research/opus7")
        check(out2, tmp)

    print("Stage 3: assemble v15")
    run(PY + ["build_v15.py", "--out", "submission_rebuilt.csv"], ROOT)
    a = (ROOT / "submission_rebuilt.csv").read_bytes().replace(b"\r\n", b"\n")
    b = (ROOT / "submission_v15_local.csv").read_bytes().replace(b"\r\n", b"\n")
    print("submission_rebuilt.csv is byte-identical to the submitted v15 file:", a == b)
    if a != b:
        sys.exit(1)


if __name__ == "__main__":
    main()
