"""Run the whole project from the raw PADS files to every table and figure of the course report.

    python run_all.py --nshards 8                 # every CPU step (about 1 to 2 hours with 8 processes)
    python run_all.py --nshards 8 --scratch       # also retrain the two exploratory networks from random weights (GPU)
    python run_all.py --nshards 8 --stage3        # also stage 3: test T4 and its exploratory arms (GPU, about 9 hours)
    python run_all.py --rocket-python PATH        # also refit MiniRocket in its own environment (see README)

Each step writes to out/. Training steps save fold assignments and fitted models, and the prediction steps only
load saved models and never retrain. Without the flags, the GPU networks and MiniRocket are not refitted and their
saved predictions in out/ are used. No step loads a pretrained network (tests/test_no_pretrained.py).
"""
import argparse, subprocess, sys, os, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA = ROOT / "data" / "preprocessed"
URL = "https://physionet.org/files/parkinsons-disease-smartwatch/1.0.0/preprocessed/"


def download():
    (DATA / "movement").mkdir(parents=True, exist_ok=True)
    if not (DATA / "file_list.csv").exists():
        urllib.request.urlretrieve(URL + "file_list.csv", DATA / "file_list.csv")
    (DATA / "questionnaire").mkdir(parents=True, exist_ok=True)
    for i in range(1, 470):
        f = DATA / "movement" / f"{i:03d}_ml.bin"
        if not f.exists() or f.stat().st_size != 515328:
            urllib.request.urlretrieve(URL + f"movement/{i:03d}_ml.bin", f)
        f = DATA / "questionnaire" / f"{i:03d}_ml.bin"
        if not f.exists():
            urllib.request.urlretrieve(URL + f"questionnaire/{i:03d}_ml.bin", f)


def step(args, nshards=1):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print(">>", " ".join(args), f"({nshards} process{'es' if nshards > 1 else ''})", flush=True)
    if nshards == 1:
        subprocess.run([sys.executable] + args, cwd=SRC, check=True, env=env)
        return
    ps = [subprocess.Popen([sys.executable] + args + ["--shard", str(i), "--nshards", str(nshards)], cwd=SRC, env=env)
          for i in range(nshards)]
    if any(p.wait() for p in ps):
        sys.exit("a shard failed")
    subprocess.run([sys.executable] + args + ["--merge"], cwd=SRC, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--scratch", action="store_true", help="retrain Scratch_net and Scratch_gyro_net (GPU)")
    ap.add_argument("--stage3", action="store_true", help="run stage 3, test T4 and its arms (GPU)")
    ap.add_argument("--rocket-python", default="", help="python of the MiniRocket environment (aeon 1.6.0)")
    a = ap.parse_args()
    download()
    # planned study
    step(["features.py"])
    step(["h1_spread.py"])
    step(["train.py"], a.nshards)
    step(["predict.py"])
    step(["train.py", "--shuffle-labels", "--splits", "1"], min(a.nshards, 5))
    step(["predict.py", "--task", "pd_vs_dd_shuffled"])
    step(["train.py", "--task", "pd_vs_hc", "--splits", "1"], min(a.nshards, 5))
    step(["predict.py", "--task", "pd_vs_hc"])
    step(["extra_experiments.py"], a.nshards)
    step(["analyze.py"])
    step(["extensions.py", "train"])        # networks, autoencoder and free RDA (GPU if present); questionnaire models
    step(["extensions.py", "predict"])
    step(["analyze_ext.py"])
    # follow-up (PREREGISTRATION.md): tests T1 and T2 and the exploratory models; no pretrained network
    step(["variance_retained.py"])
    step(["trust.py"])
    step(["repeatability.py"])
    step(["tremor_features.py"])
    for part in ("T", "QC"):
        step(["blocks.py", "train", "--part", part])
        step(["blocks.py", "predict", "--part", part])
    for stage in ("train", "predict", "table"):
        step(["clinical_only.py", stage])
    if a.rocket_python:
        for i in range(6):
            run_with(a.rocket_python, ["rocket.py", "train", "--shard", str(i), "--nshards", "6"])
        run_with(a.rocket_python, ["rocket.py", "predict"])
    if a.scratch:
        for stage in ("train", "predict", "log"):
            step(["finetune.py", stage])
        for stage in ("train", "predict", "log", "table"):
            step(["finetune_gyro.py", stage])
    step(["analysis_v2.py"])
    step(["extra_pairs.py"])
    step(["addendum.py"])
    # post-hoc checks from saved predictions only (confusion matrices, operating points, repeat sensitivity)
    step(["confusion.py"])
    step(["operating_points.py"])
    step(["repeat_sensitivity.py"])
    # stage 3 (PREREGISTRATION_STAGE3.md): GPU only
    if a.stage3:
        step(["deep_raw.py", "shuffled"])
        step(["deep_raw.py", "train", "--all"])
        step(["deep_raw.py", "predict", "--all"])
        step(["deep_raw.py", "log"])
        step(["analysis_s3.py", "t4"])
        # exploratory arms (Section 8 of PREREGISTRATION_STAGE3.md), in the fixed order; E4 also for LDA on the CPU
        step(["deep_raw_arms.py", "lda-e4"], a.nshards)
        for arm in ("E1", "E2", "E3", "E4", "E5"):
            step(["deep_raw_arms.py", "train", "--arm", arm])
            step(["deep_raw_arms.py", "predict", "--arm", arm])
            step(["analysis_s3.py", "arm", arm])
        step(["deep_raw_arms.py", "predict", "--arm", "E6"])
        step(["analysis_s3.py", "arm", "E6"])
    print("done: see out/tables and out/figures")


def run_with(python, args):
    """Run one step with another Python (the MiniRocket environment)."""
    print(">>", python, " ".join(args), flush=True)
    subprocess.run([python] + args, cwd=SRC, check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))


if __name__ == "__main__":
    main()
