# src/scratch_encoder.py
"""Input and network body of the two exploratory networks trained from random weights, Scratch_net (finetune.py)
and Scratch_gyro_net (finetune_gyro.py). Course version: pretrained components from the earlier prototype
were removed (the course does not allow pretrained models); what is left is needed to train or score these two networks.

The network body is the harnet10 architecture of the ssl-wearables repository (Yuan et al.), fetched as code through
torch.hub and always built with random starting weights (pretrained=False). No pretrained weights are loaded.
The GPU settings are the ones every network of the project uses: no TF32, deterministic cuDNN, no CPU fallback."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import torch
from scipy.signal import resample_poly
from config import DATA
from features import TASKS, CHANNELS

HUB = DATA.parent / "torch_hub"                                           # download cache for the architecture code (not committed)
ACC = np.array([CHANNELS.index(f"{t}_Acceleration_{w}_{a}") for t in TASKS for w in ("LeftWrist", "RightWrist")
                for a in "XYZ"]).reshape(11, 2, 3)


def gpu():
    """Every network in this project runs on the GPU. There is no CPU fallback."""
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available: networks are never run on the CPU in this project")
    # TF32 convolutions (the default on this GPU) made outputs depend on the batch size; full float32 and
    # deterministic cuDNN give outputs that repeat exactly.
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    return torch.device("cuda")


def accel_recordings(data):
    """(132, 976) at 100 Hz -> (11, 2, 3, 300) float32 at 30 Hz: tasks in TASKS order, left wrist then right, in g.
    Resampled with resample_poly(x, 3, 10) to 293 samples and padded at the end by reflection to 300. No rescaling."""
    x = resample_poly(np.asarray(data, dtype=np.float64)[ACC], 3, 10, axis=-1)
    return np.pad(x, [(0, 0)] * 3 + [(0, 300 - x.shape[-1])], mode="reflect").astype(np.float32)


def recordings(meta):
    """(people, 11, 2, 3, 300) in meta order."""
    return np.stack([accel_recordings(np.fromfile(DATA / "movement" / f"{int(i):03d}_ml.bin", dtype=np.float32).reshape(-1, 976))
                     for i in meta["id"]])


def encoder():
    """The harnet10 feature extractor with random starting weights: (batch, 3, 300) -> (batch, 1024, 1)."""
    torch.hub.set_dir(str(HUB)); repo = HUB / "OxWearables_ssl-wearables_main"
    if repo.exists():
        net = torch.hub.load(str(repo), "harnet10", source="local", class_num=2, pretrained=False)
    else:
        net = torch.hub.load("OxWearables/ssl-wearables", "harnet10", class_num=2, pretrained=False, trust_repo=True)
    return net.feature_extractor
