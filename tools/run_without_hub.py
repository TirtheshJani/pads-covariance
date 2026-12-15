# tools/run_without_hub.py
"""Run a script with every torch.hub download or load function replaced by one that raises, so that a run which
finishes provably loaded no pretrained network and fetched nothing through torch.hub.
Usage: python tools/run_without_hub.py src/analysis_v2.py [arguments of that script]"""
import sys, runpy, pathlib


def _blocked(*a, **k):
    raise RuntimeError("torch.hub was called during a course run; no pretrained network may be loaded")


def block_hub():
    try:
        import torch.hub
    except ImportError:                       # scripts that do not need PyTorch run without it
        return
    for name in ("load", "load_state_dict_from_url", "download_url_to_file", "list", "help"):
        setattr(torch.hub, name, _blocked)


if __name__ == "__main__":
    block_hub()
    script = pathlib.Path(sys.argv[1]).resolve()
    sys.argv = [str(script)] + sys.argv[2:]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
