from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = {'branches': ['960-960-3', '1280-1280-2', '44-640-2'], 'fusion': {}, 'context': 0.65, 'scoring': {'alpha': 0.2, 'relabel': 0.8}}
POLICIES = {'balanced': {'regular': 0.44, 'small': 0.28}, 'recall': {'regular': 0.38, 'small': 0.22}}


def weight(label):
    return ROOT / f"M1_{label}.pt"


def branch(name):
    label, size, grid, *extras = name.split("-")
    if int(size) not in (640, 800, 960, 1152, 1280, 1536) or extras not in ([], ["f"]):
        raise ValueError(name)
    return label, dict(imgsz=int(size), grid=int(grid), flip=bool(extras))


