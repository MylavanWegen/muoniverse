# scripts/config.py
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent   # repo folder

def load_config():
    cfg = {}
    settings = ROOT / "config" / "settings.yaml"   # optional, shared settings
    if settings.exists():
        with open(settings) as f:
            cfg.update(yaml.safe_load(f) or {})
    with open(ROOT / "config" / "local.yaml") as f:  # machine-specific paths
        cfg.update(yaml.safe_load(f))

    # turn all paths into Path objects once
    cfg["paths"] = {k: Path(v) for k, v in cfg["paths"].items()}
    return cfg

def data_file(name):
    """Full path of a data file: a plain name is looked up in paths.raw_data
    (from config/local.yaml); an absolute path is used as is."""
    p = Path(name).expanduser()
    return p if p.is_absolute() else load_config()["paths"]["raw_data"] / p


def output_file(name):
    """Path in the output folder (paths.output in config/local.yaml); creates the folder if needed."""
    out_dir = load_config()["paths"]["output"]
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / name
