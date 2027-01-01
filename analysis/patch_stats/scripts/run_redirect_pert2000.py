"""Run a patch_stats measure script with TEXTS/OUT_DIR pointed at PS_DIR (default reports/patch_stats_pert2000).
  python run_redirect.py <measure_script.py> [args]    (PS_SCRIPTS: dir holding patch_common.py + measure scripts)"""
import os, runpy, sys
from pathlib import Path
D = Path(os.environ.get("PS_SCRIPTS", "/path/to/workspace/AUNet/scripts/probes/patch_stats"))
sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent))
import patch_common as pc
pc.OUT_DIR = Path(os.environ.get("PS_DIR", "/path/to/workspace/AUNet/reports/patch_stats_pert2000"))
pc.TEXTS = pc.OUT_DIR / "texts.jsonl"
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(str(D / script), run_name="__main__")
