"""Run a patch_stats measure script with TEXTS/OUT_DIR pointed at patch_stats_conditions."""
import runpy, sys
from pathlib import Path
D = Path("/path/to/workspace/AUNet/scripts/probes/patch_stats")
sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent))
import patch_common as pc
pc.OUT_DIR = Path("/path/to/workspace/AUNet/reports/patch_stats_conditions")
pc.TEXTS = pc.OUT_DIR / "texts.jsonl"
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(str(D / script), run_name="__main__")
