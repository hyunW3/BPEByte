"""Record the git provenance of a training/eval run so its exact code point is reproducible.

A bare HEAD SHA is NOT enough: lingua runs frequently launch from a DIRTY working tree (uncommitted
edits that get committed hours later), so a HEAD SHA alone silently misses the code actually used. We
therefore also capture the dirty flag, the list of dirty files, and the FULL uncommitted diff. Writes
<dump_dir>/provenance.json (+ provenance_uncommitted.diff when dirty). Best-effort: never raises.
"""
import json
import os
import subprocess
import time


def _git(args, cwd):
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _repo_provenance(repo_dir):
    head = _git(["rev-parse", "HEAD"], repo_dir)
    if not head:
        return None  # not a git repo / git unavailable
    status = _git(["status", "--porcelain"], repo_dir)
    dirty = bool(status)
    return {
        "repo_dir": repo_dir,
        "git_head": head,
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir),
        "git_describe": _git(["describe", "--always", "--dirty", "--tags"], repo_dir),
        "dirty": dirty,
        "dirty_files": status.splitlines() if dirty else [],
        "head_subject": _git(["log", "-1", "--pretty=%s"], repo_dir),
        "head_date": _git(["log", "-1", "--date=iso", "--pretty=%cd"], repo_dir),
        "_diff": _git(["diff", "HEAD"], repo_dir) if dirty else "",
    }


def record_provenance(dump_dir):
    """Write provenance.json (+ uncommitted diffs) into dump_dir. Call from the MASTER rank only.
    Records both the lingua repo and its parent (the AUNet submodule super-project, like lm-eval's
    upper_git_hash). Returns the dict (or None on failure)."""
    try:
        # lingua/lingua/provenance.py -> repo root (where .git lives) -> parent super-project.
        repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        upper_dir = os.path.dirname(repo_dir)
        prov = {"recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z")}
        for key, rd in (("lingua", repo_dir), ("upper", upper_dir)):
            p = _repo_provenance(rd)
            if not p:
                continue
            diff = p.pop("_diff", "")
            prov[key] = p
            if diff:
                fn = os.path.join(dump_dir, f"provenance_uncommitted{'' if key == 'lingua' else '_' + key}.diff")
                os.makedirs(dump_dir, exist_ok=True)
                with open(fn, "w") as f:
                    f.write(diff)
                p["uncommitted_diff_file"] = os.path.basename(fn)
        os.makedirs(dump_dir, exist_ok=True)
        with open(os.path.join(dump_dir, "provenance.json"), "w") as f:
            json.dump(prov, f, indent=2)
        return prov
    except Exception:
        return None  # provenance is best-effort; never break training
