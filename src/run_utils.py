"""Small helpers shared by every training / evaluation script: one folder per run, a log, the git commit.

    run = Run("classifier")          # creates runs/classifier/<date-time>/
    run.log("epoch 1 ...")           # printed live AND appended to runs/classifier/<date-time>/train.log
    run.save_json("metrics.json", metrics)

Each run folder records what is needed to reproduce a number: the exact config, the git commit, the results.
runs/ is gitignored; the final metrics of a model are copied to eval/metrics/ (committed).
"""
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_commit():
    """Short commit id, marked if the working tree has uncommitted changes (the run may not be reproducible)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        return commit + (" (+ uncommitted changes)" if dirty else "")
    except OSError:
        return None


class Run:
    def __init__(self, name, log_name="train.log"):
        self.id = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.dir = ROOT / "runs" / name / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.dir / log_name

    def log(self, text=""):
        print(text, flush=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def save_json(self, name, data):
        (self.dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_text(self, name, text):
        (self.dir / name).write_text(text, encoding="utf-8")

    def relative(self, name=""):
        return (self.dir / name).relative_to(ROOT)
