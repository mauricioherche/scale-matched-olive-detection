"""Parent-side runner: launches train_candidate.py in a subprocess, follows its
progress (for pruning and for the console), retries with a smaller batch on
CUDA OOM and returns the final result.

Running each candidate in a fresh process avoids GPU memory leaking from one
Ultralytics trainer to the next, and a crash in one candidate cannot take the
whole search down.

Console output (set with `set_output`):
    verbose  : one line per epoch + evaluation progress (default on)
    show_log : also echo the raw Ultralytics output of the child process
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from search_space import config_key, normalize

HERE = Path(__file__).resolve().parent
EXIT_OOM = 3
POLL_S = 5

_VERBOSE = True
_SHOW_LOG = False


def set_output(verbose: bool = True, show_log: bool = False) -> None:
    global _VERBOSE, _SHOW_LOG
    _VERBOSE, _SHOW_LOG = verbose, show_log


def say(msg: str) -> None:
    if _VERBOSE:
        print(msg, flush=True)


def run_dir_for(conf: dict, cfg: dict, schedule: str = "proxy", seed: int = 0) -> Path:
    """Standard location of a run: <runs_dir>/trials/<key>/<schedule>_s<seed>."""
    return Path(conf["runs_dir"]) / "trials" / config_key(cfg) / f"{schedule}_s{seed}"


def _read_new(progress: Path, seen: int) -> tuple[list[dict], int]:
    if not progress.exists():
        return [], seen
    text = progress.read_text()
    lines = text.splitlines()
    complete = len(lines) if text.endswith("\n") else len(lines) - 1  # skip a half-written line
    new = [json.loads(l) for l in lines[seen:complete] if l.strip()]
    return new, max(seen, complete)


class _LogTail:
    """Echo new lines of the child's log (keeping only the final state of \\r progress bars)."""

    def __init__(self, path: Path):
        self.path, self.pos = path, path.stat().st_size if path.exists() else 0

    def pump(self) -> None:
        if not _SHOW_LOG or not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        cut = data.rfind(b"\n")
        if cut < 0:
            return
        self.pos += cut + 1
        for line in data[: cut + 1].decode("utf-8", "replace").splitlines():
            line = line.split("\r")[-1].rstrip()
            if line:
                print("      | " + line, flush=True)


def _fmt_s(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def _stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_candidate(
    cfg: dict,
    conf: dict,
    run_dir: str | Path,
    schedule: str = "proxy",
    seed: int = 0,
    eval_sets: str = "val",
    on_epoch: Callable[[int, float], bool] | None = None,
) -> dict:
    """Train + evaluate one config.

    `on_epoch(epoch, tile_val_map5095)` is called for every finished epoch; if it
    returns True the run is stopped and {"status": "pruned", ...} is returned.
    Raises RuntimeError if training fails for a reason other than OOM.
    """
    from config import train_args

    cfg = normalize(cfg)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    batch = int(conf["train"]["batch"])
    min_batch = int(conf.get("min_batch", 4))
    total_epochs = int(train_args(conf, schedule)["epochs"])

    while True:
        cmd = [
            sys.executable, str(HERE / "train_candidate.py"),
            "--config", conf["_config_path"],
            "--cfg", json.dumps(cfg),
            "--run-dir", str(run_dir),
            "--schedule", schedule,
            "--seed", str(seed),
            "--batch", str(batch),
            "--eval", eval_sets,
        ]
        (run_dir / "result.json").unlink(missing_ok=True)
        (run_dir / "progress.jsonl").unlink(missing_ok=True)
        log_path = run_dir / "log.txt"
        say(f"    training {config_key(cfg)} | {schedule} schedule, {total_epochs} epochs, seed {seed}, batch {batch}")
        say(f"    log: {log_path}")
        with open(log_path, "a") as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} batch={batch} key={config_key(cfg)}\n")
            log.flush()
            tail = _LogTail(log_path)
            t0 = time.time()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
            seen, pruned = 0, None

            def handle(events: list[dict]) -> dict | None:
                for e in events:
                    if "event" in e:  # evaluation progress written by the child
                        say(f"    {e['event']}")
                        continue
                    if e["epoch"] > total_epochs:  # safety: never report beyond the schedule
                        continue
                    el = time.time() - t0
                    eta = el / e["epoch"] * (total_epochs - e["epoch"])
                    say(f"    epoch {e['epoch']:>3}/{total_epochs}  tile-val mAP50-95 {e['map5095']:.4f}  "
                        f"mAP50 {e['map50']:.4f}  [{_fmt_s(el)} elapsed, ~{_fmt_s(eta)} left]")
                    if on_epoch and on_epoch(e["epoch"], e["map5095"]):
                        return e
                return None

            while proc.poll() is None:
                time.sleep(POLL_S)
                tail.pump()
                new, seen = _read_new(run_dir / "progress.jsonl", seen)
                pruned = handle(new)
                if pruned:
                    _stop(proc)
                    say(f"    pruned at epoch {pruned['epoch']} (below the pruning threshold set by completed trials)")
                    return {"status": "pruned", "epoch": pruned["epoch"], "tile_val_map5095": pruned["map5095"]}
            tail.pump()
            handle(_read_new(run_dir / "progress.jsonl", seen)[0])

        if proc.returncode == 0:
            r = json.loads((run_dir / "result.json").read_text())
            v = r.get("eval_val", {})
            say(f"    done in {_fmt_s(time.time() - t0)}: val mAP50-95 {v.get('map5095', float('nan')):.4f}, "
                f"mAP50 {v.get('map50', float('nan')):.4f}")
            return r
        if proc.returncode == EXIT_OOM and batch // 2 >= min_batch:
            say(f"    CUDA out of memory at batch {batch}; retrying with batch {batch // 2}")
            batch //= 2
            continue
        tail_txt = "".join(log_path.read_text(errors="replace").splitlines(keepends=True)[-30:])
        raise RuntimeError(f"candidate {config_key(cfg)} failed (exit {proc.returncode}). Log tail:\n{tail_txt}")
