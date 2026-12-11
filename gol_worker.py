#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One run, advanced by one process of the lab, on the frozen engine beside it.

    python3 -B <snapshot>/gol_worker.py RUN_ID --until N [--spec JSON] [--fault-at N]

The lab copies this file into each snapshot of the engine it takes
(gol_lab.ENGINE_FILES), and starts it from there: so a run is only ever made
and continued by the code it was started on, whatever has been changed in the
repository since. The command line above is what every snapshot ever taken is
started with, so it does not change.

A run that does not exist yet is made from `--spec`. Each session — one start
of this process — is written into the run's provenance.json: the Python and
libraries, the CPU and how numpy dispatches on it, the threads, the engine and
commit, which iterations it ran, what that cost, and why it ended. A run will
not continue under libraries or a processor other than the ones it started
on, since a last-bit difference in a sum becomes a different history.

SIGTERM or SIGINT ends the session after the iteration in hand, with a
checkpoint, which is how the lab pauses. So does the lab itself dying.
`--fault-at` ends it at that iteration without a checkpoint, the way a power
cut would; that is how the reproducibility experiment cuts a run.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import socket
import sys
import time
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))

import networkx as nx          # noqa: E402
import numpy as np             # noqa: E402

import GraphOfLife       # noqa: E402
import gol_record              # noqa: E402
import gol_run                 # noqa: E402
import gol_settle              # noqa: E402
import gol_store as store      # noqa: E402
from gol_config import SimConfig   # noqa: E402

#: How a session can end, as its exit code.
EXIT_FAULT = 3
EXIT_REFUSED = 4


def _blas() -> str:
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return f"{blas.get('name')} {blas.get('version')}"
    except Exception:          # noqa: BLE001 - a numpy without the dict form
        return "unknown"


def _cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _dispatch() -> str:
    """The highest instruction set numpy picks its kernels from on this processor."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        return "unknown"
    found = [name for name in ("AVX512_SPR", "AVX512_ICL", "AVX512_SKX", "AVX512F",
                               "AVX2", "AVX", "SSE42", "ASIMD", "NEON") if features.get(name)]
    return found[0] if found else "baseline"


def environment() -> Dict[str, Any]:
    """Everything about this machine and its libraries a run's history could depend on."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "networkx": nx.__version__,
        "blas": _blas(),
        "dispatch": _dispatch(),
        "cpu": _cpu(),
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "threads": {name: os.environ.get(name) for name in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    }


#: What has to match for a run to continue: the things that decide its arithmetic.
FINGERPRINT = ("python", "numpy", "networkx", "blas", "dispatch", "cpu")


def provenance_path(run_id: str) -> str:
    return os.path.join(store.run_dir(run_id), "provenance.json")


def read_provenance(run_id: str) -> Dict[str, Any]:
    try:
        with open(provenance_path(run_id)) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"run": run_id, "sessions": []}


def command(worker_dir: str, run_id: str, until: int, spec: Optional[Dict[str, Any]] = None,
            fault_at: Optional[int] = None, script: str = "gol_worker.py") -> List[str]:
    """
    The command that starts the worker of the snapshot in `worker_dir` on one
    run: the command line at the top of this file, which every snapshot ever
    taken answers to, written down once for everyone who starts a worker. A
    trial's worker, gol_trial.py, answers to the same line.
    """
    argv = [sys.executable, "-B", os.path.join(worker_dir, script),
            run_id, "--until", str(until)]
    if spec is not None:
        argv += ["--spec", json.dumps(spec)]
    if fault_at is not None:
        argv += ["--fault-at", str(fault_at)]
    return argv


def _engine() -> Dict[str, Any]:
    try:
        with open(os.path.join(HERE, "ENGINE.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"hash": None, "commit": None}


def play_on(run_id: str, cfg: SimConfig, source: Dict[str, Any]) -> None:
    """
    Start a new run from a world another run kept (a plan's `from`): that world, every agent, brain,
    link and message of it, under this run's own settings, and with this run's seed for every draw
    from here on, so that two runs played on from one world differ by their settings and their luck
    and by nothing else. It is saved as the run's checkpoint, which the run then resumes from as any
    run does, and as the first world it keeps, so that contests can start from it.

    A source that says `again` is played again as it was: with the random state the world was kept with,
    which is only that run's history under that run's settings and seed, so any other are refused
    before the run is made.
    """
    import numpy as np
    blob = dict(store.kept_world(source["run"], int(source["at"])))
    if not source.get("again"):
        state = np.random.RandomState(cfg.seed).get_state()
        blob["rng_keys"] = state[1].astype(np.uint32)
        blob["rng_scalars"] = np.array([state[2], state[3], state[4]], dtype=np.float64)
    world = GraphOfLife.GraphOfLife.from_checkpoint(blob, cfg)
    if world.iteration != int(source["at"]):
        raise ValueError(f"the world kept at {source['at']} says it is at iteration {world.iteration}")
    store.save_checkpoint(run_id, world)
    store.save_archive(run_id, world)
    store.update_meta(run_id, iteration=world.iteration)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--spec", help="how to make the run, as JSON, if it does not exist")
    parser.add_argument("--fault-at", type=int, help="end at this iteration with no checkpoint")
    args = parser.parse_args()

    # The engine has to be the copy this file sits in. A path that led back to
    # the repository would run whatever is there today under the name of a
    # snapshot taken weeks ago.
    for module in (GraphOfLife, gol_record, gol_run, store):
        if os.path.dirname(os.path.abspath(module.__file__)) != HERE:
            print(f"refusing: {module.__name__} comes from {module.__file__}, not {HERE}",
                  file=sys.stderr)
            return EXIT_REFUSED

    run_id = args.run_id
    folder = store.run_dir(run_id)
    if os.path.islink(folder) and not os.path.exists(folder):
        print(f"refusing: {run_id} is on {os.readlink(folder)}, which is not there now",
              file=sys.stderr)
        return EXIT_REFUSED
    if not os.path.exists(os.path.join(folder, "meta.json")):
        spec = json.loads(args.spec)
        cfg = SimConfig.from_dict(spec["config"], stored=False)
        source = spec["lab"].get("from") or {}
        other = store.other_settings(cfg.to_dict(), source["run"]) if source.get("again") else []
        if other:
            print(f"refusing {run_id}: a world is played again under the settings it was played under; "
                  f"{', '.join(other)} differ from those of {source['run']}", file=sys.stderr)
            return EXIT_REFUSED
        store.create_run(spec["name"], cfg, run_id=run_id,
                         record=spec["record"], lab=spec["lab"])
        if spec["lab"].get("from"):
            play_on(run_id, cfg, spec["lab"]["from"])

    env = environment()
    provenance = read_provenance(run_id)
    sessions = provenance["sessions"]
    if sessions:
        first = sessions[0]["environment"]
        changed = {k: (first.get(k), env[k]) for k in FINGERPRINT if first.get(k) != env[k]}
        if changed:
            reason = "; ".join(f"{k} {a} → {b}" for k, (a, b) in changed.items())
            store.update_meta(run_id, lab_blocked=f"the environment changed: {reason}")
            print(f"refusing to continue {run_id}: {reason}", file=sys.stderr)
            return EXIT_REFUSED

    started_at = store.load_meta(run_id).get("iteration", 0)
    session = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pid": os.getpid(),
               "from": started_at, "until": args.until, "engine": _engine(),
               "environment": env}
    # A screen's world may take no longer than its budget, over every session:
    # the time already spent is what its own record clocked iteration by iteration.
    deadline = None
    budget = os.environ.get("GOL_BUDGET_SECONDS")
    if budget:
        spent = sum(row.get("_seconds") or 0.0 for row in gol_record.read_stats(run_id))
        deadline = time.monotonic() + float(budget) - spent
        session.update(budget=float(budget), spent=round(spent, 1))
    sessions.append(session)
    store.write_json(provenance_path(run_id), provenance, indent=1)
    clock = (time.time(), time.process_time())
    # A world of an open round ends itself once it has settled (gol_settle.py), from the iteration its plan says.
    settle = (store.load_meta(run_id).get("lab") or {}).get("settle")
    in_place = not store.load_config(run_id).mutate_on_replication

    def close(ending: str) -> None:
        session.update(ended=time.strftime("%Y-%m-%dT%H:%M:%S%z"), exit=ending,
                       to=store.load_meta(run_id).get("iteration"),
                       seconds=round(time.time() - clock[0], 1),
                       cpu=round(time.process_time() - clock[1], 1),
                       peakMB=gol_record._peak_megabytes())
        store.write_json(provenance_path(run_id), provenance, indent=1)

    asked = {"stop": False}

    def stop(_signum, _frame) -> None:
        asked["stop"] = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    parent = os.getppid()

    def should_stop(world):
        if args.fault_at is not None and world.iteration >= args.fault_at:
            close("fault")
            os._exit(EXIT_FAULT)
        if asked["stop"] or os.getppid() != parent:
            return True
        return settle and gol_settle.settled(run_id, world.iteration, settle["after"], settle["every"], in_place)

    try:
        status = gol_run.advance(run_id, should_stop, args.until, deadline=deadline)
    except Exception:
        close("error")
        raise
    reached = store.load_meta(run_id).get("iteration", 0) >= args.until
    close("extinct" if status == "extinct" else "too slow" if status == "too_slow"
          else "settled" if status == gol_settle.SETTLED else "target" if reached
          else "orphaned" if os.getppid() != parent else "paused")
    return 0


if __name__ == "__main__":
    sys.exit(main())
