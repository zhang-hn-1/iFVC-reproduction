"""Run one N3DV scene with bounded scratch storage and build its evidence archive."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from contextlib import ExitStack


CODE = Path(__file__).resolve().parents[1]


def completed_frame(folder):
    log = folder / "outputs.log"
    return ((folder / "results.json").is_file() and log.is_file()
            and "Evaluating complete." in log.read_text())


def collect(config, output, destination, calibration, logs):
    temporary = destination.with_suffix(".partial")
    with tarfile.open(temporary, "w:gz", compresslevel=3) as bundle:
        bundle.add(config, arcname="run/config.json")
        bundle.add(calibration, arcname="run/colmap")
        for log in sorted(logs.glob("*.log")):
            bundle.add(log, arcname=f"run/logs/{log.name}")
        for item in sorted(output.iterdir()):
            if item.is_file():
                bundle.add(item, arcname=item.name)
        for i in range(300):
            frame = output / f"frame{i:06}"
            for name in ("outputs.log", "results.json", "per_view.json"):
                path = frame / name
                if path.exists():
                    bundle.add(path, arcname=path.relative_to(output))
            for directory in frame.glob("iteration_*/bitstreams"):
                bundle.add(directory, arcname=directory.relative_to(output))
            if i in (0, 149, 299):
                for path in sorted((frame / "test").rglob("*.png")):
                    bundle.add(path, arcname=path.relative_to(output))
    temporary.replace(destination)


def process_scene(args):
    scene = args.scene
    template = CODE / "configs" / "N3DV" / scene / f"{scene}_0.004_1.0.json"
    base = json.loads(template.read_text())
    work = args.work.resolve() / scene
    marker = work / ".ifvc-scratch"
    if not work.exists():
        work.mkdir(parents=True)
        marker.touch()
    if not marker.is_file():
        raise ValueError(f"Choose a dedicated work directory: {work}")
    if args.scratch_root is None:
        data = work / "inputs" / scene
    else:
        scratch = args.scratch_root.resolve() / scene
        owner = scratch / ".ifvc-owner"
        if not scratch.exists():
            scratch.mkdir(parents=True)
            owner.write_text(str(work))
        if not owner.is_file() or owner.read_text() != str(work):
            raise ValueError(f"Choose a dedicated scratch directory: {scratch}")
        data = scratch / "inputs" / scene
    output = work / "outputs" / scene / f'{base["lmbda"]}_{base["P_lmbda"]}'
    output.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    full_config = work / "full.json"
    base.update(base_source_path=str(data.parent), base_model_path=str(output.parent.parent),
                frame_start=0, frame_end=299)
    full_config.write_text(json.dumps(base, indent=2))
    stage = 0
    while stage < 300 and completed_frame(output / f"frame{stage:06}"):
        stage += 1

    def reclaim(through):
        for i in range(through + 1):
            frame = f"frame{i:06}"
            prepared = data / frame
            if prepared.is_dir():
                shutil.rmtree(prepared)
            # Frame 0 and the current dependency are kept. Prior P checkpoints
            # have already served both rendering and the next frame.
            if 0 < i < through:
                checkpoint = output / frame / "point_cloud"
                if checkpoint.is_dir():
                    shutil.rmtree(checkpoint)

    reclaim(stage - 1)
    if stage < 300:
        partial = output / f"frame{stage:06}"
        if partial.exists():
            partial.rename(work / f"partial-{partial.name}-{time.time_ns()}")
        # Preprocessing publishes only finished frames. Reuse the contiguous
        # staged prefix after an interruption.
        first_unstaged = stage
        while first_unstaged < 300 and (data / f"frame{first_unstaged:06}").is_dir():
            first_unstaged += 1
        with ExitStack() as files:
            producer = None
            trainer = None
            try:
                if first_unstaged < 300:
                    p_log = files.enter_context((logs / f"prepare-{stage:03}.log").open("a"))
                    producer = subprocess.Popen([str(args.prep_python), "-u", str(CODE / "scripts/prepare_flame.py"),
                        "--zip", str(args.archive.resolve()), "--calibration", str(args.calibration.resolve()),
                        "--scene-dir", str(data), "--start", str(first_unstaged), "--end", "299",
                        "--max-ready", "24"], stdout=p_log, stderr=subprocess.STDOUT)
                first_frame = data / f"frame{stage:06}"
                while not first_frame.is_dir():
                    if producer is None or producer.poll() is not None:
                        raise RuntimeError(f"Preparation stopped before {first_frame}; see {logs}")
                    time.sleep(3)
                config = dict(base, frame_start=stage)
                resume = work / f"train-{stage:03}.json"
                resume.write_text(json.dumps(config, indent=2))
                t_log = files.enter_context((logs / f"train-{stage:03}.log").open("a"))
                trainer = subprocess.Popen([sys.executable, "-u", str(CODE / "train_videos.py"),
                    "--config_path", str(resume), "--wait-for-data", "1200", "--no-tensorboard",
                    "--skip-train-diagnostics"], cwd=CODE, stdout=t_log, stderr=subprocess.STDOUT)
                latest = stage - 1
                while trainer.poll() is None:
                    if producer is not None and producer.poll() not in (None, 0):
                        raise RuntimeError(f"Preprocessing failed; see {logs}")
                    while latest < 299 and completed_frame(output / f"frame{latest+1:06}"):
                        latest += 1
                        reclaim(latest)
                    time.sleep(3)
                if trainer.returncode:
                    raise RuntimeError(f"Training exited {trainer.returncode}; see {logs}")
                reclaim(299)
            finally:
                for process in (trainer, producer):
                    if process is not None and process.poll() is None:
                        process.terminate()
                for process in (trainer, producer):
                    if process is not None:
                        process.wait()

    subprocess.run([sys.executable, str(CODE / "scripts/summarize_run.py"), "--config", str(full_config)],
                   cwd=CODE, check=True)
    subprocess.run([sys.executable, str(CODE / "eval_frames.py"), "-m", "-v",
                    "--path", str(output.parent), "--end", "299"], cwd=CODE, check=True)
    collect(full_config, output, work / "evidence-300.tgz", args.calibration.resolve(), logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=sorted(p.name for p in (CODE / "configs/N3DV").iterdir() if p.is_dir()))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--prep-python", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path,
                        help="Optional separate volume for derived inputs and extraction")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / f".{args.scene}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process_scene(args)

