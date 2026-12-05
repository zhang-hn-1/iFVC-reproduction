"""Extract N3DV frames and apply a COLMAP calibration for the same scene."""
import argparse
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import pycolmap
from PIL import Image


def extract_videos(archive, work, names):
    with zipfile.ZipFile(archive) as z:
        for name in names:
            video = work / Path(name).with_suffix(".mp4")
            matches = [p for p in z.namelist() if Path(p).name == video.name and "__MACOSX" not in p]
            if len(matches) != 1:
                raise ValueError("Expected one {} in {}".format(video.name, archive))
            with z.open(matches[0]) as src, video.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def prepare(archive, calibration, destination, first, last, max_ready=0):
    if not 0 <= first <= last <= 299:
        raise ValueError("Expected 0 <= start <= end <= 299")
    cameras = pycolmap.Reconstruction(str(calibration))
    names = sorted(image.name for image in cameras.images.values())
    if archive.is_dir():
        sources = [p.name for p in archive.iterdir() if p.is_file()]
    else:
        with zipfile.ZipFile(archive) as z:
            sources = z.namelist()
    video_views = sorted(Path(p).with_suffix(".png").name for p in sources
                         if "__MACOSX" not in p and re.fullmatch(r"cam\d+\.mp4", Path(p).name))
    if names != video_views or "cam00.png" not in names:
        raise ValueError("Camera names in the COLMAP model must match the N3DV videos")
    destination.mkdir(parents=True, exist_ok=True)
    existing = [i for i in range(first, last + 1) if (destination / f"frame{i:06}").exists()]
    if existing:
        raise FileExistsError(f"Frame {existing[0]} exists. Select a new range or output directory.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp)
        video_dir = work
        if archive.is_dir():
            video_dir = archive
        else:
            extract_videos(archive, video_dir, names)
        for begin in range(first, last + 1, 16):
            while max_ready and len(list(destination.glob("frame[0-9]*"))) >= max_ready:
                time.sleep(5)
            end = min(begin + 15, last)
            for i in range(begin, end + 1):
                (work / f"frame{i:06}").mkdir()
            for name in names:
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2",
                                "-i", str(video_dir / Path(name).with_suffix(".mp4")), "-map", "0:v:0",
                                "-vf", f"select=between(n\\,{begin}\\,{end})", "-fps_mode", "passthrough",
                                "-frames:v", str(end - begin + 1), "-threads", "1", "-compression_level", "1",
                                "-start_number", str(begin), str(work / "frame%06d" / name)], check=True)
            for i in range(begin, end + 1):
                source = work / f"frame{i:06}"
                full = work / "undistorted"
                full.mkdir()
                pycolmap.undistort_images(str(full), str(calibration), str(source))
                staged = work / "ready"
                small = staged / "images_2"
                small.mkdir(parents=True)
                for name in names:
                    with Image.open(full / "images" / name) as image:
                        size = tuple((n + 1) // 2 for n in image.size)
                        image.resize(size, Image.Resampling.LANCZOS).save(small / name, compress_level=2)
                (staged / "sparse").mkdir()
                (full / "sparse").rename(staged / "sparse" / "0")
                staged.rename(destination / source.name)
                shutil.rmtree(full)
                shutil.rmtree(source)
                print(f"Prepared {source.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1)
    parser.add_argument("--max-ready", type=int, default=0,
                        help="Pause between batches while at least this many frames are staged")
    args = parser.parse_args()
    if args.max_ready < 0:
        parser.error("--max-ready must be nonnegative")
    prepare(args.zip, args.calibration, args.scene_dir, args.start, args.end, args.max_ready)

