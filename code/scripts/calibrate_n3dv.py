"""Generate COLMAP intrinsics, poses and a sparse cloud from the N3DV first frame."""
import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pycolmap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        images, models = work / "images", work / "models"
        images.mkdir()
        models.mkdir()
        names = set()
        with zipfile.ZipFile(args.zip) as z:
            for entry in z.namelist():
                name = Path(entry).name
                if "__MACOSX" in entry or not re.fullmatch(r"cam\d+\.mp4", name):
                    continue
                image_name = Path(name).with_suffix(".png").name
                if image_name in names:
                    raise ValueError(f"Duplicate camera: {image_name}")
                names.add(image_name)
                video = work / name
                with z.open(entry) as src, video.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-i",str(video),
                                "-frames:v","1",str(images / image_name)],check=True)
                video.unlink()
        if "cam00.png" not in names or len(names) < 2:
            raise ValueError("Missing N3DV camera views")
        db = str(work / "database.db")
        extract = pycolmap.FeatureExtractionOptions()
        extract.num_threads = 6
        pycolmap.extract_features(db, str(images), camera_mode=pycolmap.CameraMode.SINGLE,
                                  camera_model="OPENCV", extraction_options=extract, device=pycolmap.Device.cpu)
        match = pycolmap.FeatureMatchingOptions()
        match.num_threads = 6
        pycolmap.match_exhaustive(db, matching_options=match, device=pycolmap.Device.cpu)
        options = pycolmap.IncrementalPipelineOptions()
        options.num_threads = 6
        maps = pycolmap.incremental_mapping(db, str(images), str(models), options=options)
        best = max(maps.values(), key=lambda m:m.num_reg_images())
        registered = {best.image(i).name for i in best.reg_image_ids()}
        if names != registered:
            raise ValueError(f"Unregistered cameras: {sorted(names-registered)}")
        staged = work / "selected"
        staged.mkdir()
        best.write(str(staged))
        staged.rename(args.output)
        print("Registered {} cameras, {} sparse points; model {}".format(len(names),best.num_points3D(),args.output))


if __name__ == "__main__":
    main()

