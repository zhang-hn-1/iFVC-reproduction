"""Validate the prepared frames using iFVC's COLMAP reader and write a local run config."""
import argparse
import json
import runpy
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
reader = runpy.run_path(str(ROOT / "scene" / "colmap_loader.py"))


def main(args):
    template = ROOT / "configs" / "N3DV" / args.scene / f"{args.scene}_0.004_1.0.json"
    config = json.loads(template.read_text())
    for i in range(args.end + 1):
        frame = args.data_root / config["scene"] / "frame{:06}".format(i)
        sparse = frame / "sparse/0"
        poses = reader["read_extrinsics_binary"](sparse / "images.bin")
        intrinsics = reader["read_intrinsics_binary"](sparse / "cameras.bin")
        xyz, _, _ = reader["read_points3D_binary"](sparse / "points3D.bin")
        names = sorted(p.name for p in poses.values())
        image_dir = frame / config["model_params"]["images"]
        if (names != sorted(p.name for p in image_dir.glob("*.png")) or len(names) < 2
                or names[0] != "cam00.png" or not len(xyz)):
            raise ValueError("Unexpected camera names/count or empty point cloud in {}".format(frame))
        sizes = set()
        for pose in poses.values():
            camera = intrinsics[pose.camera_id]
            path = frame / config["model_params"]["images"] / pose.name
            with Image.open(path) as image:
                image.load()
                expected = ((camera.width + 1) // 2, (camera.height + 1) // 2)
                if camera.model not in ("PINHOLE", "SIMPLE_PINHOLE") or image.size != expected:
                    raise ValueError("Check undistortion and half resolution: {}".format(path))
                sizes.add(image.size)
        print("{}: {} views ({} train, cam00 test), {} sparse points, images_2 {}".format(
            frame.name, len(names), len(names)-1, len(xyz), sorted(sizes)))
    config.update(base_source_path=str(args.data_root.resolve()), base_model_path=str(args.output_root.resolve()),
                  frame_start=0, frame_end=args.end)
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps(config, indent=2) + "\n")
    print("Wrote {}".format(args.config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene", choices=sorted(p.name for p in (ROOT / "configs/N3DV").iterdir()
                                                if p.is_dir()), default="flame_steak")
    parser.add_argument("--end", type=int, default=1, choices=range(300), metavar="0..299")
    main(parser.parse_args())
