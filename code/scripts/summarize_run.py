"""Audit saved iFVC outputs and average each evaluated frame exactly once."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    c = json.loads(args.config.read_text())
    end = c["frame_end"] if args.end is None else args.end
    if not 0 <= args.start <= end:
        parser.error("Invalid frame range")
    root = Path(c["base_model_path"]) / c["scene"] / '{}_{}'.format(c["lmbda"], c["P_lmbda"])
    rows = []
    for i in range(args.start, end + 1):
        step = c["P_frame_params" if i else "Init_frame_params"]["iterations"]
        frame = root / f"frame{i:06}"
        method = f"ours_{step}"
        scores = json.loads((frame / "results.json").read_text())[method]
        log = (frame / "outputs.log").read_text()
        totals = re.findall(r"\bTotal ([0-9.]+), (?:Total wo3D [0-9.]+, )?EncTime ", log)
        streams = list((frame / f"iteration_{step}" / "bitstreams").glob("*"))
        size = sum(p.stat().st_size for p in streams if p.is_file())
        if not totals or not size or "DecTime " not in log or "Evaluating complete." not in log:
            raise ValueError(f"Incomplete codec or evaluation: {frame}")
        for sub in ["gt", "renders"]:
            with Image.open(frame / "test" / method / sub / "00000.png") as im:
                im.verify()
        row = dict(frame=i, kind="P" if i else "I", **{k:float(scores[k]) for k in ("PSNR","SSIM","LPIPS")},
                   logged_size_MiB=float(totals[-1]), bitstream_file_bytes=size)
        if not all(math.isfinite(row[k]) for k in ("PSNR","SSIM","LPIPS","logged_size_MiB")):
            raise ValueError(f"Non-finite score: {frame}")
        rows.append(row)
    report = dict(scene=c["scene"], start=args.start, end=end, frames=len(rows))
    for group, subset in [("all", rows), ("I", [r for r in rows if r["kind"]=="I"]),
                          ("P", [r for r in rows if r["kind"]=="P"])]:
        if subset:
            report[group] = {k:mean(r[k] for r in subset) for k in ("PSNR","SSIM","LPIPS","logged_size_MiB","bitstream_file_bytes")}
    label = f"{args.start:03}-{end:03}"
    with (root / f"per_frame_{label}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    output = json.dumps(report, indent=2)
    (root / f"summary_{label}.json").write_text(output+"\n")
    print(output)


if __name__ == "__main__":
    main()

