"""Run both detectors and score their predictions against COCO person annotations."""

import json
from pathlib import Path
from pipeline import parser, execute, read, save
from src.metrics import load_gt, evaluate


def main(argv=None):
    p = parser(__doc__, benchmark=True)
    p.add_argument("--gt", required=True, type=Path, help="COCO instances JSON")
    p.add_argument(
        "--name-map",
        type=Path,
        help="Optional JSON mapping relative input names to COCO file_name values",
    )
    p.add_argument(
        "--require-all",
        action="store_true",
        help="Require exact coverage of the input and COCO image sets",
    )
    args = p.parse_args(argv)
    if args.warmup < 1:
        p.error("Use at least one warm-up call for benchmarking")

    def make_scorer(frames):
        mapping = json.loads(read(args.name_map)) if args.name_map else {}
        labels = load_gt(args.gt, frames, mapping)
        images = json.loads(read(args.gt))["images"]
        matched = {frames[i]["coco_image_id"] for i in labels}
        missing = [im["file_name"] for im in images if im["id"] not in matched]
        excluded = [f["file_name"] for i, f in enumerate(frames) if i not in labels]
        save(
            args.out / "coverage.json",
            dict(
                matched=len(labels), unmatched_coco=missing, unlabeled_inputs=excluded
            ),
        )
        print(
            f"Matched {len(labels)}/{len(images)} COCO images. Excluding {len(excluded)} unlabeled inputs."
        )
        if args.require_all and (missing or excluded):
            p.error(
                "Incomplete match. See coverage.json and check extraction settings and filenames."
            )
        return lambda predictions, threshold: evaluate(
            frames, labels, predictions, threshold, args.tune
        )

    return execute(p, args, make_scorer)


if __name__ == "__main__":
    main()
