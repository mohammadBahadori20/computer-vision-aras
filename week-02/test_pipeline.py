import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch




import cv2
import numpy as np
from pipeline import prepare, ROOT, render
from metrics import load_gt, evaluate


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.img = self.root / "a.png"
        cv2.imwrite(str(self.img), np.zeros((128, 256, 3), np.uint8))
        self.frames = prepare(self.img, self.root / "out", {})[0]
        self.gt = self.root / "gt.json"
        self.data = dict(
            categories=[dict(id=8, name="Person")],
            images=[dict(id=0, width=256, height=128, file_name="a.png")],
            annotations=[
                dict(
                    image_id=0,
                    category_id=8,
                    bbox=[20, 20, 40, 60],
                    attributes={"occluded": True, "rotation": 0.0},
                )
            ],
        )
        self.p = dict(bbox=[20, 20, 60, 80], confidence=0.9)

    def score(self, boxes, tune=False):
        self.gt.write_text(json.dumps(self.data))
        return evaluate(self.frames, load_gt(self.gt, self.frames), [boxes], 0.5, tune)

    def test_duplicates(self):
        r = self.score([self.p, self.p])
        self.assertEqual((r["TP"], r["FP"], r["FN"]), (1, 1, 0))
        self.assertAlmostEqual(r["mAP50_95"], 1)
        self.assertEqual(r["object_groups"]["occlusion/True"]["recall"], 1)

    def test_low_score(self):
        r = self.score([dict(self.p, confidence=0.15)])
        self.assertEqual(r["FN"], 1)
        self.assertAlmostEqual(r["mAP50"], 1)
        self.assertEqual(
            self.score([dict(self.p, confidence=0.15)], True)["threshold"], 0.15
        )

    def test_empty(self):
        self.assertEqual(self.score([])["mAP50"], 0)
        self.data["annotations"] = []
        self.assertEqual(self.score([self.p])["FP"], 1)
        self.assertIsNone(self.score([])["mAP50"])

    def test_crowd(self):
        self.data["annotations"][0]["iscrowd"] = 1
        self.assertEqual(self.score([self.p])["FP"], 0)

    def test_mixed(self):
        inp = self.root / "data"
        inp.mkdir()
        self.img.rename(inp / "a.png")
        writer = cv2.VideoWriter(
            str(inp / "b.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 5, (256, 128)
        )
        for i in range(5):
            writer.write(np.full((128, 256, 3), i * 20, np.uint8))
        writer.release()
        opts = json.loads((ROOT / "configs/extraction.json").read_text())
        from media import supplied

        with patch.object(
            supplied, "extract_frames", wraps=supplied.extract_frames
        ) as extract:
            frames, _ = prepare(inp, self.root / "out", opts)
            self.assertEqual(extract.call_count, 1)
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[-1]["timestamp"], 0.8)
        out = self.root / "model"
        render(out, frames, [[self.p]] * 6, [[10] * 6], 0.25, 5)
        cap = cv2.VideoCapture(str(out / "videos/b.avi.mp4"))
        self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 5)
        cap.release()
        self.frames = frames
        self.gt.write_text(json.dumps(self.data))
        self.assertEqual(len(load_gt(self.gt, frames)), 1)


if __name__ == "__main__":
    unittest.main()
