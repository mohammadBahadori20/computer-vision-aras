"""Both adapters take a BGR ndarray and return native-pixel xyxy scores."""

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1] / "models"
FLOOR = 0.001


class YOLO26S:
    """Ultralytics YOLO26-small person detector."""

    weights = ROOT / "yolo26s.pt"

    def __init__(self, device):
        from ultralytics import YOLO

        self.device = device
        self.predictor = YOLO(str(self.weights))
        self.model = self.predictor.model

    def __call__(self, image):
        result = self.predictor.predict(
            image,
            classes=[0],
            conf=FLOOR,
            imgsz=640,
            rect=False,
            nms=False,
            device=self.device,
            verbose=False,
        )[0]
        return result.boxes.data[:, :5].cpu().tolist()


class RTDETRv4:
    weights = ROOT / "rt.pth"

    def __init__(self, device):
        repo = ROOT / "RT-DETRv4"
        sys.path.insert(0, str(repo))
        from engine.core import YAMLConfig
        from torchvision import transforms as T

        cfg = YAMLConfig(str(repo / "configs/rtv4/rtv4_hgnetv2_s_coco.yml"))
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

        # RT-DETRv4 creates fixed-size positional embeddings with setattr().
        # Ordinary attributes are not moved by Module.to(), so register them
        # as non-persistent buffers before moving the model to the target
        # device. This keeps the vendor implementation unchanged.
        encoder = cfg.model.encoder
        if getattr(encoder, "eval_spatial_size", None) is None:
            encoder.eval_spatial_size = [640, 640]
            encoder._reset_parameters()
        for idx in encoder.use_encoder_idx:
            name = f"pos_embed{idx}"
            if name in encoder._buffers:
                encoder._buffers[name] = encoder._buffers[name].to(device)
            elif hasattr(encoder, name):
                value = getattr(encoder, name).to(device)
                delattr(encoder, name)
                encoder.register_buffer(name, value, persistent=False)

        ckpt = torch.load(self.weights, map_location="cpu", weights_only=True)
        cfg.model.load_state_dict(ckpt["ema"]["module"])
        self.model = cfg.model.deploy().eval().to(device)
        self.post = cfg.postprocessor.deploy().eval().to(device)
        self.transform = T.Compose([T.Resize((640, 640)), T.ToTensor()])
        self.device = device

    def __call__(self, image):
        from PIL import Image

        im = Image.fromarray(image[:, :, ::-1].copy())
        size = torch.tensor([im.size], device=self.device)
        x = self.transform(im)[None].to(self.device)
        labels, boxes, scores = self.post(self.model(x), size)
        # Deploy mode returns contiguous labels before COCO ID remapping.
        keep = (labels[0] == 0) & (scores[0] >= FLOOR)
        return torch.cat((boxes[0, keep], scores[0, keep, None]), 1).cpu().tolist()


MODELS = {"yolo26s": YOLO26S, "rtdetrv4-s": RTDETRv4}