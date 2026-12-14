"""Class-name-filtered YOLO detector; no bottle product classifier or robot API."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple
    mask: object = None


class CupDetector:
    def __init__(self, model_path, labels=('cup', 'wine glass'), device='cpu',
                 confidence=0.4, image_size=640, max_detections=20, model=None):
        if not labels or not 0 < confidence <= 1 or image_size < 32 or max_detections < 1:
            raise ValueError('Invalid detector settings')
        if model is None:
            path = Path(model_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f'Model not found: {path}. Run download_model.py first.')
            from ultralytics import YOLO
            model = YOLO(str(path))
        self.model = model
        names = model.names
        if not isinstance(names, dict):
            names = dict(enumerate(names))
        requested = {name.strip().lower() for name in labels}
        self.names = {int(i): str(name) for i, name in names.items()}
        self.class_ids = [i for i, name in self.names.items() if name.lower() in requested]
        self.missing_labels = requested - {self.names[i].lower() for i in self.class_ids}
        if not self.class_ids:
            raise ValueError(f'Model has none of the requested labels: {sorted(requested)}')
        self.device, self.confidence = device, confidence
        self.image_size, self.max_detections = image_size, max_detections

    def predict(self, bgr):
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError('YOLO expects an HxWx3 uint8 BGR image')
        result = self.model.predict(
            source=np.ascontiguousarray(bgr), classes=self.class_ids,
            conf=self.confidence, imgsz=self.image_size, device=self.device,
            max_det=self.max_detections, retina_masks=True, verbose=False,
        )[0]
        if result.boxes is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        output = []
        for i, (box, score, cid) in enumerate(zip(boxes, scores, classes)):
            if int(cid) not in self.class_ids:
                continue
            mask = None
            if masks is not None:
                mask = masks[i]
                if mask.shape != bgr.shape[:2]:
                    import cv2
                    mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask = mask > 0.5
            output.append(Detection(self.names[int(cid)], float(score),
                                    tuple(float(v) for v in box), mask))
        return output
