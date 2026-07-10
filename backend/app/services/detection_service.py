from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from app.config.settings import settings
from PIL import Image, ImageDraw


BACKEND_DIR = Path(__file__).resolve().parents[2]
RSOD_CLASS_NAMES = ["aircraft", "oiltank", "overpass", "playground"]


class DetectionServiceError(RuntimeError):
    """Raised when local YOLO inference cannot be completed."""


class DetectionService:
    def __init__(self, model_path: str | None = None):
        self.model_path = self._resolve_backend_path(
            model_path or settings.DETECTION_MODEL_PATH
        )
        self._model: Any | None = None

    @staticmethod
    def _resolve_backend_path(path: str) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        return BACKEND_DIR / candidate

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        if not self.model_path.exists():
            raise DetectionServiceError(
                f"Model file not found: {self.model_path.as_posix()}"
            )

        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
            return self._model
        except Exception as exc:  # pragma: no cover - depends on native ML stack
            raise DetectionServiceError("Failed to load YOLO model") from exc

    def predict(
        self,
        image: Image.Image,
        *,
        file_name: str,
        conf: float,
        iou: float,
        image_size: int,
        include_image: bool = True,
    ) -> dict[str, Any]:
        model = self._load_model()
        rgb_image = image.convert("RGB")

        try:
            results = model.predict(
                source=np.array(rgb_image),
                conf=conf,
                iou=iou,
                imgsz=image_size,
                device=settings.DETECTION_DEVICE,
                verbose=False,
            )
        except Exception as exc:  # pragma: no cover - depends on native ML stack
            raise DetectionServiceError("YOLO inference failed") from exc

        result = results[0]
        detections = self._extract_detections(result)
        inference_time = float(result.speed.get("inference", 0.0))

        payload: dict[str, Any] = {
            "file_name": file_name,
            "model_path": self.model_path.as_posix(),
            "image_width": rgb_image.width,
            "image_height": rgb_image.height,
            "conf_threshold": conf,
            "iou_threshold": iou,
            "image_size": image_size,
            "total_objects": len(detections),
            "inference_time_ms": inference_time,
            "detections": detections,
        }

        if include_image:
            payload["annotated_image_base64"] = self._render_annotated_image(
                rgb_image, detections
            )

        return payload

    def _extract_detections(self, result: Any) -> list[dict[str, Any]]:
        names = getattr(result, "names", None) or {}
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        detections: list[dict[str, Any]] = []
        for xyxy, cls_id, confidence in zip(boxes.xyxy, boxes.cls, boxes.conf):
            class_id = int(cls_id.item())
            class_name = names.get(class_id)
            if class_name is None and 0 <= class_id < len(RSOD_CLASS_NAMES):
                class_name = RSOD_CLASS_NAMES[class_id]

            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(class_name or class_id),
                    "confidence": round(float(confidence.item()), 4),
                    "bbox": [round(float(value), 2) for value in xyxy.tolist()],
                }
            )

        return detections

    @staticmethod
    def _render_annotated_image(
        image: Image.Image, detections: list[dict[str, Any]]
    ) -> str:
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)

        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            draw.rectangle((x1, y1, x2, y2), outline=(239, 68, 68), width=3)
            text_box = draw.textbbox((x1, y1), label)
            label_height = text_box[3] - text_box[1] + 6
            label_y = max(0, y1 - label_height)
            draw.rectangle(
                (
                    x1,
                    label_y,
                    x1 + text_box[2] - text_box[0] + 8,
                    label_y + label_height,
                ),
                fill=(239, 68, 68),
            )
            draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255))

        buffer = BytesIO()
        annotated.save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


detection_service = DetectionService()
