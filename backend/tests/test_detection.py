from io import BytesIO

from PIL import Image


def _image_bytes() -> bytes:
    image = Image.new("RGB", (32, 32), color=(80, 120, 160))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def _auth_headers(client) -> dict[str, str]:
    client.post(
        "/api/auth/register",
        json={
            "username": "detect_user",
            "email": "detect@example.com",
            "password": "123456",
        },
    )
    response = client.post(
        "/api/auth/login",
        json={"username": "detect_user", "password": "123456"},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_predict_image_success(client, monkeypatch):
    def fake_predict(image, *, file_name, conf, iou, image_size, include_image):
        return {
            "file_name": file_name,
            "model_path": "storage/models/rsod_best.pt",
            "image_width": image.width,
            "image_height": image.height,
            "conf_threshold": conf,
            "iou_threshold": iou,
            "image_size": image_size,
            "total_objects": 1,
            "inference_time_ms": 12.5,
            "detections": [
                {
                    "class_id": 0,
                    "class_name": "aircraft",
                    "confidence": 0.91,
                    "bbox": [1.0, 2.0, 20.0, 22.0],
                }
            ],
            "annotated_image_base64": "abc123",
        }

    monkeypatch.setattr(
        "app.api.detection.detection_service.predict",
        fake_predict,
    )

    response = client.post(
        "/api/detection/predict",
        headers=_auth_headers(client),
        data={
            "conf": "0.3",
            "iou": "0.5",
            "image_size": "416",
            "include_image": "true",
        },
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert payload["data"]["file_name"] == "sample.jpg"
    assert payload["data"]["total_objects"] == 1
    assert payload["data"]["detections"][0]["class_name"] == "aircraft"


def test_predict_image_requires_auth(client):
    response = client.post(
        "/api/detection/predict",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 401


def test_predict_rejects_non_image_upload(client, monkeypatch):
    called = False

    def fake_predict(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(
        "app.api.detection.detection_service.predict",
        fake_predict,
    )

    response = client.post(
        "/api/detection/predict",
        headers=_auth_headers(client),
        files={"file": ("sample.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400
    assert called is False
