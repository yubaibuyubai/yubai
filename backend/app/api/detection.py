from io import BytesIO

from app.api.auth import get_current_user
from app.entity.schemas import ApiResponse, DetectionPredictResponse
from app.services.detection_service import DetectionServiceError, detection_service
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError


router = APIRouter(prefix="/api/detection", tags=["detection"])

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/bmp",
    "image/webp",
}


@router.post("/predict", response_model=ApiResponse)
async def predict_image(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    image_size: int = Form(640),
    include_image: bool = Form(True),
    _current_user=Depends(get_current_user),
):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Only image uploads are supported")

    if not 0 < conf <= 1:
        raise HTTPException(status_code=400, detail="conf must be between 0 and 1")

    if not 0 < iou <= 1:
        raise HTTPException(status_code=400, detail="iou must be between 0 and 1")

    if image_size < 128 or image_size > 1280:
        raise HTTPException(
            status_code=400,
            detail="image_size must be between 128 and 1280",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    try:
        image = Image.open(BytesIO(content))
        image.load()
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image",
        ) from exc

    try:
        result = detection_service.predict(
            image,
            file_name=file.filename or "upload",
            conf=conf,
            iou=iou,
            image_size=image_size,
            include_image=include_image,
        )
    except DetectionServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    response = DetectionPredictResponse(**result)
    return ApiResponse(code=200, message="ok", data=response.model_dump())
