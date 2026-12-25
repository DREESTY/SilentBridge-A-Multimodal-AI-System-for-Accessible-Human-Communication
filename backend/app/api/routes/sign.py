from fastapi import APIRouter, Depends, File, UploadFile

from app.core.config import Settings, get_settings
from app.core.security import required_client_key
from app.schemas.ml import (
    SignPredictRequest,
    SignPredictResponse,
    SignStreamRequest,
    SignStreamResponse,
)
from app.services import registry, sign_service
from app.services.media import VideoReader, stored_upload

router = APIRouter(prefix="/sign", tags=["sign language"])


@router.post("/predict", response_model=SignPredictResponse)
def predict(request: SignPredictRequest) -> SignPredictResponse:
    """Classify one isolated ISL sign from landmarks extracted by the client."""
    return sign_service.predict(request)


@router.post("/predict-video", response_model=SignPredictResponse)
def predict_video(
    file: UploadFile = File(...), settings: Settings = Depends(get_settings)
) -> SignPredictResponse:
    """Classify one isolated ISL sign from a video; landmarks are extracted here."""
    from app.ml.sign.preprocessing.landmarks import extract_sequence

    registry.sign_model()  # fail before the slow step when no model is installed
    with stored_upload(file, settings, "video") as path:
        points, aspect = extract_sequence(VideoReader(path, settings))
    return sign_service.predict_points(points, aspect)[0]


@router.post("/stream", response_model=SignStreamResponse)
def stream(
    request: SignStreamRequest, client: str = Depends(required_client_key)
) -> SignStreamResponse:
    """Feed a few new frames of a live session and get the current reading.

    Call this several times a second with only the frames captured since the last
    call. The decoder keeps a short sliding window in memory and never on disk.
    """
    return sign_service.stream(request, client)
