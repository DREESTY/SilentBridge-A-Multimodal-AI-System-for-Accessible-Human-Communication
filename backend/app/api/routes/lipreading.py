from fastapi import APIRouter, Depends, File, UploadFile

from app.core.config import Settings, get_settings
from app.schemas.ml import LipPredictResponse
from app.services import lipreading_service, registry
from app.services.media import stored_upload

router = APIRouter(prefix="/lipreading", tags=["lip reading"])


@router.post("/predict", response_model=LipPredictResponse)
def predict(
    file: UploadFile = File(...), settings: Settings = Depends(get_settings)
) -> LipPredictResponse:
    """Transcribe speech from lip movement alone. An audio track, if any, is not decoded."""
    registry.lip_model()  # fail before the slow step when no model is installed
    with stored_upload(file, settings, "video") as path:
        return lipreading_service.predict(path, settings)
