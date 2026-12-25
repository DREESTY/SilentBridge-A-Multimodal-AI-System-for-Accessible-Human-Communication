from contextlib import nullcontext

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.schemas.ml import SignPredictRequest
from app.schemas.multimodal import MultimodalResponse
from app.services import fusion_service
from app.services.media import stored_upload

router = APIRouter(prefix="/multimodal", tags=["multimodal"])


@router.post("/predict", response_model=MultimodalResponse)
def predict(
    sign_landmarks: str | None = Form(
        default=None, description="JSON of a /sign/predict request", max_length=20_000_000
    ),
    lip_video: UploadFile | None = File(default=None),
    audio: UploadFile | None = File(default=None),
    settings: Settings = Depends(get_settings),
) -> MultimodalResponse:
    """Fuse any combination of signing, silent lip video and speech.

    Every modality is optional, but at least one is needed. The response shows
    what each one read and how much it contributed.
    """
    if not (sign_landmarks or lip_video or audio):
        raise AppError(422, "no_input", "Provide signing, a lip video, or audio.")
    clip = None
    if sign_landmarks:
        try:
            clip = SignPredictRequest.model_validate_json(sign_landmarks)
        except ValidationError as exc:
            raise AppError(422, "validation_error", "sign_landmarks is not valid.") from exc
    with (
        stored_upload(lip_video, settings, "video") if lip_video else nullcontext() as lip_path,
        stored_upload(audio, settings, "audio") if audio else nullcontext() as audio_path,
    ):
        return fusion_service.fuse(clip, lip_path, audio_path, settings)
