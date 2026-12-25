from fastapi import APIRouter, Depends, File, Form, Response, UploadFile

from app.core.config import Settings, get_settings
from app.schemas.ml import SpeechResponse, SynthesisRequest
from app.services import speech_service
from app.services.media import stored_upload

router = APIRouter(prefix="/speech", tags=["speech"])


@router.post("/transcribe", response_model=SpeechResponse)
def transcribe(
    file: UploadFile = File(...),
    language: str | None = Form(default=None, pattern=r"^[a-z]{2}$"),
    settings: Settings = Depends(get_settings),
) -> SpeechResponse:
    """Transcribe one audio chunk. Leave ``language`` empty to detect it."""
    with stored_upload(file, settings, "audio") as path:
        return speech_service.transcribe(path, language)


@router.post(
    "/synthesize", response_class=Response, responses={200: {"content": {"audio/wav": {}}}}
)
def synthesize(request: SynthesisRequest) -> Response:
    """Speak text on the server, for clients without speech synthesis."""
    audio = speech_service.synthesize(request.text, request.rate, request.language)
    return Response(audio, media_type="audio/wav")
