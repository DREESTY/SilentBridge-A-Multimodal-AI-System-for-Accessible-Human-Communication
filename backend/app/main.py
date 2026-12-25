"""SilentBridge API."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import (
    analytics,
    health,
    history,
    learning,
    lipreading,
    multimodal,
    sign,
    speech,
)
from app.core.config import get_settings
from app.core.errors import install_error_handlers
from app.core.logging import configure_logging
from app.core.security import ProtectionMiddleware
from app.services.registry import sync_registry_to_database

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    sync_registry_to_database()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, json_output=settings.environment == "production")
    app = FastAPI(
        title="SilentBridge API",
        version=__version__,
        description=(
            "Isolated Indian Sign Language recognition, visual speech recognition, multimodal "
            "fusion, speech services and sign practice. Predictions are assistive and can be "
            "wrong; do not rely on them for medical, legal or emergency communication."
        ),
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(ProtectionMiddleware, settings=settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Client-Id"],
    )
    install_error_handlers(app)
    for module in (health, sign, lipreading, multimodal, speech, learning, analytics, history):
        app.include_router(module.router, prefix="/api")
    return app


app = create_app()
