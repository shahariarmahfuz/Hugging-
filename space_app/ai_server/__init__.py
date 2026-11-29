"""Next Egg AI modular server package (lazy FastAPI app factory for lightweight imports)."""

from typing import Any

_APP_INSTANCE: Any = None


def create_app():
    """Create and wire the modular Next Egg AI FastAPI application."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    from .config import MODEL_LABEL
    from .routes import mount_frontend_assets, router

    application = FastAPI(title=MODEL_LABEL)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    mount_frontend_assets(application)
    return application


def get_app():
    """Return the singleton FastAPI app instance."""
    global _APP_INSTANCE
    if _APP_INSTANCE is None:
        _APP_INSTANCE = create_app()
    return _APP_INSTANCE


def __getattr__(name: str) -> Any:
    if name == "app":
        return get_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["app", "create_app", "get_app"]
