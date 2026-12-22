from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.middleware import ServiceBoundaryMiddleware
from app.services.jobs.manager import manager
from app.services.synchronization.ctc_aligner import check_alignment_assets


@asynccontextmanager
async def lifespan(_: FastAPI):
    check_alignment_assets()
    manager.start()
    yield
    manager.stop()


app = FastAPI(title="VerseAI", version="1.0.0", lifespan=lifespan)
app.add_middleware(ServiceBoundaryMiddleware)
app.include_router(router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "verseai", "api_version": "v1"}
