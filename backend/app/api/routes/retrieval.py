"""HTTP routes for semantic retrieval."""

from fastapi import APIRouter, Depends, Request

from app.core.auth import require_human_or_standalone
from app.core.config import get_settings
from app.retrieval.schemas import RetrievalSearchRequest, RetrievalSearchResponse
from app.retrieval.service import retrieve_relevant_chunks
from app.storage.database import SQLiteDatabase

router = APIRouter(
    prefix="/retrieval",
    tags=["retrieval"],
    dependencies=[Depends(require_human_or_standalone)],
)


@router.post("/search", response_model=RetrievalSearchResponse)
def search_retrieval(
    payload: RetrievalSearchRequest,
    request: Request,
) -> RetrievalSearchResponse:
    """Validate query input and retrieve ranked evidence chunks from Qdrant."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    database: SQLiteDatabase = request.app.state.database
    qdrant_client = request.app.state.qdrant_client
    return retrieve_relevant_chunks(
        payload,
        settings=settings,
        database=database,
        qdrant_client=qdrant_client,
    )
