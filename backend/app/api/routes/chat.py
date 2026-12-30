"""HTTP routes for grounded question answering."""

from fastapi import APIRouter, Depends, Request

from app.core.auth import require_human_or_standalone
from app.core.config import get_settings
from app.generation.schemas import ChatAskRequest, ChatAskResponse
from app.generation.service import answer_question
from app.storage.database import SQLiteDatabase

router = APIRouter(
    prefix="/chat",
    tags=["chat"],
    dependencies=[Depends(require_human_or_standalone)],
)


@router.post("/ask", response_model=ChatAskResponse)
def ask_chat(
    payload: ChatAskRequest,
    request: Request,
) -> ChatAskResponse:
    """Answer a question strictly from consented, retrieved document passages with citations."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    database: SQLiteDatabase = request.app.state.database
    qdrant_client = request.app.state.qdrant_client
    return answer_question(
        payload,
        settings=settings,
        database=database,
        qdrant_client=qdrant_client,
    )
