from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.core.config import Settings, get_settings
from app.integrations.qdrant import create_qdrant_client
from app.storage.database import SQLiteDatabase


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        qdrant_client = create_qdrant_client(app_settings)
        try:
            database = SQLiteDatabase(app_settings.database_path)
            database.initialize()
            # Single-process MVP startup recovery: clear any interrupted embedding claims.
            database.recover_interrupted_embeddings()
            database.migrate_legacy_unindexed_documents(
                expected_provider=app_settings.embedding_provider,
                expected_embedding_identity=app_settings.embedding_identity,
            )
            application.state.settings = app_settings
            application.state.qdrant_client = qdrant_client
            application.state.database = database
            yield
        finally:
            qdrant_client.close()

    application = FastAPI(title=app_settings.app_name, lifespan=lifespan)
    application.include_router(health_router)
    from app.api.routes.chat import router as chat_router
    from app.api.routes.documents import router as documents_router
    from app.api.routes.retrieval import router as retrieval_router

    application.include_router(documents_router)
    application.include_router(retrieval_router)
    application.include_router(chat_router)

    return application


app = create_app()
