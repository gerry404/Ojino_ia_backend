"""Point d'entree du service d'inference.

Ce module initialise l'application, enregistre les routeurs et configure le
cycle de vie. Il ne contient ni logique metier, ni appel au modele, ni gros
endpoint — c'est la regle qui garde un `main.py` lisible a mesure que le service
grossit.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from ai_service.api.v1 import completion, correction, generation, index
from ai_service.config import get_settings
from ai_service.errors import ApiError, handle_api_error
from ai_service.rag.factory import build_retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Ouvre les ressources partagees au demarrage, les ferme a l'arret.

    Le client HTTP est partage volontairement : en creer un par requete
    ouvrirait une connexion TCP a chaque fois, alors qu'un client partage
    reutilise son pool. C'est un facteur dix sur la latence.
    """
    settings = get_settings()

    app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(settings.request_timeout_seconds, connect=5.0)
    )

    # L'index vit aussi longtemps que le processus : le reconstruire par requete
    # reviendrait a le vider a chaque question.
    app.state.retriever = build_retriever(settings, app.state.http)

    logger.info(
        "%s demarre sur le port %d, fournisseur '%s'",
        settings.service_name,
        settings.port,
        settings.llm_provider,
    )

    yield

    await app.state.http.aclose()
    logger.info("service arrete")


app = FastAPI(
    title="Ojino - service d'inference",
    description=(
        "Appele uniquement par assistant-service. "
        "Ne porte aucune regle metier : ni quota, ni conversation."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_exception_handler(ApiError, handle_api_error)
app.include_router(completion.router)
app.include_router(generation.router)
app.include_router(correction.router)
app.include_router(index.router)


@app.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    """Sonde de sante, publique comme celle des services Spring.

    Elle expose le fournisseur actif : savoir qu'une instance tourne encore en
    mode simule est precisement ce qu'on veut voir tout de suite.
    """
    settings = get_settings()
    return {
        "status": "UP",
        "service": settings.service_name,
        "provider": settings.llm_provider,
    }
