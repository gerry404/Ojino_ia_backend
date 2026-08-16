"""Indexation du programme, declenchee par l'exploitation.

Ce service ne detient aucun contenu : il en construit une copie indexee a partir
de `content-service`. Perdre l'index n'est jamais une perte de donnees — il se
reconstruit.

⚠️ L'indexation est synchrone, et une classe entiere peut prendre plusieurs
minutes. Au-dela d'un corpus modeste, cette route devra deposer un travail dans
une file plutot que de faire attendre l'appelant. Ce n'est pas le cas
aujourd'hui, et mieux vaut l'ecrire que de le decouvrir en production.
"""

import logging

from fastapi import APIRouter

from ai_service.api.deps import HttpDep, InternalAuth, RetrieverDep, SettingsDep
from ai_service.rag.ingestion import ContentIngestor
from ai_service.schemas.completion import OjinoModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/index", tags=["index"], dependencies=[InternalAuth])


class IndexRequest(OjinoModel):
    system_code: str
    level_code: str


class IndexResponse(OjinoModel):
    indexed: int
    total: int
    embedder: str


class IndexStatus(OjinoModel):
    total: int
    embedder: str


@router.post("", response_model=IndexResponse)
async def index_level(
    request: IndexRequest,
    retriever: RetrieverDep,
    client: HttpDep,
    settings: SettingsDep,
) -> IndexResponse:
    """Indexe le contenu publie d'une classe.

    L'embedder est celui du chercheur, et non un nouveau : indexer avec un autre
    modele produirait des vecteurs incomparables, et la recherche rendrait
    n'importe quoi sans jamais echouer.
    """
    ingestor = ContentIngestor(
        client=client,
        base_url=settings.content_service_url,
        embedder=retriever.embedder,
        store=retriever.store,
    )

    indexed = await ingestor.ingest_level(request.system_code, request.level_code)

    return IndexResponse(
        indexed=indexed,
        total=await retriever.store.count(),
        embedder=retriever.embedder.name,
    )


@router.get("", response_model=IndexStatus)
async def index_status(retriever: RetrieverDep) -> IndexStatus:
    """L'etat de l'index.

    Expose le nom de l'embedder : constater qu'une instance tourne encore sur
    l'embedder de developpement est exactement ce qu'on veut voir tout de suite.
    """
    return IndexStatus(
        total=await retriever.store.count(),
        embedder=retriever.embedder.name,
    )
