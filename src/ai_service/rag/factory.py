"""Construction de la chaine de recherche.

Meme principe que `providers/factory.py` : un seul endroit decide quelle
implementation tourne, et le reste du code ne connait que les interfaces.
"""

import logging

import httpx

from ai_service.config import Settings
from ai_service.rag.embeddings import Embedder, HashEmbedder, OpenAIEmbedder
from ai_service.rag.retriever import Retriever
from ai_service.rag.store import InMemoryVectorStore

logger = logging.getLogger(__name__)


def build_embedder(settings: Settings, client: httpx.AsyncClient) -> Embedder:
    """L'embedder actif.

    Le defaut est deterministe et gratuit : demarrer sans compte ni facture est
    ce qui rend le service developpable.
    """
    if settings.embedding_provider == "hash":
        return HashEmbedder(dimensions=settings.embedding_dimensions)

    if settings.embedding_provider == "openai":
        if not settings.llm_api_key:
            # Echouer au demarrage plutot qu'a la premiere question : le
            # probleme se voit au deploiement, pas en production devant un eleve.
            raise ValueError(
                "embedding_provider='openai' exige llm_api_key ; "
                "sans cle, garder embedding_provider='hash'"
            )
        return OpenAIEmbedder(
            api_key=settings.llm_api_key,
            model=settings.embedding_model,
            base_url=settings.llm_base_url,
            client=client,
            dimensions=settings.embedding_dimensions,
        )

    raise ValueError(
        f"embedding_provider inconnu : '{settings.embedding_provider}' "
        "(attendu : 'hash' ou 'openai')"
    )


def build_retriever(settings: Settings, client: httpx.AsyncClient) -> Retriever:
    """Le chercheur d'extraits, embedder et index assembles.

    L'index est en memoire : il disparait au redemarrage et ne se partage pas
    entre instances. C'est assumé tant que le contenu tient en memoire ; le jour
    ou il ne tiendra plus, seul ce fichier changera — `Retriever` ne connait que
    l'interface `VectorStore`.
    """
    embedder = build_embedder(settings, client)
    logger.info("recherche de contexte : embedder '%s'", embedder.name)

    return Retriever(embedder, InMemoryVectorStore(embedder_name=embedder.name))
