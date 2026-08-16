"""L'indexation du contenu venu de `content-service`.

Ce service ne detient aucun contenu : il en construit une copie indexee, qu'il
peut reconstruire a tout moment. Perdre l'index n'est donc jamais une perte de
donnees.
"""

import logging

import httpx

from ai_service.rag.chunking import chunk_document
from ai_service.rag.embeddings import Embedder
from ai_service.rag.models import Chunk
from ai_service.rag.store import VectorStore

logger = logging.getLogger(__name__)

# Les embeddings se facturent et se limitent a l'appel : mieux vaut peu de gros
# lots que beaucoup de petits.
BATCH_SIZE = 64


class ContentIngestor:
    """Recupere le programme et l'indexe."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        embedder: Embedder,
        store: VectorStore,
    ) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._embedder = embedder
        self._store = store

    async def ingest_level(self, system_code: str, level_code: str) -> int:
        """Indexe tout le contenu publie d'une classe.

        Ne recupere que ce qui est publie : `content-service` filtre deja les
        brouillons, et contourner ce filtre exposerait du contenu non relu.

        @return le nombre de fragments indexes
        """
        chapters = await self._get(
            f"/api/v1/curriculum/systems/{system_code}/levels/{level_code}/chapters"
        )
        if not chapters:
            logger.warning("aucun chapitre publie pour %s / %s", system_code, level_code)
            return 0

        chunks: list[Chunk] = []

        for chapter in chapters:
            notions = await self._get(
                f"/api/v1/curriculum/systems/{system_code}/chapters/{chapter['code']}/notions"
            )

            for notion in notions:
                chunks.extend(
                    await self._chunks_for_notion(system_code, level_code, chapter, notion)
                )

        return await self._index(chunks)

    # ------------------------------------------------------------------

    async def _chunks_for_notion(
        self,
        system_code: str,
        level_code: str,
        chapter: dict,
        notion: dict,
    ) -> list[Chunk]:
        """Un fragment pour le resume de la notion, plus ses supports."""
        base = Chunk(
            id=f"{system_code}:{notion['code']}",
            text="",
            system_code=system_code,
            level_code=level_code,
            cycle=chapter.get("cycle", ""),
            notion_code=notion["code"],
            chapter_code=chapter["code"],
            subject_code=chapter.get("anchorCode"),
        )

        chunks: list[Chunk] = []

        summary = notion.get("summary")
        if summary:
            # Le resume est court et se suffit : le decouper le priverait de son
            # unite.
            chunks.append(
                Chunk(**{**base.__dict__, "id": f"{base.id}:summary", "text": summary})
            )

        resources = await self._get(
            f"/api/v1/curriculum/systems/{system_code}/notions/{notion['code']}/resources"
        )

        for resource in resources:
            body = resource.get("body")
            if not body:
                # Une video ou un lien n'a pas de texte a indexer.
                continue

            source = Chunk(
                **{
                    **base.__dict__,
                    "id": f"{base.id}:{resource['code']}",
                    "text": "",
                    "resource_type": resource.get("type"),
                }
            )
            chunks.extend(chunk_document(body, base=source))

        return chunks

    async def _index(self, chunks: list[Chunk]) -> int:
        indexed = 0

        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            vectors = await self._embedder.embed([chunk.text for chunk in batch])
            indexed += await self._store.upsert(batch, vectors)

        logger.info("%d fragments indexes", indexed)
        return indexed

    async def _get(self, path: str) -> list[dict]:
        """Appelle content-service, sans jamais faire echouer l'indexation.

        Un chapitre indisponible ne doit pas interrompre l'indexation des
        autres : un index partiel vaut mieux qu'aucun index.
        """
        try:
            response = await self._client.get(f"{self._base_url}{path}")
            if not response.is_success:
                logger.warning("content-service a repondu %d sur %s", response.status_code, path)
                return []
            body = response.json()
            return body if isinstance(body, list) else []

        except httpx.HTTPError as exc:
            logger.warning("content-service injoignable sur %s : %s", path, exc)
            return []
