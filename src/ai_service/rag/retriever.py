"""La recuperation de contexte.

Assemble l'embedder et l'index pour repondre a une question : quels extraits du
programme eclairent cette question, pour cet eleve-la.
"""

import logging

from ai_service.rag.embeddings import Embedder
from ai_service.rag.models import SearchFilter, SearchResult
from ai_service.rag.store import VectorStore
from ai_service.schemas.completion import StudyContext

logger = logging.getLogger(__name__)

# Trois a cinq extraits, pas vingt. Au-dela on noie le modele et l'on paie plus
# cher pour une reponse moins bonne.
DEFAULT_LIMIT = 4

# En dessous, l'extrait n'a probablement rien a voir avec la question. Mieux vaut
# ne rien joindre qu'ajouter du bruit.
MIN_SCORE = 0.15


class Retriever:
    """Trouve les extraits pertinents pour une question."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    @property
    def embedder(self) -> Embedder:
        """L'embedder utilise, expose pour l'indexation.

        Indexer avec un autre embedder que celui de la recherche produirait des
        vecteurs incomparables : la recherche continuerait de fonctionner et
        rendrait n'importe quoi. Les partager est donc une contrainte, pas une
        commodite.
        """
        return self._embedder

    @property
    def store(self) -> VectorStore:
        return self._store

    async def retrieve(
        self,
        question: str,
        context: StudyContext,
        limit: int = DEFAULT_LIMIT,
    ) -> list[SearchResult]:
        """Les extraits qui eclairent cette question pour cet eleve.

        Renvoie une liste vide plutot que d'echouer si l'index est vide ou si
        rien ne depasse le seuil : une reponse sans ancrage vaut mieux que pas de
        reponse.
        """
        filters = _filters_from(context)

        vectors = await self._embedder.embed([question])
        if not vectors:
            return []

        results = await self._store.search(question, vectors[0], filters, limit)
        kept = [result for result in results if result.score >= MIN_SCORE]

        logger.debug(
            "recherche « %s » : %d candidats, %d retenus",
            question[:60],
            len(results),
            len(kept),
        )
        return kept

    def format_for_prompt(self, results: list[SearchResult]) -> str:
        """Met en forme les extraits pour le prompt.

        Chaque extrait est etiquete par sa notion : c'est ce qui permet au modele
        de citer sa source, et a l'eleve de savoir ou relire.
        """
        if not results:
            return ""

        blocks = []
        for index, result in enumerate(results, start=1):
            label = result.chunk.notion_code or result.chunk.chapter_code or "programme"
            blocks.append(f"[{index}] ({label}) {result.chunk.text}")

        return "## Extraits du programme\n\n" + "\n\n".join(blocks)

    @staticmethod
    def cited_notions(results: list[SearchResult]) -> list[str]:
        """Les notions effectivement mobilisees, sans doublon et dans l'ordre."""
        seen: list[str] = []
        for result in results:
            code = result.chunk.notion_code
            if code and code not in seen:
                seen.append(code)
        return seen


def _filters_from(context: StudyContext) -> SearchFilter:
    """Traduit le contexte de l'eleve en filtre de recherche.

    Le niveau est le filtre qui compte : sans lui, un eleve de 5e recevrait des
    extraits de Terminale des lors qu'ils sont semantiquement proches.
    """
    return SearchFilter(
        system_code=context.system_code,
        level_code=context.level_code,
        subject_codes=context.subjects,
    )
