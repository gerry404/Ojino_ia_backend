"""L'index vectoriel.

Un port de plus. L'implementation en memoire permet de developper et de tester
toute la chaine sans faire tourner de base vectorielle ; Qdrant prendra le relais
en production sans que rien d'autre ne change.
"""

import logging
import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable

from ai_service.rag.embeddings import cosine_similarity
from ai_service.rag.models import Chunk, SearchFilter, SearchResult

logger = logging.getLogger(__name__)

# Poids de la partie semantique dans la fusion. La recherche hybride apporte un
# gain net sur la recherche semantique seule : cette derniere rate les termes
# exacts, et un eleve qui cherche « theoreme de Pythagore » veut ces mots-la.
DENSE_WEIGHT = 0.65


@runtime_checkable
class VectorStore(Protocol):
    """Ce qu'un index doit savoir faire."""

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int: ...

    async def search(
        self,
        query: str,
        query_vector: list[float],
        filters: SearchFilter,
        limit: int,
    ) -> list[SearchResult]: ...

    async def count(self) -> int: ...

    async def clear(self) -> None: ...


class InMemoryVectorStore:
    """Index en memoire, avec recherche hybride.

    Suffisant jusqu'a quelques dizaines de milliers de fragments — bien au-dela
    de ce que represente le programme scolaire d'un pays. Au-dela, ou pour
    survivre a un redemarrage, passer a Qdrant.
    """

    def __init__(self, embedder_name: str) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}
        # Conserve avec l'index : melanger des vecteurs produits par deux modeles
        # donnerait des resultats absurdes sans lever la moindre erreur.
        self._embedder_name = embedder_name

    @property
    def embedder_name(self) -> str:
        return self._embedder_name

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("autant de vecteurs que de fragments sont attendus")

        for chunk, vector in zip(chunks, vectors, strict=True):
            self._chunks[chunk.id] = chunk
            self._vectors[chunk.id] = vector

        return len(chunks)

    async def search(
        self,
        query: str,
        query_vector: list[float],
        filters: SearchFilter,
        limit: int = 5,
    ) -> list[SearchResult]:
        """Recherche hybride, filtree en amont.

        Le filtrage par metadonnees precede le calcul de similarite : sans lui,
        un eleve de 5e pourrait recevoir un extrait de Terminale simplement
        parce qu'il est semantiquement proche.
        """
        candidates = [chunk for chunk in self._chunks.values() if filters.matches(chunk)]
        if not candidates:
            return []

        query_terms = _tokenize(query)
        document_frequency = _document_frequency(candidates)

        results = []
        for chunk in candidates:
            dense = cosine_similarity(query_vector, self._vectors[chunk.id])
            sparse = _lexical_score(
                query_terms, chunk.text, document_frequency, len(candidates)
            )

            results.append(
                SearchResult(
                    chunk=chunk,
                    score=DENSE_WEIGHT * dense + (1 - DENSE_WEIGHT) * sparse,
                    dense_score=dense,
                    sparse_score=sparse,
                )
            )

        results.sort(key=lambda result: result.score, reverse=True)
        return results[:limit]

    async def count(self) -> int:
        return len(self._chunks)

    async def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()


# ----------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _document_frequency(chunks: list[Chunk]) -> Counter[str]:
    """Combien de fragments contiennent chaque terme.

    Sert a ponderer : un mot present partout n'aide pas a distinguer.
    """
    frequency: Counter[str] = Counter()
    for chunk in chunks:
        frequency.update(set(_tokenize(chunk.text)))
    return frequency


def _lexical_score(
    query_terms: list[str],
    document: str,
    document_frequency: Counter[str],
    total_documents: int,
) -> float:
    """Score lexical normalise entre 0 et 1.

    Inspire de BM25 sans en etre un : la longueur du document n'entre pas dans
    le calcul, les fragments etant deja de taille homogene par construction.
    """
    if not query_terms:
        return 0.0

    document_terms = Counter(_tokenize(document))
    score = 0.0

    for term in query_terms:
        occurrences = document_terms.get(term, 0)
        if occurrences == 0:
            continue

        # Frequence inverse : plus le terme est rare, plus il compte.
        rarity = math.log(1 + total_documents / (1 + document_frequency.get(term, 0)))
        # Saturation : la dixieme occurrence d'un mot n'apporte pas dix fois
        # plus que la premiere.
        saturation = occurrences / (occurrences + 1.5)
        score += rarity * saturation

    return min(score / len(query_terms), 1.0)
