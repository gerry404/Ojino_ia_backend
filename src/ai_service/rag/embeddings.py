"""Les embeddings.

Encore un port : une interface, une implementation deterministe pour developper,
une implementation reelle ensuite.

⚠️ Changer de modele d'embeddings oblige a tout reindexer. Les vecteurs produits
par deux modeles differents ne sont pas comparables — la recherche continuerait
de fonctionner, mais donnerait n'importe quoi. Le nom du modele est donc
conserve avec l'index.
"""

import hashlib
import logging
import math
from typing import Protocol, runtime_checkable

import httpx

from ai_service.providers.base import ProviderError

logger = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    """Transforme du texte en vecteur."""

    @property
    def name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Embedder deterministe, pour le developpement et les tests.

    Il ne comprend rien au sens : il projette les mots dans un espace par
    hachage. Deux textes partageant des mots auront des vecteurs proches, ce qui
    suffit a eprouver toute la chaine — indexation, filtrage, fusion des scores —
    sans appeler de modele ni payer.

    Deterministe : le meme texte donne toujours le meme vecteur, ce qui rend les
    tests reproductibles.
    """

    def __init__(self, dimensions: int = 128) -> None:
        self._dimensions = dimensions

    @property
    def name(self) -> str:
        return f"hash-{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions

        for token in _tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self._dimensions
            # Le signe evite que tous les mots s'additionnent dans la meme
            # direction, ce qui rendrait tous les vecteurs colineaires.
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        return _normalize(vector)


class OpenAIEmbedder:
    """Embeddings via une API compatible OpenAI."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        client: httpx.AsyncClient,
        dimensions: int = 1536,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._dimensions = dimensions

    @property
    def name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            response = await self._client.post(
                f"{self._base_url}/embeddings",
                json={"model": self._model, "input": texts},
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"embeddings indisponibles : {exc}", retryable=True) from exc

        if not response.is_success:
            logger.error("le service d'embeddings a repondu %d", response.status_code)
            raise ProviderError(
                f"statut {response.status_code}",
                retryable=response.status_code in {429, 500, 502, 503, 504},
            )

        body = response.json()
        # L'ordre n'est pas garanti par le protocole : on trie sur l'index.
        items = sorted(body["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Similarite cosinus entre deux vecteurs deja normalises.

    Sur des vecteurs normalises, c'est un simple produit scalaire — d'ou la
    normalisation a la construction plutot qu'a chaque comparaison.
    """
    if len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True))


def _tokenize(text: str) -> list[str]:
    return [token for token in text.lower().split() if token]


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
