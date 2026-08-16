"""Fournisseur pour toute API compatible OpenAI.

Ecrit avec `httpx` plutot qu'avec un SDK, pour deux raisons :

  - le protocole « chat completions » est devenu un standard de fait. Le meme
    code parle a OpenAI, Mistral, Groq, Together, ou a un modele auto-heberge
    derriere vLLM. Changer de fournisseur devient une variable d'environnement ;
  - un SDK ajoute une dependance lourde et impose son propre client HTTP, alors
    qu'on veut controler les delais et reutiliser le pool de connexions.
"""

import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ai_service.providers.base import Completion, Message, ProviderError

logger = logging.getLogger(__name__)

# Au-dela, il ne s'agit plus d'une surcharge passagere : reessayer ne fera que
# repayer le meme echec.
RETRYABLE_STATUSES = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatibleProvider:
    """Parle a une API « chat completions »."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        client: httpx.AsyncClient,
        temperature: float = 0.3,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = client
        # Basse par defaut : on explique un programme scolaire, on n'ecrit pas
        # de la fiction. La justesse prime sur la variete.
        self._temperature = temperature

    @property
    def name(self) -> str:
        return f"openai-compatible:{self._model}"

    async def complete(self, messages: list[Message]) -> Completion:
        payload = self._payload(messages, stream=False)

        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(f"delai depasse : {exc}", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"erreur reseau : {exc}", retryable=True) from exc

        self._raise_for_status(response)
        return self._to_completion(response.json())

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Emet la reponse morceau par morceau.

        Le corps arrive au format « server-sent events » : des lignes prefixees
        par `data: `, terminees par `data: [DONE]`.
        """
        payload = self._payload(messages, stream=True)

        try:
            async with self._client.stream(
                "POST",
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            ) as response:
                self._raise_for_status(response)

                async for line in response.aiter_lines():
                    delta = _parse_stream_line(line)
                    if delta:
                        yield delta

        except httpx.TimeoutException as exc:
            raise ProviderError(f"delai depasse : {exc}", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"erreur reseau : {exc}", retryable=True) from exc

    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _payload(self, messages: list[Message], *, stream: bool) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._temperature,
            "stream": stream,
        }

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return

        retryable = response.status_code in RETRYABLE_STATUSES

        # Le corps de la reponse n'est pas remonte a l'appelant : il peut
        # contenir des detconseils de configuration, voire une partie de la cle.
        logger.error(
            "le fournisseur a repondu %d (reessayable : %s)",
            response.status_code,
            retryable,
        )
        raise ProviderError(f"statut {response.status_code}", retryable=retryable)

    def _to_completion(self, body: dict[str, Any]) -> Completion:
        try:
            choice = body["choices"][0]
            usage = body.get("usage", {})

            return Completion(
                text=choice["message"]["content"] or "",
                # Les jetons remontes par le fournisseur font foi : notre
                # estimation ne sert qu'avant l'appel.
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                model=body.get("model", self._model),
                finish_reason=choice.get("finish_reason", "stop"),
            )
        except (KeyError, IndexError, TypeError) as exc:
            # Une reponse de forme inattendue n'est pas une panne passagere :
            # la rejouer donnerait la meme chose.
            raise ProviderError(f"reponse illisible : {exc}", retryable=False) from exc


def _parse_stream_line(line: str) -> str | None:
    """Extrait le fragment de texte d'une ligne du flux.

    Renvoie None pour les lignes vides, les commentaires et le marqueur de fin.
    """
    if not line.startswith("data: "):
        return None

    payload = line.removeprefix("data: ").strip()
    if not payload or payload == "[DONE]":
        return None

    try:
        import json

        chunk = json.loads(payload)
        return chunk["choices"][0]["delta"].get("content") or None
    except (ValueError, KeyError, IndexError):
        # Une ligne malformee au milieu d'un flux ne doit pas tout interrompre.
        return None
