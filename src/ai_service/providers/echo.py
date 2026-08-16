"""Fournisseur de developpement : il fabrique une reponse.

Comme `LoggingSmsSender` dans l'auth-service et `CannedAiEngine` dans
l'assistant-service, il permet d'eprouver tout le parcours — contrat, prompts,
registres, securite — sans compte aupres d'un fournisseur ni facture.

Deux exigences le gouvernent :
  - etre reconnaissable au premier coup d'oeil, pour que personne ne prenne sa
    sortie pour une vraie reponse ;
  - consommer des jetons plausibles, sans quoi les quotas d'assistant-service ne
    pourraient pas etre eprouves.
"""

import asyncio
import logging
from collections.abc import AsyncIterator

from ai_service.providers.base import Completion, Message

logger = logging.getLogger(__name__)

PREFIX = "[REPONSE SIMULEE] "

# Environ quatre caracteres par jeton en francais. Approximation volontaire :
# elle ne sert qu'a produire un ordre de grandeur credible.
CHARS_PER_TOKEN = 4


class EchoProvider:
    """Renvoie une reponse construite a partir de ce qu'on lui donne."""

    @property
    def name(self) -> str:
        return "echo"

    async def complete(self, messages: list[Message]) -> Completion:
        question = _last_user_message(messages)
        system = _system_prompt(messages)

        logger.warning(
            "[MODELE SIMULE] question de %d caracteres, consigne de %d caracteres",
            len(question),
            len(system),
        )

        text = _build_reply(question, system)

        return Completion(
            text=text,
            input_tokens=_estimate_tokens(messages),
            output_tokens=len(text) // CHARS_PER_TOKEN,
            model="echo-v1",
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Decoupe la reponse en mots pour imiter un vrai flux.

        Le petit delai n'est pas cosmetique : sans lui, le flux arriverait d'un
        bloc et ne permettrait pas de verifier que le client affiche bien au fil
        de l'eau.
        """
        completion = await self.complete(messages)

        for word in completion.text.split(" "):
            yield word + " "
            await asyncio.sleep(0.02)


def _build_reply(question: str, system: str) -> str:
    parts = [PREFIX, f'Tu demandes : "{_trim(question)}". ']

    if system:
        first_line = system.strip().splitlines()[0]
        parts.append(f"Consigne active : {first_line} ")

    parts.append(
        "Cette reponse est fabriquee : aucun modele n'a ete appele. "
        "Change le fournisseur pour obtenir une vraie reponse."
    )
    return "".join(parts)


def _last_user_message(messages: list[Message]) -> str:
    for message in reversed(messages):
        if message.role == Message.USER:
            return message.content
    return ""


def _system_prompt(messages: list[Message]) -> str:
    return "\n".join(m.content for m in messages if m.role == Message.SYSTEM)


def _estimate_tokens(messages: list[Message]) -> int:
    return sum(len(m.content) for m in messages) // CHARS_PER_TOKEN


def _trim(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else text[:limit] + "..."
