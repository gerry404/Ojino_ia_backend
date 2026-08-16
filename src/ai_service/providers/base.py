"""Le port vers le modele.

Cinquieme port du projet, apres `SmsSender`, `MediaStorage`,
`NotificationSender` et `AiEngine`. Le motif est identique : une interface ici,
une implementation bouchonnee pour developper, une implementation reelle
ensuite.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Message:
    """Un message envoye au modele."""

    role: str
    content: str

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class Completion:
    """Ce que le modele repond.

    Une structure et non une simple chaine : le jour ou il faut facturer,
    deboguer ou tracer, on aurait a reprendre tous les appelants.
    """

    text: str
    input_tokens: int
    output_tokens: int
    model: str
    finish_reason: str = "stop"
    cited_notions: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ProviderError(Exception):
    """Echec d'inference.

    `retryable` distingue une surcharge passagere d'un refus sur le fond.
    Reessayer un refus ne fait que repayer le meme echec.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@runtime_checkable
class LLMProvider(Protocol):
    """Ce qu'un fournisseur doit savoir faire.

    Un `Protocol` plutot qu'une classe de base abstraite : il n'impose aucune
    heritage, ce qui laisse envelopper un client tiers sans l'adapter.
    """

    @property
    def name(self) -> str: ...

    async def complete(self, messages: list[Message]) -> Completion: ...

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Emet la reponse morceau par morceau.

        Le streaming arrive a l'etape 8 de la formation ; le port le prevoit des
        maintenant pour ne pas avoir a le rouvrir.
        """
        ...
