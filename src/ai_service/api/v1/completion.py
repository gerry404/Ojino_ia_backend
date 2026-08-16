"""L'endpoint que `assistant-service` appelle."""

import logging

from fastapi import APIRouter

from ai_service.api.deps import InternalAuth, ProviderDep, SettingsDep
from ai_service.errors import engine_failed, question_too_long
from ai_service.prompts.loader import build_system_prompt
from ai_service.providers.base import Completion, Message, ProviderError
from ai_service.schemas.completion import CompletionRequest, CompletionResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["completion"], dependencies=[InternalAuth])


@router.post("/completion", response_model=CompletionResponse)
async def complete(
    request: CompletionRequest,
    provider: ProviderDep,
    settings: SettingsDep,
) -> CompletionResponse:
    """Repond a une question.

    Ce service ne verifie aucun quota : c'est `assistant-service` qui decide qui
    a le droit de poser une question et combien de fois. Le controle de taille
    ci-dessous est un garde-fou technique, pas une regle metier.
    """
    if len(request.question) > settings.max_input_chars:
        raise question_too_long(len(request.question), settings.max_input_chars)

    messages = _build_messages(request)

    try:
        completion = await provider.complete(messages)
    except ProviderError as exc:
        # Le detail technique reste dans les journaux : le renvoyer
        # documenterait le serveur pour un attaquant.
        logger.error(
            "echec du fournisseur %s (reessayable : %s) : %s",
            provider.name,
            exc.retryable,
            exc,
        )
        raise engine_failed(exc.retryable) from exc

    return _to_response(completion, request)


def _build_messages(request: CompletionRequest) -> list[Message]:
    """Assemble ce qui part au modele.

    L'ordre est celui que les modeles attendent : la consigne systeme, puis
    l'historique, puis la question. Placer la question ailleurs qu'a la fin
    degrade nettement la reponse.
    """
    system = build_system_prompt(request.language_register, request.context)

    messages = [Message(role=Message.SYSTEM, content=system)]
    messages.extend(Message(role=turn.role, content=turn.content) for turn in request.history)
    messages.append(Message(role=Message.USER, content=request.question))

    return messages


def _to_response(completion: Completion, request: CompletionRequest) -> CompletionResponse:
    """Traduit la sortie du fournisseur en reponse d'API.

    La notion visee est citee par defaut : la reponse s'appuie dessus, et
    `assistant-service` s'en sert pour relier l'echange au programme.
    """
    cited = completion.cited_notions or (
        [request.context.notion_code] if request.context.notion_code else []
    )

    return CompletionResponse(
        text=completion.text,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        model=completion.model,
        cited_notions=cited,
    )
