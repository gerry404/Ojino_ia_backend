"""L'endpoint que `assistant-service` appelle."""

import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from ai_service.api.deps import InternalAuth, ProviderDep, RetrieverDep, SettingsDep
from ai_service.errors import engine_failed, question_too_long
from ai_service.prompts.loader import build_system_prompt
from ai_service.providers.base import Completion, LLMProvider, Message, ProviderError
from ai_service.rag.models import SearchResult
from ai_service.rag.retriever import Retriever
from ai_service.safety.output import enforce_length, has_leaked_the_system_prompt
from ai_service.schemas.completion import CompletionRequest, CompletionResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["completion"], dependencies=[InternalAuth])


@router.post("/completion", response_model=CompletionResponse)
async def complete(
    request: CompletionRequest,
    provider: ProviderDep,
    retriever: RetrieverDep,
    settings: SettingsDep,
) -> CompletionResponse:
    """Repond a une question.

    Ce service ne verifie aucun quota : c'est `assistant-service` qui decide qui
    a le droit de poser une question et combien de fois. Le controle de taille
    ci-dessous est un garde-fou technique, pas une regle metier.
    """
    _reject_if_too_long(request, settings.max_input_chars)

    extracts = await retriever.retrieve(request.question, request.context)
    messages = _build_messages(request, retriever, extracts)

    try:
        completion = await provider.complete(messages)
    except ProviderError as exc:
        raise _translate(exc, provider) from exc

    return _to_response(completion, request, extracts)


@router.post("/completion/stream")
async def complete_stream(
    request: CompletionRequest,
    provider: ProviderDep,
    retriever: RetrieverDep,
    settings: SettingsDep,
) -> StreamingResponse:
    """Repond en flux.

    Server-sent events plutot que WebSocket : la reconnexion est automatique, le
    typage des evenements est natif, et le navigateur les lit avec `EventSource`.
    Le WebSocket est bidirectionnel — on n'en a pas besoin ici, et il coute plus
    cher en complexite cliente.
    """
    _reject_if_too_long(request, settings.max_input_chars)

    extracts = await retriever.retrieve(request.question, request.context)
    messages = _build_messages(request, retriever, extracts)

    return StreamingResponse(
        _events(provider, messages, request, extracts),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # Sans cet en-tete, un reverse proxy tamponne la reponse et le client
            # recoit tout d'un bloc a la fin : on aurait fait le flux pour rien.
            "X-Accel-Buffering": "no",
        },
    )


async def _events(
    provider: LLMProvider,
    messages: list[Message],
    request: CompletionRequest,
    extracts: list[SearchResult],
) -> AsyncIterator[str]:
    """Produit le flux d'evenements.

    Trois garanties que le client attend :
      - un marqueur de fin explicite, sans quoi il ne distingue pas « termine »
        de « connexion perdue » ;
      - un evenement d'erreur, sans quoi un flux qui meurt laisse l'interface en
        chargement pour toujours ;
      - un dernier evenement portant les jetons, sans quoi `assistant-service`
        ne peut pas decompter le quota.
    """
    limit = request.language_register.max_reply_chars
    emitted = 0

    try:
        async for delta in provider.stream(messages):
            # La limite du registre s'applique aussi au flux : sinon un enfant de
            # grande section recevrait deux mille caracteres, un morceau a la
            # fois.
            if emitted >= limit:
                break

            piece = delta[: limit - emitted]
            emitted += len(piece)
            yield _sse({"delta": piece})

        yield _sse(
            {
                "citedNotions": Retriever.cited_notions(extracts)
                or ([request.context.notion_code] if request.context.notion_code else []),
                "outputTokens": emitted // 4,
            },
            event="done",
        )
        yield "data: [DONE]\n\n"

    except ProviderError as exc:
        logger.error("flux interrompu (reessayable : %s) : %s", exc.retryable, exc)
        yield _sse(
            {"code": "engine_failed", "retryable": exc.retryable},
            event="error",
        )


def _sse(payload: dict, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _reject_if_too_long(request: CompletionRequest, maximum: int) -> None:
    if len(request.question) > maximum:
        raise question_too_long(len(request.question), maximum)


def _build_messages(
    request: CompletionRequest,
    retriever: Retriever,
    extracts: list[SearchResult],
) -> list[Message]:
    """Assemble ce qui part au modele.

    L'ordre est celui que les modeles attendent : la consigne systeme, puis
    l'historique, puis la question. Placer la question ailleurs qu'a la fin
    degrade nettement la reponse.
    """
    system = build_system_prompt(request.language_register, request.context)

    passages = retriever.format_for_prompt(extracts)
    if passages:
        system = f"{system}\n\n---\n\n{passages}"

    messages = [Message(role=Message.SYSTEM, content=system)]
    messages.extend(Message(role=turn.role, content=turn.content) for turn in request.history)
    messages.append(Message(role=Message.USER, content=request.question))

    return messages


def _translate(exc: ProviderError, provider: LLMProvider):
    """Traduit un echec du fournisseur en erreur d'API.

    Le detail technique reste dans les journaux : le renvoyer documenterait le
    serveur pour un attaquant.
    """
    logger.error(
        "echec du fournisseur %s (reessayable : %s) : %s",
        provider.name,
        exc.retryable,
        exc,
    )
    return engine_failed(exc.retryable)


def _to_response(
    completion: Completion,
    request: CompletionRequest,
    extracts: list[SearchResult],
) -> CompletionResponse:
    """Traduit la sortie du fournisseur en reponse d'API."""
    text = enforce_length(completion.text, request.language_register)

    if has_leaked_the_system_prompt(text):
        # Rare, mais visible et embarrassant : on le trace pour pouvoir corriger
        # le prompt, sans casser la reponse de l'eleve.
        logger.warning("la reponse semble reciter la consigne systeme")

    cited = (
        Retriever.cited_notions(extracts)
        or completion.cited_notions
        or ([request.context.notion_code] if request.context.notion_code else [])
    )

    return CompletionResponse(
        text=text,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        model=completion.model,
        cited_notions=cited,
    )
