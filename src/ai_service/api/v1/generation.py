"""Generation d'exercices, appelee depuis le back-office.

Ce n'est pas une route eleve : c'est un outil d'auteur. Un enseignant demande un
lot d'exercices sur une notion, les relit, et publie ceux qu'il garde.
"""

import logging

from fastapi import APIRouter
from pydantic import ValidationError

from ai_service.api.deps import InternalAuth, ProviderDep, RetrieverDep
from ai_service.errors import engine_failed, generation_unusable
from ai_service.prompts.loader import build_system_prompt, task_prompt
from ai_service.providers.base import Message, ProviderError
from ai_service.rag.retriever import Retriever
from ai_service.schemas.completion import LanguageRegister
from ai_service.schemas.generation import (
    GeneratedExercise,
    GenerationRequest,
    GenerationResponse,
)
from ai_service.structured import extract_json

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["generation"], dependencies=[InternalAuth])


@router.post("/generation/exercises", response_model=GenerationResponse)
async def generate_exercises(
    request: GenerationRequest,
    provider: ProviderDep,
    retriever: RetrieverDep,
) -> GenerationResponse:
    """Produit un lot d'exercices sur une notion.

    Le resultat est toujours rendu en brouillon. Un exercice genere n'a ete relu
    par personne ; le publier directement mettrait devant un eleve un enonce que
    personne n'a verifie.
    """
    messages = await _build_messages(request, retriever)

    try:
        completion = await provider.complete(messages)
    except ProviderError as exc:
        logger.error("generation impossible (reessayable : %s) : %s", exc.retryable, exc)
        raise engine_failed(exc.retryable) from exc

    exercises = _parse(completion.text, request)

    # Zero exercice exploitable n'est pas un succes vide : c'est un echec que le
    # back-office doit voir. Rendre une liste vide laisserait l'enseignant
    # devant un ecran sans explication.
    if not exercises:
        raise generation_unusable()

    notion_code = request.context.notion_code or ""
    return GenerationResponse(
        exercises=exercises,
        notion_code=notion_code,
        model=completion.model,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
    )


async def _build_messages(request: GenerationRequest, retriever: Retriever) -> list[Message]:
    """Assemble la consigne de generation.

    Le registre suit le cycle de l'eleve vise : on ne redige pas un enonce de CE1
    comme un enonce de prepa, meme sur une notion equivalente.
    """
    register = LanguageRegister.for_cycle(request.context.cycle)
    system = build_system_prompt(register, request.context)
    system = f"{system}\n\n---\n\n{task_prompt('generation.md')}"

    if request.source_text:
        # Le texte fourni par l'enseignant prime sur l'index : c'est lui qui
        # sait ce qu'il vient de traiter en classe.
        source = f"## Support fourni\n\n{request.source_text}"
    else:
        extracts = await retriever.retrieve(
            request.context.notion_label or request.context.notion_code or "",
            request.context,
        )
        source = retriever.format_for_prompt(extracts)

    if source:
        system = f"{system}\n\n---\n\n{source}"

    instruction = (
        f"Produis {request.count} exercice(s) de difficulte "
        f"{request.difficulty.value} sur la notion "
        f"{request.context.notion_label or request.context.notion_code}."
    )

    return [
        Message(role=Message.SYSTEM, content=system),
        Message(role=Message.USER, content=instruction),
    ]


def _parse(text: str, request: GenerationRequest) -> list[GeneratedExercise]:
    """Lit la sortie du modele, en jetant ce qui ne tient pas.

    Un exercice invalide est ecarte, pas corrige et pas fatal : sur un lot de
    cinq, perdre le troisieme vaut mieux que perdre les cinq. C'est la difference
    entre un outil utilisable et un outil qui echoue une fois sur trois.
    """
    try:
        payload = extract_json(text)
    except ValueError as exc:
        logger.error("sortie de generation illisible : %s", exc)
        return []

    if not isinstance(payload, list):
        # Certains modeles enveloppent le tableau dans un objet malgre la
        # consigne. On accepte la forme la plus courante plutot que de tout
        # jeter pour un niveau d'imbrication.
        payload = payload.get("exercises", []) if isinstance(payload, dict) else []

    exercises: list[GeneratedExercise] = []
    for index, item in enumerate(payload):
        try:
            exercises.append(GeneratedExercise.model_validate(item))
        except ValidationError as exc:
            logger.warning("exercice %d ecarte : %s", index, exc.error_count())

    # Le modele deborde volontiers la quantite demandee. Le back-office affiche
    # ce qu'il recoit : lui en rendre douze quand l'enseignant en a demande trois
    # transforme un outil en corvee de tri.
    return exercises[: request.count]
