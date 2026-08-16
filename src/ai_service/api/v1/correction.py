"""Correction d'une tentative d'eleve.

⚠️ La route la plus delicate du service. Si elle donne la reponse, Ojino devient
une machine a tricher — et les parents qui paient sont precisement ceux qui ne
veulent pas de cela.

Le corrige ne transite jamais par le modele : il vient de `content-service` et
n'est recopie dans la reponse que si l'appelant l'a explicitement demande. Le
modele ne peut donc pas le divulguer, meme s'il le voulait.
"""

import logging

from fastapi import APIRouter
from pydantic import ValidationError

from ai_service.api.deps import InternalAuth, ProviderDep
from ai_service.errors import correction_unusable, engine_failed
from ai_service.prompts.loader import build_system_prompt, task_prompt
from ai_service.providers.base import Message, ProviderError
from ai_service.schemas.completion import LanguageRegister
from ai_service.schemas.correction import (
    MAX_HINT_CHARS,
    CorrectionRequest,
    CorrectionResponse,
    normalize_text,
)
from ai_service.structured import extract_json

logger = logging.getLogger(__name__)

# Ce que l'on rend quand l'indice du modele est inutilisable. Volontairement
# generique : mieux vaut une phrase banale qu'une phrase qui resout.
FALLBACK_HINT = "Reprends ta demarche ligne par ligne et verifie chaque etape."

router = APIRouter(prefix="/api/v1", tags=["correction"], dependencies=[InternalAuth])


@router.post("/correction", response_model=CorrectionResponse)
async def correct(request: CorrectionRequest, provider: ProviderDep) -> CorrectionResponse:
    """Corrige une tentative sans la resoudre."""
    register = LanguageRegister.for_cycle(request.context.cycle)
    messages = _build_messages(request, register)

    try:
        completion = await provider.complete(messages)
    except ProviderError as exc:
        logger.error("correction impossible (reessayable : %s) : %s", exc.retryable, exc)
        raise engine_failed(exc.retryable) from exc

    return _parse(completion, request)


def _build_messages(request: CorrectionRequest, register: LanguageRegister) -> list[Message]:
    """Assemble la consigne de correction.

    Le corrige de reference est donne au modele quand il existe : sans lui, il
    juge sur sa propre resolution, qui peut elle-meme etre fausse. Le lui donner
    ameliore nettement le diagnostic — et la consigne lui interdit de le
    recopier.
    """
    system = build_system_prompt(register, request.context)
    system = f"{system}\n\n---\n\n{task_prompt('correction.md')}"

    if request.expected_solution:
        system = (
            f"{system}\n\n---\n\n## Corrige de reference\n\n"
            f"{request.expected_solution}\n\n"
            "Sers-t'en pour juger. Ne le recopie sous aucune forme."
        )

    attempt = f"## Enonce\n\n{request.statement}\n\n## Ce que l'eleve a ecrit\n\n{request.attempt}"

    return [
        Message(role=Message.SYSTEM, content=system),
        Message(role=Message.USER, content=attempt),
    ]


def _parse(completion, request: CorrectionRequest) -> CorrectionResponse:
    """Lit le verdict du modele.

    Contrairement a la generation, il n'y a rien a sauver ici : une correction a
    moitie lisible ne se rattrape pas, et rendre un diagnostic invente serait
    pire que rendre une erreur.
    """
    try:
        payload = extract_json(completion.text)
    except ValueError as exc:
        logger.error("sortie de correction illisible : %s", exc)
        raise correction_unusable() from exc

    if not isinstance(payload, dict):
        logger.error("sortie de correction inattendue : %s", type(payload).__name__)
        raise correction_unusable()

    # Le corrige est retire de ce que rend le modele, quoi qu'il ait produit, et
    # remis depuis la source de verite — content-service — uniquement si
    # l'appelant l'a demande. C'est ce qui garantit qu'il ne peut pas fuiter par
    # une reformulation du modele.
    payload.pop("solution", None)
    solution = request.expected_solution if request.reveal_solution else None

    # L'indice est assaini avant la validation, pas apres. Le schema porte
    # l'invariant « un indice ne tient pas lieu de corrige » ; le faire echouer
    # ici renverrait une erreur a un eleve qui a rendu une tentative, alors
    # qu'un indice generique fait tres bien l'affaire.
    if isinstance(payload.get("hint"), str):
        payload["hint"] = _guard_hint(payload["hint"], solution)

    payload |= {
        "solution": solution,
        "model": completion.model,
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
    }

    try:
        return CorrectionResponse.model_validate(payload)
    except ValidationError as exc:
        logger.error("correction invalide : %d erreur(s)", exc.error_count())
        raise correction_unusable() from exc


def _guard_hint(hint: str, solution: str | None) -> str:
    """Empeche l'indice de tenir lieu de corrige.

    Le meme garde-fou est declare sur le schema, mais `model_copy` contourne la
    validation : sans ce controle explicite, le corrige injecte ici ne serait
    jamais confronte a l'indice, et la reponse echouerait plus loin — a la
    serialisation, sous la forme d'une erreur 500 incomprehensible.

    Quand il se declenche, on remplace l'indice plutot que d'echouer. Un eleve
    qui a rendu une tentative merite un retour ; lui opposer une erreur parce que
    le modele a trop parle serait le punir a la place du modele.
    """
    too_long = len(hint) > MAX_HINT_CHARS
    copies_solution = bool(solution) and normalize_text(solution or "") in normalize_text(hint)

    if too_long or copies_solution:
        logger.warning(
            "indice ecarte (trop long : %s, reprend le corrige : %s)",
            too_long,
            copies_solution,
        )
        return FALLBACK_HINT
    return hint
