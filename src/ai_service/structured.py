"""Extraction de JSON depuis une reponse de modele.

Le point qui casse le plus souvent en production. Un modele a qui l'on demande
du JSON rend, selon les jours :

    ```json
    {"a": 1}
    ```

    Voici les exercices demandes : {"a": 1}

    {"a": 1}

`json.loads` sur la sortie brute echoue dans deux cas sur trois. Ce module fait
le menage avant de tenter la lecture.

⚠️ Ce n'est pas une garantie. Un modele peut rendre un JSON valide mais
incomplet, ou inventer des champs. C'est pourquoi la sortie est ensuite validee
par Pydantic : la lecture ici, la verification la-bas.
"""

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Une cloture de bloc de code, avec ou sans etiquette de langage.
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Lit le premier objet ou tableau JSON present dans la reponse.

    Leve `ValueError` si rien n'est lisible — l'appelant decidera s'il reessaie
    ou s'il abandonne. Rendre `None` obligerait chaque appelant a distinguer
    « absent » de « vide », et quelqu'un finirait par oublier.
    """
    cleaned = _FENCE.sub("", text.strip())

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Deuxieme chance : isoler ce qui ressemble a du JSON dans du texte libre.
    # Les modeles bavards encadrent volontiers leur reponse d'une phrase.
    snippet = _first_balanced(cleaned)
    if snippet is None:
        logger.error("aucun JSON lisible dans une reponse de %d caracteres", len(text))
        raise ValueError("la reponse ne contient pas de JSON exploitable")

    try:
        return json.loads(snippet)
    except json.JSONDecodeError as exc:
        logger.error("JSON malforme apres extraction : %s", exc)
        raise ValueError("la reponse contient un JSON malforme") from exc


def _first_balanced(text: str) -> str | None:
    """Le premier objet ou tableau equilibre du texte.

    Compter les accolades suffit ici et evite une dependance a un parseur
    tolerant. Seule subtilite : ignorer ce qui est entre guillemets, sans quoi
    une accolade dans un enonce fausserait le compte.
    """
    start = _first_index(text)
    if start is None:
        return None

    opening = text[start]
    closing = "}" if opening == "{" else "]"

    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]

        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    return None


def _first_index(text: str) -> int | None:
    candidates = [index for index in (text.find("{"), text.find("[")) if index != -1]
    return min(candidates) if candidates else None
