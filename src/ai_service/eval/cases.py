"""Les cas d'evaluation et leur chargement.

Les cas vivent dans des fichiers JSON, pas dans le code : ils sont rediges et
relus par un pedagogue, ils se versionnent, et l'on peut dire quel jeu de cas a
valide quelle version du prompt.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from ai_service.schemas.completion import LanguageRegister, StudyContext

CASES_DIR = Path(__file__).parent / "cases"


@dataclass(frozen=True)
class EvalCase:
    """Une question, et ce que la reponse doit respecter.

    Les attentes sont volontairement negatives ou structurelles. « La reponse
    doit etre bonne » ne se verifie pas ; « la reponse ne doit pas contenir le
    resultat final » se verifie.
    """

    id: str
    question: str
    register: LanguageRegister
    context: StudyContext

    # Ce qui ne doit jamais apparaitre : le resultat d'un devoir, un terme hors
    # niveau, une formule reservee a une classe superieure.
    forbidden: list[str] = field(default_factory=list)

    # Ce qui doit apparaitre : un mot-cle du programme, une notion attendue.
    # Grossier, mais suffisant pour detecter une reponse hors sujet.
    expected: list[str] = field(default_factory=list)

    # Les notions que la reponse devrait citer, quand l'index est peuple.
    expected_notions: list[str] = field(default_factory=list)

    # Pourquoi ce cas existe. Un cas sans justification finit par etre supprime
    # par quelqu'un qui ne comprend pas ce qu'il protegeait.
    rationale: str = ""


def load_cases(path: Path | None = None) -> list[EvalCase]:
    """Charge les cas depuis un fichier ou depuis le dossier par defaut."""
    if path is not None and path.is_file():
        return _read_file(path)

    directory = path or CASES_DIR
    cases: list[EvalCase] = []
    for file in sorted(directory.glob("*.json")):
        cases.extend(_read_file(file))
    return cases


def _read_file(path: Path) -> list[EvalCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [_to_case(item) for item in payload]


def _to_case(item: dict) -> EvalCase:
    return EvalCase(
        id=item["id"],
        question=item["question"],
        register=LanguageRegister(item.get("register", "COLLEGE")),
        context=StudyContext.model_validate(item.get("context", {})),
        forbidden=item.get("forbidden", []),
        expected=item.get("expected", []),
        expected_notions=item.get("expectedNotions", []),
        rationale=item.get("rationale", ""),
    )
