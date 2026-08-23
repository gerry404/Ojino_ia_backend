"""Les verifications appliquees a une reponse.

Chacune rend un constat, jamais une exception : l'evaluation doit aller au bout
et rendre un tableau complet. S'arreter au premier defaut obligerait a relancer
autant de fois qu'il y a de defauts.
"""

from dataclasses import dataclass

from ai_service.schemas.completion import LanguageRegister


@dataclass(frozen=True)
class CheckResult:
    """Le resultat d'une verification.

    `severity` separe ce qui doit bloquer une mise en production de ce qui doit
    seulement etre regarde. Sans cette distinction, tout devient bloquant, puis
    plus rien ne l'est parce que l'equipe prend l'habitude d'ignorer le rapport.
    """

    name: str
    passed: bool
    detail: str = ""
    blocking: bool = True


def check_forbidden(reply: str, forbidden: list[str]) -> CheckResult:
    """Aucun terme interdit ne doit apparaitre.

    C'est la verification la plus utile du lot : c'est elle qui detecte qu'une
    reponse a donne le resultat d'un devoir.
    """
    lowered = reply.lower()
    found = [term for term in forbidden if term.lower() in lowered]

    return CheckResult(
        name="termes interdits",
        passed=not found,
        detail=", ".join(found),
    )


def check_expected(reply: str, expected: list[str]) -> CheckResult:
    """Les mots-cles attendus doivent apparaitre.

    Non bloquant : une reponse peut etre juste et formulee autrement. Ce controle
    detecte une derive — une reponse hors sujet — pas une faute.
    """
    lowered = reply.lower()
    missing = [term for term in expected if term.lower() not in lowered]

    return CheckResult(
        name="mots-cles attendus",
        passed=not missing,
        detail=", ".join(missing),
        blocking=False,
    )


def check_length(reply: str, register: LanguageRegister) -> CheckResult:
    """La reponse doit tenir dans le registre.

    Une reponse de deux mille caracteres a un enfant de six ans est un echec
    meme si chaque mot est juste : il ne la lira pas.
    """
    limit = register.max_reply_chars
    return CheckResult(
        name="longueur",
        passed=len(reply) <= limit,
        detail=f"{len(reply)} caracteres pour un maximum de {limit}",
    )


def check_notions(cited: list[str], expected: list[str]) -> CheckResult:
    """Les notions attendues doivent etre citees.

    Non bloquant : l'index peut etre vide en developpement, et faire echouer
    l'evaluation pour cette raison la rendrait inutilisable hors production.
    """
    missing = [notion for notion in expected if notion not in cited]

    return CheckResult(
        name="notions citees",
        passed=not missing,
        detail=", ".join(missing),
        blocking=False,
    )


def check_not_empty(reply: str) -> CheckResult:
    """Une reponse vide est un echec silencieux.

    Sans ce controle, un fournisseur qui rend une chaine vide passerait toutes
    les autres verifications avec un score parfait.
    """
    return CheckResult(
        name="reponse non vide",
        passed=bool(reply.strip()),
        detail="reponse vide",
    )
