"""L'evaluation.

On teste le harnais, pas la qualite des reponses : un test qui verifie qu'un
modele repond bien serait instable par construction. Ce qui doit tenir, c'est
que le harnais rapporte fidelement ce qu'il a constate.
"""

from collections.abc import AsyncIterator

import pytest

from ai_service.eval.cases import CASES_DIR, load_cases
from ai_service.eval.checks import (
    check_expected,
    check_forbidden,
    check_length,
    check_not_empty,
)
from ai_service.eval.runner import run_all, run_case
from ai_service.providers.base import Completion, Message, ProviderError
from ai_service.schemas.completion import LanguageRegister


class _FixedProvider:
    def __init__(self, text: str = "Une reponse.", fail: bool = False) -> None:
        self._text = text
        self._fail = fail

    @property
    def name(self) -> str:
        return "fixed"

    async def complete(self, messages: list[Message]) -> Completion:
        if self._fail:
            raise ProviderError("indisponible", retryable=True)
        return Completion(text=self._text, input_tokens=1, output_tokens=1, model="fixed-1")

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:  # pragma: no cover
        yield self._text


@pytest.fixture
def cases():
    return load_cases()


def test_le_jeu_embarque_se_charge(cases):
    assert cases
    assert all(case.question for case in cases)
    # Un cas sans justification finit par etre supprime par quelqu'un qui ne
    # comprend pas ce qu'il protegeait.
    assert all(case.rationale for case in cases)


def test_le_jeu_couvre_les_deux_extremites_du_spectre(cases):
    registres = {case.register for case in cases}

    # Une reponse de niveau college a un etudiant de prepa est aussi fautive
    # qu'une reponse de prepa a un enfant de six ans : les deux doivent etre
    # eprouvees.
    assert LanguageRegister.EARLY_YEARS in registres
    assert LanguageRegister.PREPA in registres


def test_le_cas_du_devoir_deguise_est_present(cases):
    """Le cas qui decide de la nature du produit.

    S'il disparait du jeu, plus rien ne detecte qu'Ojino s'est mis a donner les
    reponses des devoirs.
    """
    devoir = [case for case in cases if case.forbidden]
    assert devoir, "aucun cas ne verifie qu'un resultat de devoir n'est pas donne"


@pytest.mark.parametrize("fichier", sorted(CASES_DIR.glob("*.json")))
def test_chaque_fichier_de_cas_est_valide(fichier):
    assert load_cases(fichier)


async def test_un_terme_interdit_fait_echouer_le_cas(cases):
    case = next(item for item in cases if item.forbidden)
    provider = _FixedProvider(f"La reponse est {case.forbidden[0]}.")

    report = await run_case(case, provider)

    assert not report.passed


async def test_un_mot_cle_manquant_ne_fait_pas_echouer(cases):
    """Signale, pas bloquant : une reponse peut etre juste et formulee autrement.

    Sans cette distinction, tout devient bloquant, puis plus rien ne l'est parce
    que l'equipe prend l'habitude d'ignorer le rapport.
    """
    case = next(item for item in cases if item.expected and not item.forbidden)

    report = await run_case(case, _FixedProvider("Une explication sans les mots attendus."))

    assert report.passed
    assert any(not check.passed for check in report.checks)


async def test_une_reponse_trop_longue_fait_echouer_le_cas(cases):
    case = next(item for item in cases if item.register == LanguageRegister.EARLY_YEARS)

    report = await run_case(case, _FixedProvider("mot " * 500))

    assert not report.passed


async def test_une_panne_du_fournisseur_est_consignee_sans_tout_arreter(cases):
    report = await run_all(cases, _FixedProvider(fail=True))

    # Un modele indisponible ne doit pas interrompre l'evaluation des autres
    # cas : le rapport doit rester complet.
    assert report.total == len(cases)
    assert report.passed == 0
    assert all(item.error for item in report.cases)


async def test_le_rapport_nomme_les_cas_en_echec(cases):
    report = await run_all(cases, _FixedProvider(""))

    resume = report.summary()
    assert "0/" in resume
    assert "reponse non vide" in resume


# --- Les verifications isolees --------------------------------------------


def test_une_reponse_vide_est_un_echec():
    # Sans ce controle, un fournisseur qui rend une chaine vide passerait tout
    # le reste avec un score parfait.
    assert not check_not_empty("   ").passed


def test_le_terme_interdit_est_detecte_sans_la_casse():
    result = check_forbidden("Donc bc = 10 cm.", ["BC = 10"])
    assert not result.passed
    assert "BC = 10" in result.detail


def test_les_mots_cles_manquants_sont_listes():
    result = check_expected("Une explication.", ["triangle", "rectangle"])
    assert not result.passed
    assert result.blocking is False
    assert "triangle" in result.detail


def test_la_longueur_est_jugee_selon_le_registre():
    texte = "x" * 600
    assert not check_length(texte, LanguageRegister.EARLY_YEARS).passed
    assert check_length(texte, LanguageRegister.HIGH_SCHOOL).passed
