"""Le flux SSE.

Ce qui est verifie ici n'est pas « le modele repond » mais « le client peut
faire confiance au flux » : une fin explicite, une erreur signalee, et le
registre respecte morceau par morceau.
"""

from collections.abc import AsyncIterator

import pytest

from ai_service.api.deps import get_provider
from ai_service.main import app
from ai_service.providers.base import Message, ProviderError
from ai_service.safety.output import enforce_length, has_leaked_the_system_prompt
from ai_service.schemas.completion import LanguageRegister


class _StubProvider:
    """Un fournisseur qui debite ce qu'on lui donne, ou echoue a la demande."""

    def __init__(self, pieces: list[str], fail_after: int | None = None) -> None:
        self._pieces = pieces
        self._fail_after = fail_after

    @property
    def name(self) -> str:
        return "stub"

    async def complete(self, messages: list[Message]):  # pragma: no cover
        raise NotImplementedError

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        for index, piece in enumerate(self._pieces):
            if self._fail_after is not None and index == self._fail_after:
                raise ProviderError("le fournisseur a lache", retryable=True)
            yield piece


@pytest.fixture
def stub_stream():
    """Remplace le fournisseur le temps d'un test.

    Le nettoyage est indispensable : `app` est un singleton de module, et une
    surcharge oubliee contaminerait tous les tests suivants.
    """
    installed: list[_StubProvider] = []

    def install(pieces: list[str], fail_after: int | None = None) -> _StubProvider:
        provider = _StubProvider(pieces, fail_after)
        app.dependency_overrides[get_provider] = lambda: provider
        installed.append(provider)
        return provider

    yield install
    app.dependency_overrides.pop(get_provider, None)


def _payload(**overrides):
    body = {"question": "Explique le theoreme de Pythagore", "register": "COLLEGE"}
    body.update(overrides)
    return body


def test_le_flux_se_termine_par_un_marqueur_explicite(client, auth, stub_stream):
    stub_stream(["Le ", "theoreme ", "dit que..."])

    response = client.post("/api/v1/completion/stream", json=_payload(), headers=auth)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    # Sans ce marqueur, le client ne distingue pas « termine » de « connexion
    # perdue » et laisse l'interface en chargement.
    assert "data: [DONE]" in response.text


def test_le_flux_annonce_les_jetons_avant_de_finir(client, auth, stub_stream):
    stub_stream(["abcd", "efgh"])

    response = client.post("/api/v1/completion/stream", json=_payload(), headers=auth)

    # assistant-service decompte le quota sur cette valeur : sans elle, un eleve
    # pourrait diffuser a l'infini sans jamais etre debite.
    assert "event: done" in response.text
    assert "outputTokens" in response.text


def test_le_flux_signale_une_panne_au_lieu_de_se_taire(client, auth, stub_stream):
    stub_stream(["debut ", "milieu"], fail_after=1)

    response = client.post("/api/v1/completion/stream", json=_payload(), headers=auth)

    assert "event: error" in response.text
    assert "engine_failed" in response.text
    # Le detail technique reste dans les journaux.
    assert "le fournisseur a lache" not in response.text


def test_le_flux_respecte_la_limite_du_registre(client, auth, stub_stream):
    limit = LanguageRegister.EARLY_YEARS.max_reply_chars
    stub_stream(["x" * 100 for _ in range(50)])

    response = client.post(
        "/api/v1/completion/stream",
        json=_payload(register="EARLY_YEARS"),
        headers=auth,
    )

    emitted = sum(
        len(line[len('data: {"delta": "') : -len('"}')])
        for line in response.text.splitlines()
        if line.startswith('data: {"delta"')
    )
    assert emitted <= limit


def test_le_flux_refuse_une_question_trop_longue(client, auth, stub_stream):
    stub_stream(["peu importe"])

    response = client.post(
        "/api/v1/completion/stream",
        json=_payload(question="a" * 9000),
        headers=auth,
    )

    # Meme statut que la route non diffusee : la taille est verifiee avant
    # d'ouvrir le flux, sinon le client recevrait un 200 suivi d'une erreur —
    # bien plus penible a traiter cote mobile.
    assert response.status_code == 413


def test_le_flux_exige_le_jeton_interne(client, stub_stream):
    stub_stream(["peu importe"])

    response = client.post("/api/v1/completion/stream", json=_payload())

    assert response.status_code == 401


# --- Le controle de sortie ------------------------------------------------


def test_une_reponse_courte_passe_telle_quelle():
    reply = "Un carre a quatre cotes."
    assert enforce_length(reply, LanguageRegister.EARLY_YEARS) == reply


def test_une_reponse_trop_longue_est_coupee_a_une_fin_de_phrase():
    limit = LanguageRegister.EARLY_YEARS.max_reply_chars
    reply = "Phrase courte. " * 200

    result = enforce_length(reply, LanguageRegister.EARLY_YEARS)

    assert len(result) <= limit
    # Une reponse tranchee au milieu d'un mot deroute plus qu'une reponse breve.
    assert result.endswith(".")


def test_la_coupe_ne_sacrifie_pas_la_moitie_de_la_reponse():
    """Une ponctuation trop precoce ne doit pas amputer la reponse.

    Si la seule fin de phrase se trouve au tout debut, couper la reviendrait a
    rendre trois mots : mieux vaut garder le texte tronque.
    """
    limit = LanguageRegister.PREPA.max_reply_chars
    reply = "Bref. " + "a" * (limit * 2)

    result = enforce_length(reply, LanguageRegister.PREPA)

    assert len(result) > limit // 2


def test_une_recitation_de_la_consigne_est_detectee():
    assert has_leaked_the_system_prompt("Tu es l'assistant scolaire Ojino...")
    assert not has_leaked_the_system_prompt("Le theoreme de Pythagore dit que...")
