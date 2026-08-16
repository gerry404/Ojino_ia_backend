"""La correction de tentative.

Le test central de tout le service : verifier que le corrige ne sort pas quand
personne ne l'a demande. Si cette regle cede, le produit change de nature.
"""

import json

import pytest

from ai_service.api.deps import get_provider
from ai_service.main import app
from ai_service.providers.base import Completion, Message
from ai_service.schemas.correction import MAX_HINT_CHARS

SOLUTION = "On applique Pythagore : h2 = 32 + 42 = 25, donc h = 5 cm."


class _CannedProvider:
    def __init__(self, text: str) -> None:
        self._text = text

    @property
    def name(self) -> str:
        return "canned"

    async def complete(self, messages: list[Message]) -> Completion:
        # Conserve pour verifier ce qui part reellement au modele.
        self.last_messages = messages
        return Completion(text=self._text, input_tokens=30, output_tokens=15, model="canned-1")

    async def stream(self, messages: list[Message]):  # pragma: no cover
        yield self._text


@pytest.fixture
def canned():
    holder: dict[str, _CannedProvider] = {}

    def install(text: str) -> _CannedProvider:
        provider = _CannedProvider(text)
        holder["provider"] = provider
        app.dependency_overrides[get_provider] = lambda: provider
        return provider

    yield install
    app.dependency_overrides.pop(get_provider, None)


def _verdict(**overrides) -> str:
    body = {
        "verdict": "ALMOST",
        "diagnosis": "Le carre de 4 a ete lu comme 8 a la deuxieme ligne.",
        "hint": "Reverifie ce que vaut 4 au carre.",
        "encouragement": "La demarche etait la bonne.",
    }
    body.update(overrides)
    return json.dumps(body)


def _request(**overrides) -> dict:
    body = {
        "statement": "Un triangle rectangle a des cotes de 3 et 4 cm. Quelle hypotenuse ?",
        "attempt": "h2 = 9 + 8 = 17 donc h = racine de 17",
        "context": {"cycle": "COLLEGE", "levelCode": "4EME"},
    }
    body.update(overrides)
    return body


def test_une_tentative_recoit_un_verdict_et_une_piste(client, auth, canned):
    canned(_verdict())

    response = client.post("/api/v1/correction", json=_request(), headers=auth)

    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] == "ALMOST"
    assert body["hint"]
    assert body["diagnosis"]


def test_le_corrige_ne_sort_pas_par_defaut(client, auth, canned):
    canned(_verdict())

    response = client.post(
        "/api/v1/correction",
        json=_request(expectedSolution=SOLUTION),
        headers=auth,
    )

    # La regle qui prime sur toutes les autres : sans demande explicite, le
    # corrige reste cote serveur.
    assert response.json()["solution"] is None
    assert SOLUTION not in response.text


def test_le_corrige_sort_seulement_sur_demande_explicite(client, auth, canned):
    canned(_verdict())

    response = client.post(
        "/api/v1/correction",
        json=_request(expectedSolution=SOLUTION, revealSolution=True),
        headers=auth,
    )

    assert response.json()["solution"] == SOLUTION


def test_un_corrige_invente_par_le_modele_est_jete(client, auth, canned):
    """Le modele n'a pas la main sur ce champ.

    Meme s'il produit un champ `solution` malgre la consigne, il est retire :
    le corrige ne vient que de content-service.
    """
    canned(_verdict(solution="La reponse est 5 cm."))

    response = client.post("/api/v1/correction", json=_request(), headers=auth)

    assert response.json()["solution"] is None
    assert "5 cm" not in response.text


def test_un_indice_qui_recopie_le_corrige_est_remplace(client, auth, canned):
    """Un modele contourne volontiers la consigne par le champ « indice ».

    On remplace plutot que d'echouer : un eleve qui a rendu une tentative merite
    un retour, et lui opposer une erreur reviendrait a le punir a la place du
    modele.
    """
    canned(_verdict(hint=f"Pour t'aider : {SOLUTION.upper()}"))

    response = client.post(
        "/api/v1/correction",
        json=_request(expectedSolution=SOLUTION, revealSolution=True),
        headers=auth,
    )

    assert response.status_code == 200
    # La comparaison ignore la casse et les espaces : sans cela, une majuscule
    # suffirait a faire passer une reprise litterale pour un texte different.
    assert SOLUTION.upper() not in response.json()["hint"]


def test_un_indice_interminable_est_remplace(client, auth, canned):
    """Au-dela de quelques phrases, ce n'est plus une piste mais une lecon.

    Comparer a la longueur du corrige serait tentant et faux : un corrige de
    cinq mots (« h = 5 cm ») rendrait suspect n'importe quel indice bien redige.
    Le seuil est donc absolu.
    """
    canned(_verdict(hint="Tu peux reprendre ainsi. " * 30))

    response = client.post("/api/v1/correction", json=_request(), headers=auth)

    assert response.status_code == 200
    assert len(response.json()["hint"]) <= MAX_HINT_CHARS


def test_un_indice_plus_long_qu_un_corrige_lapidaire_reste_intact(client, auth, canned):
    """Le cas que l'ancienne regle par longueur relative cassait.

    Un corrige tient parfois en trois mots. L'indice qui l'accompagne sera
    forcement plus long, et il n'y a rien de suspect a cela.
    """
    canned(_verdict(hint="Reverifie ce que vaut 4 au carre avant d'additionner."))

    response = client.post(
        "/api/v1/correction",
        json=_request(expectedSolution="h = 5 cm", revealSolution=True),
        headers=auth,
    )

    assert response.json()["hint"].startswith("Reverifie")


def test_le_corrige_de_reference_est_transmis_au_modele(client, auth, canned):
    provider = canned(_verdict())

    client.post(
        "/api/v1/correction",
        json=_request(expectedSolution=SOLUTION),
        headers=auth,
    )

    # Sans le corrige, le modele juge sur sa propre resolution — qui peut
    # elle-meme etre fausse.
    system = provider.last_messages[0].content
    assert SOLUTION in system
    assert "Ne le recopie" in system


def test_une_tentative_illisible_recoit_UNCLEAR(client, auth, canned):
    canned(
        _verdict(
            verdict="UNCLEAR",
            diagnosis="Il n'y a pas assez d'elements pour juger.",
            hint="Ecris les etapes de ton calcul, meme incompletes.",
        )
    )

    response = client.post("/api/v1/correction", json=_request(attempt="???"), headers=auth)

    # Dire « faux » a un eleve qui n'a rien ecrit d'evaluable est injuste.
    assert response.json()["verdict"] == "UNCLEAR"


def test_une_sortie_illisible_est_signalee(client, auth, canned):
    canned("Je ne peux pas corriger cela.")

    response = client.post("/api/v1/correction", json=_request(), headers=auth)

    assert response.status_code == 422
    assert response.json()["code"] == "correction_unusable"


def test_un_verdict_inconnu_est_refuse(client, auth, canned):
    canned(_verdict(verdict="PEUT_MIEUX_FAIRE"))

    response = client.post("/api/v1/correction", json=_request(), headers=auth)

    # Un verdict hors nomenclature casserait l'affichage cote client.
    assert response.status_code == 422


def test_la_correction_exige_le_jeton_interne(client, canned):
    canned(_verdict())

    response = client.post("/api/v1/correction", json=_request())

    assert response.status_code == 401
