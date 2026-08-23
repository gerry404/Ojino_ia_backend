"""La generation d'exercices.

L'enjeu n'est pas la qualite pedagogique — elle ne se teste pas ici — mais la
robustesse : un modele rend rarement le JSON exactement demande, et l'outil doit
rester utilisable quand il devie.
"""

import json

import pytest

from ai_service.api.deps import get_provider
from ai_service.main import app
from ai_service.providers.base import Completion, Message
from ai_service.structured import extract_json


class _CannedProvider:
    """Un fournisseur qui rend un texte decide par le test."""

    def __init__(self, text: str) -> None:
        self._text = text

    @property
    def name(self) -> str:
        return "canned"

    async def complete(self, messages: list[Message]) -> Completion:
        return Completion(
            text=self._text,
            input_tokens=10,
            output_tokens=20,
            model="canned-1",
        )

    async def stream(self, messages: list[Message]):  # pragma: no cover
        yield self._text


@pytest.fixture
def canned():
    def install(text: str) -> None:
        app.dependency_overrides[get_provider] = lambda: _CannedProvider(text)

    yield install
    app.dependency_overrides.pop(get_provider, None)


def _exercise(code: str = "PYTHAGORE_01") -> dict:
    return {
        "code": code,
        "statement": "Un triangle rectangle a des cotes de 3 et 4 cm. Quelle hypotenuse ?",
        "solution": "D'apres le theoreme de Pythagore, h2 = 9 + 16 = 25, donc h = 5 cm.",
        "difficulty": "EASY",
        "estimatedMinutes": 5,
    }


def _request(**overrides) -> dict:
    body = {
        "count": 2,
        "difficulty": "MEDIUM",
        "context": {
            "systemCode": "CM-FR",
            "levelCode": "4EME",
            "cycle": "COLLEGE",
            "notionCode": "PYTHAGORE",
            "notionLabel": "Le theoreme de Pythagore",
            "subjects": ["MATH"],
        },
    }
    body.update(overrides)
    return body


def test_un_lot_valide_est_rendu(client, auth, canned):
    canned(json.dumps([_exercise("A_01"), _exercise("A_02")]))

    response = client.post("/api/v1/generation/exercises", json=_request(), headers=auth)

    assert response.status_code == 200
    body = response.json()
    assert len(body["exercises"]) == 2
    assert body["notionCode"] == "PYTHAGORE"
    # Le contrat Java est en camelCase : un snake_case ici serait rejete par la
    # validation Jakarta a la reprise.
    assert body["exercises"][0]["estimatedMinutes"] == 5


def test_le_lot_est_toujours_rendu_en_brouillon(client, auth, canned):
    canned(json.dumps([_exercise()]))

    response = client.post("/api/v1/generation/exercises", json=_request(), headers=auth)

    # Non parametrable a dessein : un exercice genere n'a ete relu par personne.
    assert response.json()["status"] == "DRAFT"


def test_un_exercice_invalide_est_ecarte_sans_perdre_les_autres(client, auth, canned):
    invalide = _exercise("B_01")
    del invalide["solution"]
    canned(json.dumps([invalide, _exercise("B_02")]))

    response = client.post("/api/v1/generation/exercises", json=_request(), headers=auth)

    # Sur un lot de deux, perdre le premier vaut mieux que perdre les deux.
    assert response.status_code == 200
    assert [item["code"] for item in response.json()["exercises"]] == ["B_02"]


def test_le_lot_est_ramene_a_la_quantite_demandee(client, auth, canned):
    canned(json.dumps([_exercise(f"C_{index}") for index in range(8)]))

    response = client.post("/api/v1/generation/exercises", json=_request(count=2), headers=auth)

    # Le modele deborde volontiers : en rendre huit quand l'enseignant en
    # demande deux transforme l'outil en corvee de tri.
    assert len(response.json()["exercises"]) == 2


def test_une_sortie_illisible_est_signalee_au_lieu_d_etre_vide(client, auth, canned):
    canned("Je ne peux pas produire d'exercices sur ce sujet.")

    response = client.post("/api/v1/generation/exercises", json=_request(), headers=auth)

    # Une liste vide avec un 200 laisserait l'enseignant devant un ecran sans
    # explication.
    assert response.status_code == 422
    assert response.json()["code"] == "generation_unusable"


def test_generer_sans_notion_est_refuse(client, auth, canned):
    canned(json.dumps([_exercise()]))
    body = _request()
    del body["context"]["notionCode"]

    response = client.post("/api/v1/generation/exercises", json=body, headers=auth)

    # content-service indexe par notion : un exercice sans notion est un
    # orphelin que personne ne retrouvera.
    assert response.status_code == 422


def test_la_generation_exige_le_jeton_interne(client, canned):
    canned(json.dumps([_exercise()]))

    response = client.post("/api/v1/generation/exercises", json=_request())

    assert response.status_code == 401


# --- L'extraction de JSON -------------------------------------------------


def test_le_json_nu_est_lu():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_le_json_dans_un_bloc_de_code_est_lu():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json("```\n[1, 2]\n```") == [1, 2]


def test_le_json_precede_de_bavardage_est_lu():
    text = 'Voici les exercices demandes :\n[{"code": "X"}]\nJ\'espere que cela convient.'
    assert extract_json(text) == [{"code": "X"}]


def test_une_accolade_dans_un_enonce_ne_fausse_pas_la_lecture():
    """Le comptage doit ignorer ce qui est entre guillemets.

    Un enonce de maths contient tres bien « l'ensemble {1, 2} » : sans cette
    precaution, le compteur se fermerait trop tot et le JSON serait tronque.
    """
    text = '[{"statement": "Soit E = {1 ; 2}, calculer.", "code": "E_01"}]'
    assert extract_json(text)[0]["code"] == "E_01"


def test_une_reponse_sans_json_leve_une_erreur():
    with pytest.raises(ValueError):
        extract_json("Desole, je ne peux pas.")


def test_un_json_tronque_leve_une_erreur():
    with pytest.raises(ValueError):
        extract_json('{"a": 1, "b":')
