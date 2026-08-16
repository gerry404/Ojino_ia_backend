"""La route d'indexation.

Elle est exploitee par l'exploitation, pas par un eleve. Ce qui compte : qu'elle
n'echoue pas quand content-service est en panne — un index partiel vaut mieux
qu'aucun index — et qu'elle expose l'embedder utilise.
"""

import httpx
import pytest

from ai_service.api.deps import get_http_client
from ai_service.main import app


@pytest.fixture
def content_service():
    """Remplace content-service par un double.

    `httpx.MockTransport` intercepte au niveau du transport : le code du service
    n'est pas modifie, et le client reste un vrai `AsyncClient`.
    """
    routes: dict[str, list] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        for path, body in routes.items():
            if request.url.path.endswith(path):
                return httpx.Response(200, json=body)
        return httpx.Response(404, json={"detail": "inconnu"})

    def install(**paths) -> None:
        routes.update(paths)
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app.dependency_overrides[get_http_client] = lambda: client

    yield install
    app.dependency_overrides.pop(get_http_client, None)


def test_l_etat_de_l_index_expose_l_embedder(client, auth):
    response = client.get("/api/v1/index", headers=auth)

    assert response.status_code == 200
    # Constater qu'une instance tourne encore sur l'embedder de developpement
    # est exactement ce qu'on veut voir tout de suite.
    assert response.json()["embedder"] == "hash-128"


def test_l_indexation_parcourt_le_programme(client, auth, content_service):
    content_service(
        **{
            "/chapters": [{"code": "CH1", "cycle": "COLLEGE", "anchorCode": "MATH"}],
            "/notions": [{"code": "PYTHAGORE", "summary": "Dans un triangle rectangle..."}],
            "/resources": [
                {
                    "code": "COURS_01",
                    "type": "LESSON",
                    "body": "Le carre de l'hypotenuse est egal a la somme des carres.",
                }
            ],
        }
    )

    response = client.post(
        "/api/v1/index",
        json={"systemCode": "CM-FR", "levelCode": "4EME"},
        headers=auth,
    )

    assert response.status_code == 200
    # Le resume de la notion et le support : deux fragments distincts.
    assert response.json()["indexed"] == 2


def test_un_content_service_en_panne_n_echoue_pas(client, auth, content_service):
    content_service()  # tout repond 404

    response = client.post(
        "/api/v1/index",
        json={"systemCode": "CM-FR", "levelCode": "4EME"},
        headers=auth,
    )

    # Un index partiel — ici vide — vaut mieux qu'une erreur : l'exploitation
    # relancera, le service continue de repondre entre-temps.
    assert response.status_code == 200
    assert response.json()["indexed"] == 0


def test_l_indexation_exige_le_jeton_interne(client):
    response = client.post("/api/v1/index", json={"systemCode": "CM-FR", "levelCode": "4EME"})

    assert response.status_code == 401
