"""Fixtures partagees."""

import os

import pytest
from fastapi.testclient import TestClient

# Doit etre pose avant tout import du paquet : la configuration est lue a
# l'import, et un jeton manquant ferait echouer la collecte des tests.
os.environ.setdefault("INTERNAL_TOKEN", "jeton-de-test-suffisamment-long")

from ai_service.config import get_settings  # noqa: E402
from ai_service.main import app  # noqa: E402

TOKEN = os.environ["INTERNAL_TOKEN"]


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """Vide le cache de configuration entre les tests.

    Sans cela, un test qui surcharge une variable d'environnement
    contaminerait les suivants.
    """
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def client():
    """Client de test avec le cycle de vie reellement execute.

    Le gestionnaire de contexte est obligatoire : sans lui, `TestClient`
    n'appelle pas `lifespan`, et `app.state.http` n'existe jamais. Les tests
    echouent alors sur un AttributeError qui n'a rien a voir avec ce qu'ils
    verifient.
    """
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth() -> dict[str, str]:
    """En-tetes d'un appelant interne legitime."""
    return {"X-Internal-Token": TOKEN}


@pytest.fixture
def question() -> dict:
    """Une requete complete, au format exact envoye par assistant-service."""
    return {
        "history": [],
        "question": "comment calculer une limite ?",
        "register": "HIGH_SCHOOL",
        "context": {
            "systemCode": "CM-FR",
            "levelCode": "TLE",
            "levelLabel": "Terminale",
            "cycle": "HIGH_SCHOOL",
            "trackCode": "D",
            "subjects": ["MATH"],
            "strugglingNotions": ["FONCTIONS"],
            "notionCode": "LIMITES",
            "notionLabel": "Les limites",
            "notionSummary": "La valeur vers laquelle tend une fonction.",
            "prerequisites": ["FONCTIONS"],
            "contentAvailable": True,
        },
    }
