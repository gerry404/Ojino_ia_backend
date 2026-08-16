"""L'endpoint appele par assistant-service."""

from ai_service.api.deps import get_provider
from ai_service.main import app
from ai_service.providers.base import Completion, Message, ProviderError


class _FailingProvider:
    """Fournisseur qui echoue, pour eprouver la gestion d'erreur."""

    def __init__(self, *, retryable: bool = True) -> None:
        self._retryable = retryable

    @property
    def name(self) -> str:
        return "failing"

    async def complete(self, messages: list[Message]) -> Completion:
        raise ProviderError("surcharge", retryable=self._retryable)

    async def stream(self, messages: list[Message]):
        raise ProviderError("surcharge", retryable=self._retryable)
        yield ""  # pragma: no cover


def test_health_is_public(client):
    """La sonde ne demande pas de jeton, comme celle des services Spring."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "UP"
    # Savoir qu'une instance tourne encore en mode simule est ce qu'on veut voir
    # tout de suite.
    assert response.json()["provider"] == "echo"


def test_completion_requires_the_internal_token(client, question):
    """Sans jeton, aucune inference : ce service n'est jamais public."""
    response = client.post("/api/v1/completion", json=question)

    assert response.status_code == 401
    assert response.json()["code"] == "invalid_internal_token"


def test_a_wrong_token_is_refused(client, question):
    response = client.post(
        "/api/v1/completion", json=question, headers={"X-Internal-Token": "faux"}
    )

    assert response.status_code == 401


def test_completion_answers_and_reports_tokens(client, auth, question):
    """Les jetons ne sont pas optionnels : assistant-service en a besoin pour
    ses quotas."""
    response = client.post("/api/v1/completion", json=question, headers=auth)

    assert response.status_code == 200
    body = response.json()

    assert body["text"]
    assert body["model"] == "echo-v1"
    assert body["inputTokens"] > 0
    assert body["outputTokens"] > 0


def test_the_answered_notion_is_cited(client, auth, question):
    """La notion visee remonte par defaut : c'est elle qui relie l'echange au
    programme."""
    response = client.post("/api/v1/completion", json=question, headers=auth)

    assert response.json()["citedNotions"] == ["LIMITES"]


def test_the_simulated_answer_is_recognisable(client, auth, question):
    """Personne ne doit prendre la sortie du bouchon pour une vraie reponse."""
    response = client.post("/api/v1/completion", json=question, headers=auth)

    assert "[REPONSE SIMULEE]" in response.json()["text"]


def test_an_empty_question_is_refused(client, auth, question):
    question["question"] = ""

    response = client.post("/api/v1/completion", json=question, headers=auth)

    assert response.status_code == 422


def test_an_oversized_question_is_refused_before_the_model(client, auth, question):
    """Refuser avant l'appel, pas apres : sinon on paie ce qu'on refuse."""
    question["question"] = "x" * 20_000

    response = client.post("/api/v1/completion", json=question, headers=auth)

    assert response.status_code == 413
    assert response.json()["code"] == "question_too_long"


def test_a_temporary_engine_failure_is_a_503(client, auth, question):
    app.dependency_overrides[get_provider] = lambda: _FailingProvider(retryable=True)
    try:
        response = client.post("/api/v1/completion", json=question, headers=auth)

        assert response.status_code == 503
        assert response.json()["code"] == "engine_failed"
        # Le detail technique reste dans les journaux.
        assert "surcharge" not in response.text
    finally:
        app.dependency_overrides.clear()


def test_a_permanent_engine_failure_is_a_502(client, auth, question):
    """Distinguer les deux permet a l'appelant de savoir s'il peut reessayer."""
    app.dependency_overrides[get_provider] = lambda: _FailingProvider(retryable=False)
    try:
        response = client.post("/api/v1/completion", json=question, headers=auth)

        assert response.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_a_question_without_context_still_answers(client, auth):
    """Un eleve dont on ne sait rien doit quand meme obtenir une reponse."""
    response = client.post(
        "/api/v1/completion",
        json={"question": "bonjour", "register": "COLLEGE"},
        headers=auth,
    )

    assert response.status_code == 200
    assert response.json()["text"]
