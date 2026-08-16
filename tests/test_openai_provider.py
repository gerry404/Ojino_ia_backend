"""Le fournisseur compatible OpenAI.

Teste contre un transport simule : aucune requete ne sort, aucune cle n'est
necessaire, et les cas d'erreur sont reproductibles — ce qu'un vrai appel ne
permettrait pas.
"""

import json

import httpx
import pytest

from ai_service.providers.base import Message, ProviderError
from ai_service.providers.openai_compatible import OpenAICompatibleProvider

MESSAGES = [Message(role=Message.USER, content="c'est quoi une limite ?")]


def _provider(handler: httpx.MockTransport) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        api_key="cle-de-test",
        model="gpt-4o-mini",
        base_url="https://exemple.test/v1",
        client=httpx.AsyncClient(transport=handler),
    )


def _ok_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "gpt-4o-mini-2024",
            "choices": [
                {"message": {"content": "Une limite, c'est..."}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
        },
    )


async def test_it_reads_the_answer_and_the_real_token_counts():
    """Les jetons du fournisseur font foi : notre estimation ne sert qu'avant
    l'appel."""
    provider = _provider(httpx.MockTransport(_ok_response))

    completion = await provider.complete(MESSAGES)

    assert completion.text == "Une limite, c'est..."
    assert completion.input_tokens == 120
    assert completion.output_tokens == 45
    assert completion.model == "gpt-4o-mini-2024"


async def test_it_sends_the_expected_payload():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        captured["auth"] = request.headers.get("Authorization")
        return _ok_response(request)

    await _provider(httpx.MockTransport(handler)).complete(MESSAGES)

    assert captured["model"] == "gpt-4o-mini"
    assert captured["stream"] is False
    assert captured["messages"][0]["content"] == "c'est quoi une limite ?"
    assert captured["auth"] == "Bearer cle-de-test"


@pytest.mark.parametrize("status", [429, 500, 502, 503])
async def test_a_transient_status_is_retryable(status):
    """Une surcharge passagere doit pouvoir etre rejouee."""
    provider = _provider(httpx.MockTransport(lambda r: httpx.Response(status)))

    with pytest.raises(ProviderError) as exc:
        await provider.complete(MESSAGES)

    assert exc.value.retryable is True


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_a_definitive_status_is_not_retryable(status):
    """Rejouer une requete refusee sur le fond ne fait que repayer le meme
    echec."""
    provider = _provider(httpx.MockTransport(lambda r: httpx.Response(status)))

    with pytest.raises(ProviderError) as exc:
        await provider.complete(MESSAGES)

    assert exc.value.retryable is False


async def test_the_error_body_never_reaches_the_caller():
    """Le corps d'erreur peut contenir des indices de configuration, voire une
    partie de la cle."""
    provider = _provider(
        httpx.MockTransport(
            lambda r: httpx.Response(401, json={"error": {"message": "cle sk-abc invalide"}})
        )
    )

    with pytest.raises(ProviderError) as exc:
        await provider.complete(MESSAGES)

    assert "sk-abc" not in str(exc.value)


async def test_a_malformed_answer_is_not_retryable():
    """La rejouer donnerait exactement la meme chose."""
    provider = _provider(
        httpx.MockTransport(lambda r: httpx.Response(200, json={"inattendu": True}))
    )

    with pytest.raises(ProviderError) as exc:
        await provider.complete(MESSAGES)

    assert exc.value.retryable is False


async def test_a_timeout_is_retryable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("trop long", request=request)

    with pytest.raises(ProviderError) as exc:
        await _provider(httpx.MockTransport(handler)).complete(MESSAGES)

    assert exc.value.retryable is True


async def test_it_streams_the_deltas():
    body = (
        'data: {"choices":[{"delta":{"content":"Une "}}]}\n'
        'data: {"choices":[{"delta":{"content":"limite"}}]}\n'
        "data: [DONE]\n"
    )
    provider = _provider(
        httpx.MockTransport(lambda r: httpx.Response(200, text=body))
    )

    chunks = [chunk async for chunk in provider.stream(MESSAGES)]

    assert chunks == ["Une ", "limite"]


async def test_a_malformed_stream_line_does_not_break_the_flow():
    """Une ligne illisible au milieu d'un flux ne doit pas tout interrompre."""
    body = (
        'data: {"choices":[{"delta":{"content":"debut "}}]}\n'
        "data: ceci-n-est-pas-du-json\n"
        'data: {"choices":[{"delta":{"content":"fin"}}]}\n'
        "data: [DONE]\n"
    )
    provider = _provider(httpx.MockTransport(lambda r: httpx.Response(200, text=body)))

    chunks = [chunk async for chunk in provider.stream(MESSAGES)]

    assert chunks == ["debut ", "fin"]
