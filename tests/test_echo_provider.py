"""Le fournisseur bouchonne.

On ne teste pas son texte — c'est un bouchon. On teste les deux proprietes dont
le reste du service depend : etre reconnaissable, et consommer des jetons
plausibles.
"""

from ai_service.providers.base import Message
from ai_service.providers.echo import EchoProvider


async def test_it_consumes_plausible_tokens():
    """Sans jetons credibles, les quotas d'assistant-service seraient
    intestables."""
    provider = EchoProvider()

    completion = await provider.complete(
        [
            Message(role=Message.SYSTEM, content="consigne " * 50),
            Message(role=Message.USER, content="comment calculer une limite ?"),
        ]
    )

    assert completion.input_tokens > 0
    assert completion.output_tokens > 0
    assert completion.total_tokens == completion.input_tokens + completion.output_tokens


async def test_a_longer_question_costs_more():
    provider = EchoProvider()

    short = await provider.complete([Message(role=Message.USER, content="a")])
    long = await provider.complete([Message(role=Message.USER, content="a" * 4000)])

    assert long.input_tokens > short.input_tokens


async def test_it_is_recognisable():
    provider = EchoProvider()

    completion = await provider.complete([Message(role=Message.USER, content="salut")])

    assert completion.text.startswith("[REPONSE SIMULEE]")
    assert completion.model == "echo-v1"


async def test_it_streams_in_pieces():
    """Le flux doit arriver morceau par morceau, pas d'un bloc."""
    provider = EchoProvider()

    chunks = [
        chunk async for chunk in provider.stream([Message(role=Message.USER, content="salut")])
    ]

    assert len(chunks) > 3
    assert "".join(chunks).startswith("[REPONSE SIMULEE]")


async def test_it_survives_an_empty_conversation():
    """Aucun message utilisateur : ne doit pas lever."""
    provider = EchoProvider()

    completion = await provider.complete([])

    assert completion.text
