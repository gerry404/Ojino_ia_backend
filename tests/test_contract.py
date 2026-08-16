"""Le contrat avec assistant-service.

Ces tests sont les plus importants du service : une divergence de schema casse
la liaison entre deux services, en silence et en production.
"""

from ai_service.schemas.completion import CompletionRequest, CompletionResponse


def test_the_request_reads_camel_case_from_java(question):
    """Java serialise en camelCase, Python nomme en snake_case.

    Sans les alias, chaque champ arriverait a None sans la moindre erreur.
    """
    request = CompletionRequest.model_validate(question)

    assert request.context.system_code == "CM-FR"
    assert request.context.level_code == "TLE"
    assert request.context.content_available is True
    assert request.context.struggling_notions == ["FONCTIONS"]


def test_the_response_writes_camel_case_for_java():
    """Le retour doit etre lisible par les records Java."""
    response = CompletionResponse(
        text="...", input_tokens=10, output_tokens=20, model="echo-v1"
    )
    payload = response.model_dump(by_alias=True)

    assert "inputTokens" in payload
    assert "outputTokens" in payload
    assert "citedNotions" in payload
    # Le nom Python ne doit jamais partir sur le fil.
    assert "input_tokens" not in payload


def test_a_missing_context_does_not_break_anything():
    """Un contexte absent est un etat normal, pas une erreur.

    assistant-service peut ne rien savoir de l'eleve si content-service n'a pas
    repondu : la reponse sera plus vague, elle ne doit pas echouer.
    """
    request = CompletionRequest.model_validate({"question": "bonjour"})

    assert request.context.subjects == []
    assert request.context.content_available is False


def test_unknown_fields_are_ignored():
    """Un champ ajoute cote Java ne doit pas casser ce service.

    C'est ce qui permet de faire evoluer les deux cotes independamment.
    """
    request = CompletionRequest.model_validate(
        {"question": "bonjour", "champInconnu": "valeur"}
    )
    assert request.question == "bonjour"


def test_the_register_alias_survives_the_rename():
    """Le champ s'appelle `language_register` en Python, `register` sur le fil.

    Si l'alias disparaissait, chaque requete retomberait sur le registre par
    defaut — et un enfant de maternelle recevrait le registre du college, sans
    la moindre erreur visible.
    """
    request = CompletionRequest.model_validate(
        {"question": "bonjour", "register": "EARLY_YEARS"}
    )

    assert request.language_register.value == "EARLY_YEARS"


def test_a_turn_carries_only_its_two_fields():
    """Les constantes de role ne doivent pas devenir des champs du modele."""
    from ai_service.schemas.completion import Turn

    payload = Turn(role="user", content="salut").model_dump()

    assert set(payload) == {"role", "content"}
