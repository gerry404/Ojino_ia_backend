"""Selection du fournisseur.

Par configuration explicite, jamais par detection automatique : le choix du
modele qui repond aux eleves ne doit pas etre devine.
"""

import logging

from ai_service.config import Settings
from ai_service.errors import unknown_provider
from ai_service.providers.base import LLMProvider
from ai_service.providers.echo import EchoProvider

logger = logging.getLogger(__name__)


def build_provider(settings: Settings) -> LLMProvider:
    """Construit le fournisseur nomme dans la configuration.

    Un nom inconnu leve plutot que de retomber silencieusement sur `echo` :
    demarrer en production avec un modele simule serait pire que ne pas
    demarrer du tout.
    """
    match settings.llm_provider:
        case "echo":
            logger.warning(
                "Fournisseur 'echo' actif : les reponses sont fabriquees, "
                "aucun modele n'est appele."
            )
            return EchoProvider()

        # A implementer a l'etape 4 de la formation.
        # case "openai":
        #     return OpenAIProvider(settings.llm_api_key, settings.llm_model)

        case _:
            raise unknown_provider(settings.llm_provider)
