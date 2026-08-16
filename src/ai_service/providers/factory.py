"""Selection du fournisseur.

Par configuration explicite, jamais par detection automatique : le choix du
modele qui repond aux eleves ne doit pas etre devine.
"""

import logging

import httpx

from ai_service.config import Settings
from ai_service.errors import missing_api_key, unknown_provider
from ai_service.providers.base import LLMProvider
from ai_service.providers.echo import EchoProvider
from ai_service.providers.openai_compatible import OpenAICompatibleProvider

logger = logging.getLogger(__name__)


def build_provider(settings: Settings, client: httpx.AsyncClient | None = None) -> LLMProvider:
    """Construit le fournisseur nomme dans la configuration.

    Un nom inconnu leve plutot que de retomber silencieusement sur `echo` :
    demarrer en production avec un modele simule serait pire que ne pas demarrer
    du tout.

    @param client le client HTTP partage, ouvert par le cycle de vie. Le passer
        plutot que d'en creer un evite d'ouvrir une connexion par requete.
    """
    match settings.llm_provider:
        case "echo":
            logger.warning(
                "Fournisseur 'echo' actif : les reponses sont fabriquees, "
                "aucun modele n'est appele."
            )
            return EchoProvider()

        case "openai" | "openai-compatible":
            if not settings.llm_api_key:
                raise missing_api_key(settings.llm_provider)
            if client is None:
                raise RuntimeError(
                    "le client HTTP partage est obligatoire pour ce fournisseur"
                )

            return OpenAICompatibleProvider(
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                base_url=settings.llm_base_url,
                client=client,
                temperature=settings.llm_temperature,
            )

        case _:
            raise unknown_provider(settings.llm_provider)
