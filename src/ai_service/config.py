"""Configuration du service, lue depuis l'environnement."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Les reglages du service.

    Lus une fois au demarrage. Le service refuse de demarrer sur une
    configuration dangereuse plutot que de tourner avec un secret manquant :
    le probleme se voit tout de suite, au lieu de n'apparaitre qu'au premier
    appel non authentifie.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Identite -----------------------------------------------------------
    service_name: str = "ojino-ia"
    port: int = 8091

    # --- Securite -----------------------------------------------------------
    # Protege les routes internes. Seul assistant-service appelle ce service :
    # il n'est jamais expose publiquement.
    internal_token: str = Field(min_length=16)

    # --- Modele -------------------------------------------------------------
    # "echo" fabrique une reponse au lieu d'en generer une. C'est le defaut, et
    # c'est ce qui permet d'eprouver tout le parcours sans compte ni facture.
    llm_provider: str = "echo"
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    # Toute API « chat completions » convient : OpenAI, Mistral, Groq, ou un
    # modele auto-heberge derriere vLLM. Changer de fournisseur devient une
    # variable d'environnement.
    llm_base_url: str = "https://api.openai.com/v1"
    # Basse par defaut : on explique un programme scolaire, la justesse prime
    # sur la variete.
    llm_temperature: float = 0.3

    # --- Recherche de contexte (RAG) ----------------------------------------
    # "hash" projette les mots par hachage : deterministe, gratuit, et suffisant
    # pour eprouver toute la chaine. Passer a "openai" quand le contenu reel est
    # indexe.
    #
    # ⚠️ Changer d'embedder oblige a tout reindexer : les vecteurs de deux
    # modeles differents ne sont pas comparables.
    embedding_provider: str = "hash"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 128

    # --- Limites ------------------------------------------------------------
    # Garde-fou de saisie, pas un quota : les quotas appartiennent a
    # assistant-service et ne doivent jamais etre dupliques ici.
    max_input_chars: int = 8000
    request_timeout_seconds: float = 30.0

    # --- Services consultes -------------------------------------------------
    content_service_url: str = "http://localhost:8083"


@lru_cache
def get_settings() -> Settings:
    """Instance unique, mise en cache.

    Le cache est essentiel : sans lui, chaque requete relirait le fichier
    d'environnement, et les tests ne pourraient pas surcharger proprement.
    """
    return Settings()  # type: ignore[call-arg]
