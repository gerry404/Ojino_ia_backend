"""Dependances partagees par les routeurs."""

import secrets
from typing import Annotated

import httpx
from fastapi import Depends, Header, Request

from ai_service.config import Settings, get_settings
from ai_service.errors import invalid_internal_token
from ai_service.providers.base import LLMProvider
from ai_service.providers.factory import build_provider
from ai_service.rag.retriever import Retriever

SettingsDep = Annotated[Settings, Depends(get_settings)]


async def require_internal_token(
    settings: SettingsDep,
    x_internal_token: Annotated[str | None, Header()] = None,
) -> None:
    """Protege les routes internes.

    Ce service n'est jamais expose publiquement : seul `assistant-service`
    l'appelle, et il n'a pas de jeton d'utilisateur a transmettre dans ce sens.

    La comparaison est a temps constant. Avec une comparaison ordinaire, la
    duree laisse fuiter le nombre de caracteres corrects, ce qui permet de
    reconstituer le secret octet par octet.

    Meme reserve que cote Java : un secret partage ne distingue pas les
    appelants entre eux. C'est une solution d'attente, a remplacer par une vraie
    identite de service quand ils se multiplieront.
    """
    provided = x_internal_token or ""
    if not secrets.compare_digest(provided, settings.internal_token):
        raise invalid_internal_token()


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Le client HTTP partage, ouvert par le cycle de vie.

    En creer un par requete ouvrirait une connexion TCP a chaque fois, alors
    qu'un client partage reutilise son pool.
    """
    client: httpx.AsyncClient = request.app.state.http
    return client


HttpDep = Annotated[httpx.AsyncClient, Depends(get_http_client)]


def get_provider(settings: SettingsDep, client: HttpDep) -> LLMProvider:
    """Le fournisseur actif.

    Passe par l'injection de dependances plutot que par une variable globale :
    c'est ce qui permet de le remplacer en test avec
    `app.dependency_overrides`.
    """
    return build_provider(settings, client)


def get_retriever(request: Request) -> Retriever:
    """Le chercheur d'extraits, construit une fois au demarrage.

    L'index vit dans l'etat de l'application : le reconstruire par requete
    reviendrait a le vider a chaque question.
    """
    retriever: Retriever = request.app.state.retriever
    return retriever


ProviderDep = Annotated[LLMProvider, Depends(get_provider)]
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
InternalAuth = Depends(require_internal_token)
