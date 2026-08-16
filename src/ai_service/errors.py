"""Erreurs metier, au meme format que les services Spring."""

from fastapi import Request
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """Erreur portant un code stable.

    Le `code` est destine aux appelants : ils le testent, ils ne lisent jamais
    le message. Meme contrat que `ApiException` cote Java.
    """

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def invalid_internal_token() -> ApiError:
    return ApiError(401, "invalid_internal_token", "Jeton interne invalide.")


def question_too_long(length: int, maximum: int) -> ApiError:
    return ApiError(
        413,
        "question_too_long",
        f"Question de {length} caracteres, maximum {maximum}.",
    )


def unknown_provider(name: str) -> ApiError:
    return ApiError(500, "unknown_provider", f"Fournisseur inconnu : {name}")


def missing_api_key(provider: str) -> ApiError:
    """Le fournisseur demande une cle qui n'est pas configuree.

    Leve au demarrage plutot qu'a la premiere question : le probleme se voit
    tout de suite, au lieu de n'apparaitre qu'au premier eleve.
    """
    return ApiError(
        500,
        "missing_api_key",
        f"Le fournisseur '{provider}' demande LLM_API_KEY.",
    )


def engine_failed(retryable: bool) -> ApiError:
    """Echec d'inference.

    Le detail technique reste dans les journaux : le renvoyer documenterait le
    serveur pour un attaquant, et l'appelant n'en ferait rien.
    """
    return ApiError(
        503 if retryable else 502,
        "engine_failed",
        "Le modele n'a pas pu repondre.",
    )


def generation_unusable() -> ApiError:
    """Le modele a repondu, mais rien d'exploitable n'en est sorti.

    Distinct de `engine_failed` a dessein : le moteur a fonctionne, c'est la
    sortie qui ne tient pas. L'un se reessaie tel quel, l'autre demande de
    revoir la consigne ou le support fourni.
    """
    return ApiError(
        422,
        "generation_unusable",
        "Aucun exercice exploitable n'a pu etre produit.",
    )


def correction_unusable() -> ApiError:
    """La correction rendue n'est pas exploitable.

    Rien a sauver ici, contrairement a la generation : une correction a moitie
    lisible ne se rattrape pas, et rendre un diagnostic invente a un eleve serait
    pire que rendre une erreur.
    """
    return ApiError(
        422,
        "correction_unusable",
        "La correction n'a pas pu etre etablie.",
    )


async def handle_api_error(request: Request, exc: Exception) -> JSONResponse:
    """Traduit une ApiError en reponse HTTP."""
    assert isinstance(exc, ApiError)
    return JSONResponse(
        status_code=exc.status,
        content={"code": exc.code, "detail": exc.message},
    )
