# syntax=docker/dockerfile:1

# Image de ai-service.
#
# Deux etapes : on installe les dependances avec uv, on n'embarque ensuite que
# l'environnement virtuel et le paquet. Ni uv, ni cache, ni outils de
# developpement dans l'image finale.
#
# Ce service n'est jamais expose publiquement : il n'a pas de resource server,
# il se protege par un jeton interne partage avec assistant-service, son unique
# appelant.

FROM python:3.14-slim AS build

# uv est distribue comme un binaire unique : on le prend dans son image
# officielle plutot que de l'installer avec pip.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# UV_COMPILE_BYTECODE precompile les .pyc a l'installation : le premier appel
# ne paie plus la compilation.
# UV_LINK_MODE=copy evite les avertissements de lien dur entre le cache monte
# et le systeme de fichiers de l'image.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Les dependances d'abord, sans le projet : cette couche ne change que lorsque
# uv.lock bouge.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# README.md est declare comme readme dans pyproject.toml : sans lui, hatchling
# refuse de construire le paquet.
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

FROM python:3.14-slim AS runtime

RUN groupadd --system ojino && useradd --system --gid ojino ojino

# Meme WORKDIR que l'etape de build : l'environnement virtuel contient des
# chemins absolus, le deplacer le casserait.
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/src ./src

# Place le venv en tete du PATH : plus besoin d'uv ni de l'activer.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER ojino

EXPOSE 8091

# python plutot que wget : l'image slim n'embarque aucun client HTTP.
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8091/health')"

ENTRYPOINT ["uvicorn", "ai_service.main:app", "--host", "0.0.0.0", "--port", "8091"]
