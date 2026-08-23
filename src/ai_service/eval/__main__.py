"""Lance l'evaluation en ligne de commande.

    uv run python -m ai_service.eval

Le code de sortie est celui qu'attend une integration continue : non nul des
qu'un controle bloquant echoue. Un rapport que rien ne fait echouer finit par
n'etre lu par personne.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import httpx

from ai_service.config import get_settings
from ai_service.eval.cases import load_cases
from ai_service.eval.runner import run_all
from ai_service.providers.factory import build_provider
from ai_service.rag.factory import build_retriever

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Evalue les reponses du service.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="fichier ou dossier de cas (defaut : le jeu embarque)",
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="evalue sans recherche de contexte, pour isoler l'apport du RAG",
    )
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if not cases:
        print("Aucun cas a evaluer.", file=sys.stderr)
        return 1

    settings = get_settings()

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(settings.request_timeout_seconds, connect=5.0)
    ) as client:
        provider = build_provider(settings, client)
        retriever = None if args.no_rag else build_retriever(settings, client)

        # Sans accent ni tiret cadratin : la console Windows n'est pas en UTF-8
        # par defaut, et un rapport illisible n'est pas lu.
        print(f"Fournisseur : {provider.name} - {len(cases)} cas\n")

        if provider.name == "echo":
            print(
                "Attention : le fournisseur simule fabrique ses reponses. "
                "Un jeu qui passe ici ne dit rien de la qualite reelle.\n"
            )

        report = await run_all(cases, provider, retriever)

    print(report.summary())
    return 0 if not report.failures else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
