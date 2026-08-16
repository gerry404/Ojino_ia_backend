"""Decoupage du contenu.

C'est ici que se joue l'essentiel : la grande majorite des echecs de RAG vient
de l'ingestion et du decoupage, pas du modele. Si l'assistant repond mal,
regarder d'abord ce qu'on lui a donne a lire.

Le decoupage est recursif : on coupe d'abord aux frontieres les plus naturelles
— paragraphes, puis phrases, puis mots — et on ne descend au niveau suivant que
si le morceau reste trop gros. Couper au milieu d'une phrase produit deux
fragments dont aucun ne veut rien dire.
"""

import re
from dataclasses import replace

from ai_service.rag.models import Chunk

# Environ quatre caracteres par jeton en francais.
CHARS_PER_TOKEN = 4

# 400 a 512 jetons est le point de depart qui fonctionne pour la plupart des
# contenus rediges.
DEFAULT_CHUNK_TOKENS = 450

# Le recouvrement evite qu'une idee coupee en deux devienne illisible dans les
# deux morceaux. Quinze pour cent est le compromis courant.
DEFAULT_OVERLAP_RATIO = 0.15

# Les separateurs, du plus naturel au plus brutal.
SEPARATORS = ["\n\n", "\n", ". ", " "]


def split_text(
    text: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> list[str]:
    """Decoupe un texte en fragments qui se chevauchent."""
    normalized = _normalize(text)
    if not normalized:
        return []

    max_chars = chunk_tokens * CHARS_PER_TOKEN
    if len(normalized) <= max_chars:
        return [normalized]

    overlap_chars = int(max_chars * overlap_ratio)
    pieces = _split_recursive(normalized, max_chars, SEPARATORS)

    return _merge_with_overlap(pieces, max_chars, overlap_chars)


def chunk_document(
    text: str,
    *,
    base: Chunk,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
) -> list[Chunk]:
    """Decoupe un document et propage ses metadonnees a chaque fragment.

    Sans cette propagation, un fragment retrouve serait inexploitable : on ne
    saurait ni de quel niveau ni de quelle notion il provient.
    """
    return [
        replace(base, id=f"{base.id}#{index}", text=piece, position=index)
        for index, piece in enumerate(split_text(text, chunk_tokens))
    ]


# ----------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Reduit les espaces sans toucher aux sauts de paragraphe.

    Les doubles sauts de ligne portent la structure du document : les ecraser
    priverait le decoupage de son meilleur point de coupe.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_recursive(text: str, max_chars: int, separators: list[str]) -> list[str]:
    """Coupe au separateur le plus naturel qui suffise."""
    if len(text) <= max_chars:
        return [text]

    if not separators:
        # Plus aucun separateur : on tranche brutalement. C'est le dernier
        # recours, pour un mot unique plus long que la limite.
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    separator, *rest = separators
    parts = text.split(separator)

    pieces: list[str] = []
    for part in parts:
        if not part.strip():
            continue
        pieces.extend(_split_recursive(part.strip(), max_chars, rest))

    return pieces


def _merge_with_overlap(
    pieces: list[str], max_chars: int, overlap_chars: int
) -> list[str]:
    """Regroupe les morceaux jusqu'a la taille visee, avec recouvrement.

    Le decoupage recursif produit souvent des morceaux bien plus petits que la
    limite ; les laisser tels quels donnerait des fragments sans contexte.
    """
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece

        if len(candidate) <= max_chars:
            current = candidate
            continue

        if not current:
            chunks.append(piece)
            continue

        chunks.append(current)

        # Le recouvrement n'est repris que s'il laisse la place au morceau
        # suivant. Sans cette verification, un morceau deja proche de la limite
        # produirait un fragment plus gros que la limite elle-meme.
        overlap = _tail(current, overlap_chars)
        current = (
            f"{overlap} {piece}".strip()
            if overlap and len(overlap) + 1 + len(piece) <= max_chars
            else piece
        )

    if current:
        chunks.append(current)

    return chunks


def _tail(text: str, size: int) -> str:
    """Les derniers caracteres, coupes a une frontiere de mot."""
    if size <= 0 or len(text) <= size:
        return ""

    tail = text[-size:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail
