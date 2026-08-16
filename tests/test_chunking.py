"""Le decoupage.

La grande majorite des echecs de RAG vient d'ici, pas du modele. Ces tests
fixent les proprietes dont depend la qualite des extraits.
"""

from ai_service.rag.chunking import CHARS_PER_TOKEN, chunk_document, split_text
from ai_service.rag.models import Chunk


def test_a_short_text_stays_whole():
    """Decouper ce qui tient deja ne ferait que perdre du contexte."""
    text = "Une limite, c'est la valeur vers laquelle tend une fonction."

    assert split_text(text) == [text]


def test_an_empty_text_gives_nothing():
    assert split_text("") == []
    assert split_text("   \n\n  ") == []


def test_a_long_text_is_split():
    text = "Une phrase de contenu pedagogique. " * 200

    chunks = split_text(text, chunk_tokens=100)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 * CHARS_PER_TOKEN for chunk in chunks)


def test_nothing_is_lost():
    """Le contenu doit se retrouver dans les fragments.

    Un decoupage qui perd du texte produit un RAG qui ne trouvera jamais ce qui
    a disparu — et personne ne s'en apercevra.
    """
    text = " ".join(f"mot{i}" for i in range(500))

    chunks = split_text(text, chunk_tokens=50)
    reassembled = " ".join(chunks)

    for marker in ("mot0", "mot250", "mot499"):
        assert marker in reassembled


def test_chunks_overlap():
    """Le recouvrement evite qu'une idee coupee en deux devienne illisible dans
    les deux morceaux."""
    text = " ".join(f"mot{i}" for i in range(400))

    chunks = split_text(text, chunk_tokens=50, overlap_ratio=0.2)

    assert len(chunks) > 2
    # La fin d'un fragment doit reapparaitre au debut du suivant.
    tail_words = set(chunks[0].split()[-5:])
    head_words = set(chunks[1].split()[:10])
    assert tail_words & head_words


def test_paragraphs_are_preferred_cut_points():
    """Couper au milieu d'une phrase produit deux fragments dont aucun ne veut
    rien dire."""
    text = "\n\n".join([f"Paragraphe numero {i} avec du contenu." * 8 for i in range(6)])

    chunks = split_text(text, chunk_tokens=60)

    assert len(chunks) > 1
    # Aucun fragment ne doit commencer par un fragment de mot.
    assert all(chunk == chunk.strip() for chunk in chunks)


def test_a_word_longer_than_the_limit_is_still_handled():
    """Cas limite : plus aucun separateur ou couper."""
    chunks = split_text("x" * 3000, chunk_tokens=50)

    assert len(chunks) > 1
    assert all(len(chunk) <= 50 * CHARS_PER_TOKEN for chunk in chunks)


def test_metadata_is_propagated_to_every_chunk():
    """Sans les metadonnees, un fragment retrouve est inexploitable : on ne sait
    ni de quel niveau ni de quelle notion il vient."""
    base = Chunk(
        id="CM-FR:LIMITES",
        text="",
        system_code="CM-FR",
        level_code="TLE",
        cycle="HIGH_SCHOOL",
        notion_code="LIMITES",
        chapter_code="ANALYSE",
    )

    chunks = chunk_document("Du contenu. " * 300, base=base, chunk_tokens=50)

    assert len(chunks) > 1
    assert all(chunk.level_code == "TLE" for chunk in chunks)
    assert all(chunk.notion_code == "LIMITES" for chunk in chunks)
    # Les identifiants restent uniques, sinon l'index ecraserait les fragments.
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_positions_are_ordered():
    base = Chunk(
        id="doc", text="", system_code="CM-FR", level_code="TLE", cycle="HIGH_SCHOOL"
    )

    chunks = chunk_document("Contenu. " * 300, base=base, chunk_tokens=50)

    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
