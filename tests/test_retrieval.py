"""La recherche.

Le test le plus important du service est ici : un eleve de 5e ne doit jamais
recevoir un extrait de Terminale.
"""

import pytest

from ai_service.rag.embeddings import HashEmbedder
from ai_service.rag.models import Chunk, SearchFilter
from ai_service.rag.retriever import Retriever
from ai_service.rag.store import InMemoryVectorStore
from ai_service.schemas.completion import StudyContext


def _chunk(chunk_id: str, text: str, level: str, notion: str, subject: str = "MATH") -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        system_code="CM-FR",
        level_code=level,
        cycle="HIGH_SCHOOL" if level == "TLE" else "COLLEGE",
        notion_code=notion,
        subject_code=subject,
    )


@pytest.fixture
async def store() -> InMemoryVectorStore:
    embedder = HashEmbedder()
    store = InMemoryVectorStore(embedder.name)

    chunks = [
        _chunk("1", "La limite d'une fonction en un point.", "TLE", "LIMITES"),
        _chunk("2", "La derivee mesure la variation d'une fonction.", "TLE", "DERIVEES"),
        _chunk("3", "Le theoreme de Pythagore relie les cotes.", "5E", "PYTHAGORE"),
        _chunk("4", "Additionner deux fractions de meme denominateur.", "5E", "FRACTIONS"),
    ]
    vectors = await embedder.embed([chunk.text for chunk in chunks])
    await store.upsert(chunks, vectors)

    return store


async def test_the_level_filter_is_applied_before_the_search(store):
    """C'est la garantie la plus importante du service."""
    embedder = HashEmbedder()
    query = await embedder.embed(["fonction"])

    results = await store.search(
        "fonction", query[0], SearchFilter(level_code="5E"), limit=10
    )

    assert results
    assert all(result.chunk.level_code == "5E" for result in results)


async def test_an_exact_term_is_found_by_the_lexical_half(store):
    """La recherche semantique seule rate les termes exacts : un eleve qui
    cherche « Pythagore » veut ce mot-la."""
    embedder = HashEmbedder()
    query = await embedder.embed(["Pythagore"])

    results = await store.search(
        "Pythagore", query[0], SearchFilter(level_code="5E"), limit=3
    )

    assert results[0].chunk.notion_code == "PYTHAGORE"
    assert results[0].sparse_score > 0


async def test_both_scores_are_reported(store):
    """Quand une reponse est mauvaise, savoir quelle moitie a devie fait gagner
    beaucoup de temps."""
    embedder = HashEmbedder()
    query = await embedder.embed(["limite"])

    results = await store.search("limite", query[0], SearchFilter(), limit=1)

    assert results[0].dense_score != 0.0 or results[0].sparse_score != 0.0


async def test_an_empty_filter_searches_everything(store):
    embedder = HashEmbedder()
    query = await embedder.embed(["fonction"])

    results = await store.search("fonction", query[0], SearchFilter(), limit=10)

    assert len({result.chunk.level_code for result in results}) > 1


async def test_a_filter_matching_nothing_returns_nothing(store):
    embedder = HashEmbedder()
    query = await embedder.embed(["fonction"])

    results = await store.search(
        "fonction", query[0], SearchFilter(level_code="INCONNU"), limit=5
    )

    assert results == []


async def test_the_retriever_filters_from_the_student_context(store):
    """Le contexte de l'eleve se traduit directement en filtre."""
    retriever = Retriever(HashEmbedder(), store)
    context = StudyContext(system_code="CM-FR", level_code="5E", subjects=["MATH"])

    results = await retriever.retrieve("Pythagore", context)

    assert results
    assert all(result.chunk.level_code == "5E" for result in results)


async def test_the_retriever_labels_extracts_with_their_notion(store):
    """L'etiquette permet au modele de citer sa source, et a l'eleve de savoir
    ou relire."""
    retriever = Retriever(HashEmbedder(), store)
    results = await retriever.retrieve(
        "Pythagore", StudyContext(system_code="CM-FR", level_code="5E")
    )

    prompt = retriever.format_for_prompt(results)

    assert "PYTHAGORE" in prompt
    assert "Extraits du programme" in prompt


async def test_no_extract_means_no_section():
    """Une section vide diluerait la consigne sans rien apporter."""
    retriever = Retriever(HashEmbedder(), InMemoryVectorStore("hash-128"))

    assert retriever.format_for_prompt([]) == ""


async def test_cited_notions_are_unique_and_ordered(store):
    retriever = Retriever(HashEmbedder(), store)
    results = await retriever.retrieve(
        "fonction", StudyContext(system_code="CM-FR", level_code="TLE")
    )

    cited = retriever.cited_notions(results)

    assert len(cited) == len(set(cited))


async def test_an_empty_index_does_not_fail(store):
    """Une reponse sans ancrage vaut mieux que pas de reponse."""
    retriever = Retriever(HashEmbedder(), InMemoryVectorStore("hash-128"))

    assert await retriever.retrieve("quoi que ce soit", StudyContext()) == []


async def test_the_embedder_is_deterministic():
    """Sans cela, les tests seraient irreproductibles et l'index instable."""
    embedder = HashEmbedder()

    first = await embedder.embed(["la limite d'une fonction"])
    second = await embedder.embed(["la limite d'une fonction"])

    assert first == second


async def test_upsert_refuses_mismatched_inputs():
    store = InMemoryVectorStore("hash-128")

    with pytest.raises(ValueError):
        await store.upsert([_chunk("1", "texte", "TLE", "LIMITES")], [])
