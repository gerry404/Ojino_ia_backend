"""Le registre de langage.

C'est la contrainte la plus dure du produit : si la reponse pour la maternelle
ressemble a celle de la prepa, le prompt systeme ne passe pas — et le bug est
silencieux.
"""

import pytest

from ai_service.prompts.loader import build_system_prompt, register_prompt
from ai_service.schemas.completion import LanguageRegister, StudyContext


@pytest.mark.parametrize("register", list(LanguageRegister))
def test_every_register_has_a_usable_prompt(register):
    """Un registre sans gabarit produirait une reponse sans consigne."""
    prompt = register_prompt(register)

    assert len(prompt) > 80
    assert "\n" in prompt


def test_the_registers_really_differ():
    """Deux registres doivent produire deux consignes distinctes.

    Sans cela, l'adaptation a l'age n'existe que sur le papier.
    """
    prompts = {r: register_prompt(r) for r in LanguageRegister}

    assert len(set(prompts.values())) == len(LanguageRegister)


def test_early_years_forbids_jargon_explicitly():
    prompt = register_prompt(LanguageRegister.EARLY_YEARS).lower()

    assert "aucun terme technique" in prompt


def test_reply_length_grows_with_the_register():
    """Une reponse de deux mille caracteres a un enfant de six ans est un echec
    meme si chaque mot est juste : il ne la lira pas."""
    assert (
        LanguageRegister.EARLY_YEARS.max_reply_chars
        < LanguageRegister.COLLEGE.max_reply_chars
        < LanguageRegister.HIGH_SCHOOL.max_reply_chars
        < LanguageRegister.PREPA.max_reply_chars
    )


def test_the_system_prompt_carries_the_context():
    context = StudyContext.model_validate(
        {
            "levelLabel": "Terminale",
            "trackCode": "D",
            "notionLabel": "Les limites",
            "prerequisites": ["FONCTIONS"],
            "strugglingNotions": ["SUITES"],
            "contentAvailable": True,
        }
    )

    prompt = build_system_prompt(LanguageRegister.HIGH_SCHOOL, context)

    assert "Terminale" in prompt
    assert "Les limites" in prompt
    assert "FONCTIONS" in prompt
    assert "SUITES" in prompt


def test_a_missing_programme_is_signalled_to_the_model():
    """Quand content-service n'a pas repondu, le modele doit le savoir.

    Sinon il citerait des references precises qu'il aurait inventees.
    """
    context = StudyContext(content_available=False)

    prompt = build_system_prompt(LanguageRegister.COLLEGE, context)

    assert "n'a pas pu etre consulte" in prompt


def test_an_empty_context_adds_no_empty_section():
    """Une section vide dilue la consigne sans rien apporter."""
    prompt = build_system_prompt(LanguageRegister.COLLEGE, StudyContext(content_available=True))

    assert "Situation de l'eleve" not in prompt
