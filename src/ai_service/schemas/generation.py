"""Le contrat de generation d'exercices.

Ces modeles reprennent exactement `ExerciseUpsertRequest` cote Java. Ils doivent
le suivre : la sortie de ce service est destinee a etre reversee dans
`content-service`, et un champ qui ne correspond pas se solde par un rejet a la
validation Jakarta — sans message utile, puisque c'est une machine qui appelle.
"""

from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from ai_service.schemas.completion import OjinoModel, StudyContext


class Difficulty(StrEnum):
    """Le niveau d'un exercice, relatif a la notion qu'il travaille.

    Trois paliers, comme cote Java. Au-dela, personne ne sait plus ou placer la
    limite et le classement devient arbitraire.
    """

    EASY = "EASY"
    MEDIUM = "MEDIUM"
    HARD = "HARD"


class GenerationRequest(OjinoModel):
    """Ce qu'un enseignant demande depuis le back-office.

    La generation est un outil d'auteur, pas un service eleve : c'est une
    personne qui relira et publiera. D'ou le nombre volontairement modeste et
    l'etat brouillon impose en sortie.
    """

    context: StudyContext
    count: int = Field(default=3, ge=1, le=10)
    difficulty: Difficulty = Difficulty.MEDIUM

    # Le texte de reference, quand l'enseignant en fournit un. Sans lui, on
    # s'appuie sur les extraits retrouves dans le programme.
    source_text: str | None = Field(default=None, max_length=20000)

    @model_validator(mode="after")
    def _require_a_notion(self) -> Self:
        """Un exercice sans notion n'est rattachable a rien.

        `content-service` indexe les exercices par notion : en produire un sans
        code de notion revient a fabriquer un orphelin que personne ne
        retrouvera.
        """
        if not self.context.notion_code:
            raise ValueError("notionCode est obligatoire pour generer un exercice")
        return self


class GeneratedExercise(OjinoModel):
    """Un exercice produit, au format attendu par le back-office.

    Le corrige est obligatoire : un exercice sans corrige ne permet ni a l'eleve
    de se verifier, ni a l'assistant d'expliquer l'erreur. C'est la meme regle
    que cote Java, et ce n'est pas une coincidence — c'est le meme contrat.
    """

    code: str = Field(min_length=1, max_length=64)
    statement: str = Field(min_length=1)
    solution: str = Field(min_length=1)
    difficulty: Difficulty
    estimated_minutes: int = Field(ge=1, le=240)


class GenerationResponse(OjinoModel):
    """Le lot produit, toujours en brouillon.

    ⚠️ `status` vaut invariablement DRAFT et n'est pas parametrable. Un exercice
    genere n'a pas ete relu ; le publier directement mettrait devant un eleve un
    enonce que personne n'a verifie. Rendre cet etat configurable serait la
    premiere marche vers exactement cela.
    """

    exercises: list[GeneratedExercise]
    status: str = "DRAFT"
    notion_code: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
