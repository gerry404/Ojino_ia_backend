"""Le contrat avec assistant-service.

Ces schemas refletent exactement les records Java `AiRequest`, `AiReply` et
`StudyContext`. Les modifier d'un cote sans l'autre casse la liaison en silence.

Point de vigilance : Java serialise en camelCase, Python nomme en snake_case.
L'alias est donc obligatoire. Sans lui, chaque champ arriverait a `None` sans la
moindre erreur — exactement le piege rencontre cote Java avec une cle JSON
`snake_case` liee a un champ `camelCase`.
"""

from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class OjinoModel(BaseModel):
    """Base commune : camelCase sur le fil, snake_case dans le code."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="ignore",
    )


class LanguageRegister(StrEnum):
    """Le registre attendu, derive du cycle scolaire cote Java.

    C'est la contrainte la plus dure du produit : la meme notion expliquee a un
    enfant de grande section et a un etudiant de prepa n'a rien a voir.
    """

    EARLY_YEARS = "EARLY_YEARS"
    COLLEGE = "COLLEGE"
    HIGH_SCHOOL = "HIGH_SCHOOL"
    PREPA = "PREPA"
    UNIVERSITY = "UNIVERSITY"

    @property
    def max_reply_chars(self) -> int:
        """Longueur maximale attendue d'une reponse.

        Une reponse de deux mille caracteres a un enfant de six ans est un echec
        meme si chaque mot est juste : il ne la lira pas.

        Les valeurs suivent celles de `LanguageRegister` cote Java.
        """
        return {
            LanguageRegister.EARLY_YEARS: 400,
            LanguageRegister.COLLEGE: 800,
            LanguageRegister.HIGH_SCHOOL: 1500,
            LanguageRegister.PREPA: 2000,
            LanguageRegister.UNIVERSITY: 2000,
        }[self]

    @classmethod
    def for_cycle(cls, cycle: str | None) -> LanguageRegister:
        """Le registre correspondant a un cycle scolaire.

        Cote eleve, `assistant-service` envoie deja le registre. Cette
        correspondance sert aux routes d'auteur, ou l'on ne dispose que du cycle
        du contexte.

        Un cycle inconnu retombe sur COLLEGE plutot que d'echouer : mieux vaut un
        registre approximatif qu'un outil qui refuse de fonctionner parce qu'un
        code a change cote referentiel.
        """
        try:
            return cls(cycle)
        except ValueError:
            return cls.COLLEGE


class Turn(OjinoModel):
    """Un tour de conversation deja tronque a la fenetre utile."""

    role: str
    content: str

    # ClassVar est obligatoire : sans lui, Pydantic prendrait ces constantes
    # pour des champs du modele et les serialiserait dans chaque tour.
    USER: ClassVar[str] = "user"
    ASSISTANT: ClassVar[str] = "assistant"


class StudyContext(OjinoModel):
    """Ce que l'on sait de l'eleve au moment ou il pose sa question.

    C'est ce qui distingue un assistant scolaire d'un agent generique : la
    reponse s'appuie sur son niveau, ce qu'il maitrise deja, et le programme de
    sa classe.
    """

    system_code: str | None = None
    level_code: str | None = None
    level_label: str | None = None
    cycle: str | None = None
    track_code: str | None = None

    subjects: list[str] = Field(default_factory=list)
    struggling_notions: list[str] = Field(default_factory=list)

    notion_code: str | None = None
    notion_label: str | None = None
    notion_summary: str | None = None
    prerequisites: list[str] = Field(default_factory=list)

    # Faux quand content-service n'a pas repondu cote Java. La reponse sera
    # moins ancree, et la tracabilite doit pouvoir l'expliquer.
    content_available: bool = False


class CompletionRequest(OjinoModel):
    """Reflet de `AiRequest`.

    Le champ s'appelle `language_register` en Python mais `register` sur le fil :
    `register` est deja une methode heritee de la metaclasse de Pydantic, et
    l'utiliser comme nom de champ produirait un conflit silencieux. L'alias
    explicite preserve le contrat cote Java.
    """

    history: list[Turn] = Field(default_factory=list)
    question: str = Field(min_length=1)
    language_register: LanguageRegister = Field(default=LanguageRegister.COLLEGE, alias="register")
    context: StudyContext = Field(default_factory=StudyContext)


class CompletionResponse(OjinoModel):
    """Reflet de `AiReply`.

    Les jetons ne sont pas optionnels : `assistant-service` en a besoin pour ses
    quotas. Sans eux, il ne peut ni limiter, ni facturer, ni comprendre une
    facture.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str
    cited_notions: list[str] = Field(default_factory=list)
