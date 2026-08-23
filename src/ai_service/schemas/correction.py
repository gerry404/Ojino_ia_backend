"""Le contrat de correction.

⚠️ La route la plus delicate du service. Un eleve qui envoie son devoir attend
la reponse ; le produit doit lui rendre autre chose. Si la correction donne la
solution, Ojino devient une machine a tricher — et les parents qui paient
l'abonnement sont precisement ceux qui ne veulent pas de cela.

D'ou la forme de la sortie : un diagnostic, une piste, et le corrige seulement
si l'appelant le demande explicitement.
"""

from enum import StrEnum

from pydantic import Field, model_validator

from ai_service.schemas.completion import OjinoModel, StudyContext

# Un indice est une phrase ou deux. Au-dela, c'est une lecon — et souvent une
# resolution deguisee.
MAX_HINT_CHARS = 400


class Verdict(StrEnum):
    """Le jugement porte sur une tentative."""

    CORRECT = "CORRECT"

    # La demarche tient, l'execution a devie : une erreur de calcul, un signe
    # oublie. C'est le cas le plus frequent et le plus encourageant a nommer.
    ALMOST = "ALMOST"

    INCORRECT = "INCORRECT"

    # La tentative ne permet pas de juger : trop courte, illisible, hors sujet.
    # Distinct d'INCORRECT a dessein — dire « faux » a un eleve qui n'a rien
    # ecrit d'evaluable est injuste et faux.
    UNCLEAR = "UNCLEAR"


class CorrectionRequest(OjinoModel):
    """Une tentative soumise a correction."""

    statement: str = Field(min_length=1, max_length=8000)
    attempt: str = Field(min_length=1, max_length=8000)

    # Le corrige de reference, quand l'exercice vient de content-service. Il
    # ameliore nettement la justesse du diagnostic : sans lui, le modele juge
    # sur sa propre resolution, qui peut elle-meme etre fausse.
    expected_solution: str | None = Field(default=None, max_length=8000)

    context: StudyContext = Field(default_factory=StudyContext)

    # ⚠️ Faux par defaut, et ce defaut compte : c'est l'appelant qui doit
    # reclamer le corrige, jamais le service qui le propose. Cote Java,
    # assistant-service ne le passera a vrai qu'apres une tentative reelle.
    reveal_solution: bool = False


class CorrectionResponse(OjinoModel):
    """Le retour fait a l'eleve.

    L'ordre des champs est celui de la lecture : ou il en est, ce qui a devie,
    quoi faire ensuite.
    """

    verdict: Verdict

    # Ce qui a devie, formule sans jugement sur l'eleve. « Le signe a saute a la
    # deuxieme ligne », pas « tu n'as pas compris les signes ».
    diagnosis: str

    # La piste : ce qui remet en marche sans resoudre a la place. C'est le champ
    # qui porte toute la valeur pedagogique du service.
    hint: str

    # Present uniquement si `revealSolution` etait vrai. Absent par defaut : un
    # champ toujours rempli finit toujours par etre affiche.
    solution: str | None = None

    encouragement: str | None = None
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0

    @model_validator(mode="after")
    def _hint_is_not_the_solution(self) -> CorrectionResponse:
        """Garde-fou : la piste ne doit pas tenir lieu de corrige.

        Un modele contourne volontiers la consigne en glissant la resolution
        complete dans le champ « indice ». Deux controles :

          - l'indice ne reprend pas le corrige mot pour mot ;
          - un indice depasse rarement quelques phrases — au-dela, ce n'est plus
            une piste mais une lecon, et souvent une resolution deguisee.

        Comparer la longueur de l'indice a celle du corrige serait tentant et
        faux : un corrige de cinq mots (« h = 5 cm ») rendrait suspect n'importe
        quel indice correctement redige.

        ⚠️ Grossier a dessein, et donc facile a contourner : un modele qui
        paraphrase passe au travers. La vraie verification demanderait un second
        modele. Le dire evite qu'on prenne ce controle pour ce qu'il n'est pas.
        """
        if len(self.hint) > MAX_HINT_CHARS:
            raise ValueError(
                f"un indice de plus de {MAX_HINT_CHARS} caracteres n'est plus un indice"
            )

        if self.solution and normalize_text(self.solution) in normalize_text(self.hint):
            raise ValueError("l'indice reprend le corrige mot pour mot")

        return self


def normalize_text(text: str) -> str:
    """Reduit les differences de forme avant comparaison.

    Sans cela, une majuscule ou un espace double suffirait a faire passer une
    reprise litterale pour un texte different.
    """
    return " ".join(text.lower().split())
