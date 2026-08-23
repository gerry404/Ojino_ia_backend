"""Chargement et assemblage des consignes.

Les gabarits vivent dans des fichiers `.md` et non dans le code, pour trois
raisons :
  - ce sont des textes, relus et corriges par un pedagogue, pas par un
    developpeur ;
  - ils se versionnent : on peut dire quelle reponse a ete produite avec quelle
    version ;
  - ils se testent separement de la logique.
"""

from functools import lru_cache
from pathlib import Path

from ai_service.schemas.completion import LanguageRegister, StudyContext

PROMPTS_DIR = Path(__file__).parent

REGISTER_FILES = {
    LanguageRegister.EARLY_YEARS: "register_early_years.md",
    LanguageRegister.COLLEGE: "register_college.md",
    LanguageRegister.HIGH_SCHOOL: "register_high_school.md",
    LanguageRegister.PREPA: "register_prepa.md",
    LanguageRegister.UNIVERSITY: "register_university.md",
}


@lru_cache
def _read(filename: str) -> str:
    """Lit un gabarit, une seule fois.

    Le cache evite de relire le disque a chaque question. Contrepartie assumee :
    modifier un gabarit demande de redemarrer le service.
    """
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def base_prompt() -> str:
    return _read("system_base.md")


def register_prompt(register: LanguageRegister) -> str:
    return _read(REGISTER_FILES[register])


def task_prompt(filename: str) -> str:
    """Une consigne propre a une tache — generer, corriger.

    Elle s'ajoute a la consigne de base au lieu de la remplacer : les regles
    generales (ne pas donner la reponse d'un devoir, rester dans le programme)
    valent pour toutes les taches, et les dupliquer dans chaque fichier
    garantirait qu'elles divergent.
    """
    return _read(filename)


def build_system_prompt(register: LanguageRegister, context: StudyContext) -> str:
    """Assemble la consigne complete envoyee au modele.

    L'ordre compte : les regles generales d'abord, le registre ensuite, le
    contexte de l'eleve en dernier. Un modele accorde plus de poids a ce qui est
    proche de la question.
    """
    sections = [base_prompt(), register_prompt(register)]

    situation = _describe_context(context)
    if situation:
        sections.append(situation)

    return "\n\n---\n\n".join(sections)


def _describe_context(context: StudyContext) -> str:
    """Traduit le contexte en texte lisible par le modele.

    Renvoie une chaine vide si l'on ne sait rien : une section vide dilue la
    consigne sans rien apporter.
    """
    lines: list[str] = []

    if context.level_label:
        situation = f"L'eleve est en {context.level_label}"
        if context.track_code:
            situation += f", filiere {context.track_code}"
        lines.append(situation + ".")

    if context.notion_label:
        lines.append(f"La question porte sur : {context.notion_label}.")

    if context.notion_summary:
        lines.append(f"Rappel de la notion : {context.notion_summary}")

    if context.prerequisites:
        lines.append("Cette notion suppose acquis : " + ", ".join(context.prerequisites) + ".")

    if context.struggling_notions:
        # Le point le plus utile de tout le contexte : c'est ce qui permet
        # d'expliquer a partir de ce que l'eleve maitrise, au lieu de supposer
        # acquis ce qui ne l'est pas.
        lines.append(
            "L'eleve bloque actuellement sur : "
            + ", ".join(context.struggling_notions)
            + ". Tiens-en compte : ne t'appuie pas dessus sans le reexpliquer."
        )

    if not context.content_available:
        lines.append(
            "Le programme n'a pas pu etre consulte : reste prudent et general, "
            "et ne cite aucune reference precise."
        )

    if not lines:
        return ""

    return "## Situation de l'eleve\n\n" + "\n".join(f"- {line}" for line in lines)
