"""Les objets du RAG."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """Un fragment de contenu pedagogique, pret a etre indexe.

    Les metadonnees ne sont pas decoratives : c'est ce qui rend ce RAG scolaire
    plutot que generique. Un eleve de 5e ne doit jamais recevoir un extrait de
    Terminale, et le filtre par niveau precede toujours la recherche semantique.
    """

    id: str
    text: str

    system_code: str
    level_code: str
    cycle: str

    notion_code: str | None = None
    chapter_code: str | None = None
    subject_code: str | None = None
    resource_type: str | None = None

    # Position dans le document d'origine, pour pouvoir remonter a la source.
    position: int = 0

    def metadata(self) -> dict[str, Any]:
        return {
            "systemCode": self.system_code,
            "levelCode": self.level_code,
            "cycle": self.cycle,
            "notionCode": self.notion_code,
            "chapterCode": self.chapter_code,
            "subjectCode": self.subject_code,
            "resourceType": self.resource_type,
            "position": self.position,
        }


@dataclass(frozen=True)
class SearchFilter:
    """Ce qui restreint la recherche avant qu'elle ne commence.

    Un filtre vide est autorise mais deconseille : il revient a chercher dans
    tout le referentiel, tous niveaux confondus.
    """

    system_code: str | None = None
    level_code: str | None = None
    notion_codes: list[str] = field(default_factory=list)
    subject_codes: list[str] = field(default_factory=list)

    def matches(self, chunk: Chunk) -> bool:
        if self.system_code and chunk.system_code != self.system_code:
            return False
        if self.level_code and chunk.level_code != self.level_code:
            return False
        if self.notion_codes and chunk.notion_code not in self.notion_codes:
            return False
        return not (self.subject_codes and chunk.subject_code not in self.subject_codes)


@dataclass(frozen=True)
class SearchResult:
    """Un fragment retrouve, avec son score.

    Les deux scores sont conserves separement : quand une reponse est mauvaise,
    savoir si c'est la partie semantique ou la partie lexicale qui a devie fait
    gagner beaucoup de temps.
    """

    chunk: Chunk
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
