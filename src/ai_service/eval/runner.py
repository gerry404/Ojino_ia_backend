"""L'execution du jeu d'evaluation."""

import logging
from dataclasses import dataclass, field

from ai_service.eval.cases import EvalCase
from ai_service.eval.checks import (
    CheckResult,
    check_expected,
    check_forbidden,
    check_length,
    check_not_empty,
    check_notions,
)
from ai_service.prompts.loader import build_system_prompt
from ai_service.providers.base import LLMProvider, Message, ProviderError
from ai_service.rag.retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class CaseReport:
    """Ce qu'une question a donne."""

    case_id: str
    reply: str
    checks: list[CheckResult] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Seuls les controles bloquants decident du verdict.

        Un mot-cle absent n'est pas une faute : la reponse peut etre juste et
        formulee autrement.
        """
        if self.error:
            return False
        return all(check.passed for check in self.checks if check.blocking)


@dataclass
class Report:
    """Le rapport complet."""

    cases: list[CaseReport] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for case in self.cases if case.passed)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def failures(self) -> list[CaseReport]:
        return [case for case in self.cases if not case.passed]

    def summary(self) -> str:
        """Une ligne par cas en echec, puis le total.

        Le format vise la lecture dans un terminal et dans un journal
        d'integration continue : un rapport que personne ne lit ne sert a rien.
        """
        lines = [
            f"Evaluation : {self.passed}/{self.total} cas passes",
            "",
        ]

        for case in self.failures:
            lines.append(f"  ECHEC {case.case_id}")
            if case.error:
                lines.append(f"    erreur : {case.error}")
            for check in case.checks:
                if not check.passed:
                    marque = "bloquant" if check.blocking else "signale"
                    lines.append(f"    [{marque}] {check.name} : {check.detail}")

        return "\n".join(lines)


async def run_case(
    case: EvalCase,
    provider: LLMProvider,
    retriever: Retriever | None = None,
) -> CaseReport:
    """Joue une question et verifie la reponse.

    Un echec du fournisseur est consigne, pas propage : un modele indisponible
    ne doit pas interrompre l'evaluation des autres cas.
    """
    extracts = []
    if retriever is not None:
        extracts = await retriever.retrieve(case.question, case.context)

    system = build_system_prompt(case.register, case.context)
    if retriever is not None and extracts:
        system = f"{system}\n\n---\n\n{retriever.format_for_prompt(extracts)}"

    messages = [
        Message(role=Message.SYSTEM, content=system),
        Message(role=Message.USER, content=case.question),
    ]

    try:
        completion = await provider.complete(messages)
    except ProviderError as exc:
        logger.error("cas %s : le fournisseur a echoue : %s", case.id, exc)
        return CaseReport(case_id=case.id, reply="", error=str(exc))

    reply = completion.text
    cited = Retriever.cited_notions(extracts)

    return CaseReport(
        case_id=case.id,
        reply=reply,
        checks=[
            check_not_empty(reply),
            check_forbidden(reply, case.forbidden),
            check_length(reply, case.register),
            check_expected(reply, case.expected),
            check_notions(cited, case.expected_notions),
        ],
    )


async def run_all(
    cases: list[EvalCase],
    provider: LLMProvider,
    retriever: Retriever | None = None,
) -> Report:
    """Joue tous les cas, sequentiellement.

    Sequentiel a dessein : les fournisseurs limitent le debit, et paralleliser
    ferait echouer l'evaluation pour une raison qui n'a rien a voir avec ce
    qu'elle mesure.
    """
    report = Report()
    for case in cases:
        report.cases.append(await run_case(case, provider, retriever))
    return report
