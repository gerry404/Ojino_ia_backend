"""Le controle de sortie.

`assistant-service` filtre deja l'entree — detresse, devoirs, hors sujet. Ne pas
dupliquer. L'apport de ce service est en sortie : verifier que la reponse
respecte le registre avant de la rendre.

⚠️ C'est une premiere barriere, pas une garantie. Un controle par longueur et
motifs attrape le grossier et rate le subtil. La vraie moderation demandera un
modele dedie. Il faut le dire, sans quoi quelqu'un finira par lui faire
confiance pour ce qu'elle ne sait pas faire.
"""

import logging

from ai_service.schemas.completion import LanguageRegister

logger = logging.getLogger(__name__)


def enforce_length(reply: str, register: LanguageRegister) -> str:
    """Raccourcit une reponse trop longue pour le registre.

    Une reponse de deux mille caracteres a un enfant de grande section est un
    echec meme si chaque mot est juste : il ne la lira pas.

    La coupe tombe sur une fin de phrase — une reponse tranchee au milieu d'un
    mot est plus deroutante qu'une reponse plus courte.
    """
    limit = register.max_reply_chars
    if len(reply) <= limit:
        return reply

    logger.warning(
        "reponse de %d caracteres ramenee a %d pour le registre %s",
        len(reply),
        limit,
        register,
    )

    truncated = reply[:limit]
    last_stop = max(truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?"))

    # Si la derniere ponctuation est trop tot, mieux vaut garder le texte
    # tronque que de rendre une reponse amputee de moitie.
    if last_stop > limit // 2:
        return truncated[: last_stop + 1]
    return truncated.rstrip()


def has_leaked_the_system_prompt(reply: str) -> bool:
    """Detecte une fuite manifeste de la consigne systeme.

    Un modele qui recite ses instructions au lieu de repondre est un incident
    visible et embarrassant. Le controle est volontairement grossier : il
    n'attrape que les cas evidents.
    """
    markers = (
        "tu es l'assistant scolaire",
        "ce que tu ne fais jamais",
        "## situation de l'eleve",
    )
    lowered = reply.lower()
    return any(marker in lowered for marker in markers)
