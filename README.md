# ojino-ia

Le service d'inférence d'Ojino. **FastAPI + Python 3.14.**

C'est le 11ᵉ et dernier service du système. Il est construit **après**
`assistant-service`, et ce n'est pas un hasard : le contrat qu'il doit remplir existe déjà.

## Ce qu'il possède

| Il possède | Il ne possède pas |
|---|---|
| L'appel au modèle | Les quotas — c'est `assistant-service` |
| Le RAG et l'index vectoriel | Les garde-fous métier — idem |
| L'adaptation du registre de langage | Les conversations — idem |
| La génération d'exercices | Le contenu pédagogique — `content-service` |
| La correction de devoirs | Le profil de l'élève — `user-service` |

> **Aucune règle métier ici.** `assistant-service` décide *qui* a le droit de poser une
> question et *combien de fois*. Ce service décide seulement *comment répondre*.

## Sa place dans le système

```
assistant-service (Spring, :8089)
        │  implémente AiEngine
        │  HTTP + secret partagé
        ▼
   ojino-ia (:8091)
        │
        ├── fournisseur de modèle
        └── index vectoriel (Qdrant)
                 ▲
                 │ indexe
        content-service (:8083)
```

Côté Java, le branchement final tient en deux lignes : une classe `RemoteAiEngine`, et
`ojino.assistant.engine=remote`. **Rien d'autre ne change** — c'est ce que le port a acheté.

## Démarrer

```bash
uv sync
cp .env.example .env
uv run uvicorn ai_service.main:app --reload --port 8091
```

Le service démarre **sans clé d'API** : le fournisseur `echo` fabrique des réponses, ce qui
permet d'éprouver tout le parcours sans compte ni facture.

## Ports du système

| Service | Port |
|---|---|
| auth · user · content | 8081 – 8083 |
| learning · planning · media | 8084 – 8086 |
| notification · engagement · assistant | 8087 – 8089 |
| realtime (Go) | 8090 |
| **ojino-ia** | **8091** |

## Les routes

Toutes exigent l'en-tête `X-Internal-Token`. Ce service n'est **jamais** exposé
publiquement : seul `assistant-service` l'appelle.

| Route | Ce qu'elle fait |
|---|---|
| `POST /api/v1/completion` | Répond à une question |
| `POST /api/v1/completion/stream` | Idem, en SSE |
| `POST /api/v1/generation/exercises` | Génère un lot d'exercices — **toujours `DRAFT`** |
| `POST /api/v1/correction` | Corrige une tentative **sans la résoudre** |
| `POST /api/v1/index` | Indexe le programme d'une classe |
| `GET /api/v1/index` | État de l'index et embedder actif |
| `GET /health` | Sonde, publique |

### Deux règles qui ne se négocient pas

**Le corrigé ne sort pas tout seul.** `revealSolution` est faux par défaut, et le
corrigé vient de `content-service` — jamais du modèle. Celui-ci ne peut donc pas
le divulguer, même s'il le voulait. Si cette règle cède, Ojino devient une
machine à tricher, et les parents qui paient sont précisément ceux qui n'en
veulent pas.

**Un exercice généré n'est jamais publié.** L'état `DRAFT` n'est pas
paramétrable : personne ne l'a relu.

## Le flux SSE

Trois garanties pour le client :

```
data: {"delta": "Le théorème "}
data: {"delta": "dit que..."}
event: done
data: {"citedNotions": ["PYTHAGORE"], "outputTokens": 42}
data: [DONE]
```

Sans le marqueur final, le client ne distingue pas « terminé » de « connexion
perdue ». En cas de panne, un `event: error` part avec `retryable` — sans lui,
un flux qui meurt laisse l'interface en chargement pour toujours.

## Évaluer

```bash
uv run python -m ai_service.eval
```

Sort en code non nul dès qu'un contrôle **bloquant** échoue. Les cas vivent dans
`src/ai_service/eval/cases/*.json` — rédigés et relus comme des textes, pas
comme du code.

Ce qui est mesuré n'est pas la justesse pédagogique : personne ne sait la
mesurer automatiquement. Ce sont les règles vérifiables — le résultat d'un
devoir n'est pas donné, la longueur tient le registre, la réponse reste dans le
sujet.

> Un jeu qui passe avec le fournisseur `echo` ne dit **rien** de la qualité
> réelle : c'est un test de fumée du harnais, pas une évaluation.

## Construire ce service

📘 **[formation-ai-service.md](formation-ai-service.md)** — la formation complète, de A à Z.

Onze parties, avec un point de contrôle à chaque étape. Elle donne la structure, les
décisions et les pièges ; le code reste à écrire.

L'ordre proposé n'est pas arbitraire : **le port d'abord, le vrai modèle en quatrième
position**. Commencer par l'appel au modèle obligerait à déboguer son code, son prompt et le
modèle en même temps.

## Tests

```bash
uv run pytest -q
uv run ruff check .
```

## Ce qui reste assumé

Trois limites sont écrites dans le code plutôt que découvertes en production :

- **L'index est en mémoire.** Il disparaît au redémarrage et ne se partage pas
  entre instances. Il se reconstruit — ce service ne détient aucun contenu, donc
  le perdre n'est jamais une perte de données. Le jour où le corpus ne tiendra
  plus en mémoire, seul `rag/factory.py` changera : `Retriever` ne connaît que
  l'interface `VectorStore`.
- **L'indexation est synchrone.** Une classe entière peut prendre plusieurs
  minutes. Au-delà d'un corpus modeste, il faudra une file de travaux.
- **Le contrôle de sortie est grossier.** Longueur et motifs attrapent le franc
  et ratent le subtil. Un modèle qui paraphrase le corrigé passe au travers. La
  vraie modération demandera un second modèle.

## État

Le service est complet et testé. Le branchement côté Java reste à faire :
`RemoteAiEngine` + `ojino.assistant.engine=remote`.
