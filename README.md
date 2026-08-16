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

## Construire ce service

📘 **[formation-ai-service.md](formation-ai-service.md)** — la formation complète, de A à Z.

Onze parties, avec un point de contrôle à chaque étape. Elle donne la structure, les
décisions et les pièges ; le code reste à écrire.

L'ordre proposé n'est pas arbitraire : **le port d'abord, le vrai modèle en quatrième
position**. Commencer par l'appel au modèle obligerait à déboguer son code, son prompt et le
modèle en même temps.

## État

En construction.
