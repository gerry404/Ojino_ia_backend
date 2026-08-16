# Formation — Construire `ai-service` de A à Z

**FastAPI + Python 3.14.** Le service qui fait l'inférence pour Ojino.

C'est le 11ᵉ et dernier service. Tu le construis **après** `assistant-service`, et ce n'est
pas un hasard : le contrat qu'il doit remplir existe déjà.

---

## Sommaire

| Partie | Sujet |
|---|---|
| 0 | Ce que tu construis, et le contrat à respecter |
| 1 | Environnement et squelette |
| 2 | FastAPI : les cinq choses qui comptent vraiment |
| 3 | La passerelle vers le modèle |
| 4 | Le registre de langage — la contrainte dure |
| 5 | RAG : là où 80 % des échecs se jouent |
| 6 | Génération d'exercices |
| 7 | Correction de devoirs |
| 8 | Streaming |
| 9 | Garde-fous et évaluation |
| 10 | Production |
| 11 | Checklist et sources |

---

# Partie 0 — Ce que tu construis

## 0.1 Le périmètre

| Il possède | Il ne possède pas |
|---|---|
| L'appel au modèle | Les quotas — c'est `assistant-service` |
| Le RAG et l'index vectoriel | Les garde-fous métier — idem |
| L'adaptation du registre | Les conversations — idem |
| La génération d'exercices | Le contenu pédagogique — c'est `content-service` |
| La correction | Le profil de l'élève — c'est `user-service` |

> **La règle absolue :** aucune règle métier ici. `assistant-service` décide **qui** a le
> droit de poser une question et **combien de fois**. Ce service décide seulement **comment
> répondre**.
>
> Si tu commences à écrire un quota ici, c'est que quelque chose est mal placé. Tu ne
> pourrais plus le tester sans appeler un modèle, ni le changer sans redéployer l'IA.

## 0.2 Le contrat existe déjà

C'est le point clé. `assistant-service` définit une interface Java :

```java
public interface AiEngine {
    AiReply complete(AiRequest request);
    String name();
}
```

Ton travail est de la servir **en HTTP**. Regarde les records côté Java — ils te donnent le
schéma exact.

**Ce que tu reçois** (`AiRequest`) :

```json
{
  "history":  [ { "role": "user", "content": "..." } ],
  "question": "comment calculer une limite ?",
  "register": "HIGH_SCHOOL",
  "context": {
    "systemCode": "CM-FR",
    "levelCode": "TLE",
    "levelLabel": "Terminale",
    "cycle": "HIGH_SCHOOL",
    "trackCode": "D",
    "subjects": ["MATH", "PHYS"],
    "strugglingNotions": ["LIMITES"],
    "notionCode": "DERIVEES",
    "notionLabel": "Les dérivées",
    "notionSummary": "...",
    "prerequisites": ["LIMITES", "FONCTIONS"],
    "contentAvailable": true
  }
}
```

**Ce que tu renvoies** (`AiReply`) :

```json
{
  "text": "...",
  "inputTokens": 420,
  "outputTokens": 180,
  "model": "gpt-4o-mini",
  "citedNotions": ["LIMITES"]
}
```

> **Ne dévie pas de ce schéma sans changer le Java en même temps.** C'est un contrat entre
> deux services : le casser d'un côté casse l'autre en silence.

## 0.3 Le branchement final

Quand ton service tournera, côté Java il suffira de :

1. Écrire une classe `RemoteAiEngine implements AiEngine` qui appelle ton HTTP
2. Passer `ojino.assistant.engine=remote`

**Rien d'autre ne change.** C'est ce que le port a acheté.

---

# Partie 1 — Environnement et squelette

## 1.1 L'outillage

Tu as déjà **Python 3.14.6** et **uv 0.11.23**. Utilise `uv` — il est nettement plus rapide
que `pip` et gère l'environnement virtuel tout seul.

```bash
uv init --python 3.14
uv add fastapi uvicorn[standard] pydantic pydantic-settings httpx
uv add --dev pytest pytest-asyncio ruff mypy
```

## 1.2 La structure

```
ai-service/
├── pyproject.toml
├── .env.example
├── src/ai_service/
│   ├── main.py              app, routers, lifespan — RIEN d'autre
│   ├── config.py            settings via pydantic-settings
│   ├── api/
│   │   ├── deps.py          dépendances partagées
│   │   └── v1/
│   │       ├── completion.py
│   │       ├── generation.py
│   │       └── correction.py
│   ├── schemas/             les modèles Pydantic d'entrée/sortie
│   ├── providers/           l'abstraction du modèle
│   ├── rag/                 ingestion, index, recherche
│   ├── prompts/             les gabarits, versionnés
│   └── safety/              filtrage et évaluation
└── tests/
```

**Le principe :** `main.py` initialise l'application, enregistre les routeurs, attache les
intergiciels et configure le cycle de vie. **Il ne contient ni logique métier, ni requête,
ni gros endpoint.**

## 1.3 La configuration

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    internal_token: str
    llm_provider: str = "echo"
    llm_api_key: str | None = None
    content_service_url: str = "http://localhost:8083"
    qdrant_url: str = "http://localhost:6333"

    max_input_chars: int = 8000
    request_timeout_seconds: float = 30.0
```

Même principe que les services Spring : **refuse de démarrer sur une configuration
dangereuse** plutôt que de tourner avec un secret manquant.

**Checkpoint 1** — `uv run uvicorn ai_service.main:app --reload` démarre, `/health` répond.

---

# Partie 2 — FastAPI : les cinq choses qui comptent vraiment

## 2.1 Le piège `async` qui gèle ton serveur

**C'est l'erreur n°1 en FastAPI, et elle est brutale.**

```python
@app.post("/completion")
async def complete(request: CompletionRequest):
    result = some_blocking_call()   # ❌ GÈLE TOUT LE SERVEUR
    return result
```

Pourquoi ? Une fonction `async def` s'exécute dans la boucle d'événements. Un appel
bloquant dedans bloque **la boucle entière** — donc toutes les requêtes en cours, pas
seulement la tienne.

**Les trois sorties :**

```python
# 1. Tout est async → async def
@app.post("/completion")
async def complete(...):
    return await client.chat(...)          # ✅ httpx async

# 2. Du code bloquant → def normal, FastAPI le met dans un pool de threads
@app.post("/completion")
def complete(...):
    return blocking_sdk.chat(...)          # ✅

# 3. Du bloquant dans de l'async → déporte-le explicitement
result = await asyncio.to_thread(blocking_sdk.chat, ...)   # ✅
```

> **La règle :** `async def` **seulement** si tout ce qu'il y a dedans est `await`-able.
> Dans le doute, `def` normal — FastAPI gère.

## 2.2 Pydantic v2 : sépare tes schémas

Pydantic v2 est écrit en Rust, **5 à 50× plus rapide** que v1 sur les endpoints à forte
validation.

```python
class CompletionRequest(BaseModel):
    history: list[Turn] = Field(default_factory=list)
    question: str = Field(min_length=1, max_length=8000)
    register: LanguageRegister
    context: StudyContext
```

**Sépare toujours** tes schémas d'API de tes modèles internes. C'est le même raisonnement
que les DTO en Java : ça évite qu'un champ interne parte au client par accident, et ça
rend le contrat explicite.

## 2.3 Le cycle de vie

```python
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=30.0)
    app.state.vectors = await connect_qdrant()
    yield                                    # l'application tourne
    await app.state.http.aclose()            # arrêt propre

app = FastAPI(lifespan=lifespan)
```

**Pourquoi ça compte :** créer un `httpx.AsyncClient` par requête ouvre une connexion TCP
à chaque fois. Un client partagé réutilise le pool — c'est un facteur 10 sur la latence.

## 2.4 L'injection de dépendances

C'est l'équivalent FastAPI du conteneur Spring :

```python
def get_provider(settings: Settings = Depends(get_settings)) -> LLMProvider:
    return build_provider(settings)

@router.post("/completion")
async def complete(
    request: CompletionRequest,
    provider: LLMProvider = Depends(get_provider),
): ...
```

**L'avantage décisif :** en test, `app.dependency_overrides[get_provider] = fake` remplace
l'implémentation. C'est ton `@MockitoBean`.

## 2.5 Les erreurs, façon Ojino

Reprends le format des services Spring — un `code` stable :

```python
class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str): ...

@app.exception_handler(ApiError)
async def handle(request: Request, exc: ApiError):
    return JSONResponse(
        status_code=exc.status,
        content={"code": exc.code, "detail": exc.message},
    )
```

**Checkpoint 2** — un test avec `TestClient` et une dépendance surchargée passe.

---

# Partie 3 — La passerelle vers le modèle

## 3.1 Le port, encore

Tu connais le motif — c'est le cinquième du projet.

```python
class LLMProvider(Protocol):
    async def complete(self, messages: list[Message], **kw) -> Completion: ...
    async def stream(self, messages: list[Message], **kw) -> AsyncIterator[str]: ...
    async def embed(self, texts: list[str]) -> list[list[float]]: ...
    @property
    def name(self) -> str: ...
```

Trois implémentations, dans cet ordre de construction :

1. **`EchoProvider`** — fabrique une réponse. Ton `CannedAiEngine`. Tu développes tout
   avec.
2. **Un fournisseur réel** — OpenAI, Anthropic, Mistral.
3. **Un modèle auto-hébergé** — plus tard, si le coût ou la souveraineté l'imposent.

Sélection par configuration, comme partout ailleurs :

```python
def build_provider(settings: Settings) -> LLMProvider:
    match settings.llm_provider:
        case "echo": return EchoProvider()
        case "openai": return OpenAIProvider(settings.llm_api_key)
        case _: raise ValueError(f"fournisseur inconnu : {settings.llm_provider}")
    ```

## 3.2 Ce qu'il faut absolument remonter

```python
@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    finish_reason: str
```

**Les jetons ne sont pas optionnels.** `assistant-service` en a besoin pour ses quotas :
sans eux, tu ne peux ni facturer, ni limiter, ni comprendre une facture.

## 3.3 Les délais et les reprises

Même discipline que côté Java :

```python
client = httpx.AsyncClient(
    timeout=httpx.Timeout(30.0, connect=5.0),
)
```

Pour les reprises, réessaie **uniquement** sur 429 et 5xx, avec un délai qui double. Ne
réessaie jamais sur 400 — la requête est fautive, la rejouer coûte sans rien changer.

**Checkpoint 3** — l'endpoint `/completion` répond avec `EchoProvider`, sans clé d'API.

---

# Partie 4 — Le registre de langage

C'est **la contrainte la plus dure du produit**, et elle t'arrive déjà résolue à moitié :
`assistant-service` t'envoie `register` dans chaque requête.

## 4.1 Ton travail

Traduire ce registre en **prompt système**.

```
prompts/
├── system_base.md              commun à tous
├── register_early_years.md     maternelle et CP
├── register_college.md
├── register_high_school.md
├── register_prepa.md
└── register_university.md
```

Exemple pour la maternelle :

```markdown
Tu parles à un enfant de 3 à 6 ans.

- Phrases de 5 à 8 mots maximum
- Vocabulaire du quotidien uniquement, aucun terme technique
- Une seule idée par réponse
- Toujours partir d'un exemple qu'il peut voir ou toucher
- Ton chaleureux, jamais de reproche
- Maximum 3 phrases au total
```

## 4.2 Pourquoi des fichiers et pas du code

Trois raisons :

1. **Ce sont des textes**, pas de la logique. Ils seront relus et corrigés par un
   pédagogue, pas par un développeur.
2. **Ils se versionnent.** Tu veux pouvoir dire « la réponse du 12 mars a été produite avec
   le prompt v3 ».
3. **Ils se testent séparément** — voir partie 9.

## 4.3 Le test qui compte

Pose **la même question** avec les cinq registres, et vérifie que les réponses diffèrent
réellement :

```python
@pytest.mark.parametrize("register", list(LanguageRegister))
async def test_register_changes_the_answer(register):
    reply = await complete(question="c'est quoi une addition ?", register=register)
    assert len(reply.text) <= register.max_chars
```

> Si la réponse pour la maternelle ressemble à celle de la prépa, **ton prompt système ne
> passe pas**. C'est le premier bug à chercher, et il est silencieux.

**Checkpoint 4** — les cinq registres produisent des sorties visiblement différentes.

---

# Partie 5 — RAG : là où 80 % des échecs se jouent

## 5.1 Le fait qui doit guider tout ce chapitre

> **80 % des échecs de RAG viennent de l'ingestion et du découpage, pas du modèle.**

Autrement dit : si ton assistant répond mal, regarde d'abord ce que tu lui as donné à lire.
Changer de modèle ne réparera rien.

## 5.2 Ce que tu indexes

Ton contenu vient de `content-service` :

```
GET /api/v1/curriculum/systems/{s}/levels/{l}/chapters
GET /api/v1/curriculum/systems/{s}/chapters/{c}/notions
GET /api/v1/curriculum/systems/{s}/notions/{n}/resources
```

**Tu n'indexes que ce qui est publié.** Le service filtre déjà les brouillons — ne
contourne pas ce filtre.

## 5.3 Le découpage

**Point de départ recommandé :** découpage récursif par caractères, **400 à 512 jetons**,
avec **10 à 20 % de recouvrement**.

Le recouvrement évite qu'une idée coupée en deux devienne illisible dans les deux morceaux.

**Adapte selon le contenu :**

| Contenu | Stratégie |
|---|---|
| Leçon rédigée | Récursif 400-512 jetons, 15 % de recouvrement |
| PDF paginé | Découpage à la page |
| Texte narratif | Découpage sémantique |
| Exercice | **Ne découpe pas** — un exercice est une unité |

## 5.4 Les métadonnées : ce qui rend ton RAG scolaire

C'est ici que ton RAG se distingue d'un RAG générique. **Chaque fragment porte son
ancrage :**

```python
{
  "text": "...",
  "systemCode": "CM-FR",
  "levelCode": "TLE",
  "cycle": "HIGH_SCHOOL",
  "notionCode": "DERIVEES",
  "chapterCode": "ANALYSE",
  "subjectCode": "MATH",
  "resourceType": "LESSON",
}
```

**Pourquoi c'est décisif :** un élève de 5e ne doit **jamais** recevoir un extrait de
Terminale. Tu filtres par métadonnées **avant** la recherche sémantique.

```python
results = client.search(
    collection_name="ojino",
    query_vector=embedding,
    query_filter=Filter(must=[
        FieldCondition(key="systemCode", match=MatchValue(value=ctx.system_code)),
        FieldCondition(key="levelCode", match=MatchValue(value=ctx.level_code)),
    ]),
    limit=5,
)
```

## 5.5 La recherche hybride

**72 % des systèmes RAG en production utilisent la recherche hybride** — dense (sémantique)
+ éparse (mots-clés). Le gain mesuré est net : **66,4 % de MRR contre 56,7 %** pour le
sémantique seul, soit neuf points.

Pourquoi ? La recherche sémantique rate les termes exacts. Un élève qui cherche
« théorème de Pythagore » veut ces mots-là, pas quelque chose de « sémantiquement proche ».

Qdrant sait faire les deux nativement.

## 5.6 Les embeddings et le stockage

| Choix | Quand |
|---|---|
| **Qdrant auto-hébergé** | Recommandé ici — données d'élèves, souveraineté, coût |
| Pinecone | Si tu ne veux rien exploiter toi-même |
| BGE / GTE-Qwen2 auto-hébergés | Données sensibles |
| `text-embedding-3-small` | Simplicité, au démarrage |

**Commence par le plus simple** (embeddings hébergés + Qdrant local), mesure, puis change
si le coût ou la confidentialité l'imposent.

⚠️ **Changer de modèle d'embeddings oblige à tout réindexer.** Les vecteurs ne sont pas
comparables entre modèles. Note quel modèle a produit quel index.

## 5.7 Le contexte que tu construis

```
[Prompt système : registre + règles]
[Notion visée : label + résumé, venus d'assistant-service]
[Prérequis : ce que l'élève doit déjà savoir]
[Fragments récupérés : 3 à 5 extraits, filtrés par niveau]
[Historique : les N derniers tours]
[Question]
```

> **Trois à cinq fragments, pas vingt.** Au-delà, tu noies le modèle et tu payes plus cher
> pour une réponse moins bonne.

**Checkpoint 5** — une question sur les dérivées ramène des extraits de Terminale, et
**aucun** de 5e.

---

# Partie 6 — Génération d'exercices

## 6.1 Le besoin

`content-service` a un back-office pour saisir les exercices à la main. Générer les
premiers accélère considérablement le remplissage.

## 6.2 Les sorties structurées

**N'analyse jamais du texte libre.** Demande du JSON validé :

```python
class GeneratedExercise(BaseModel):
    statement: str
    solution: str
    difficulty: Literal["EASY", "MEDIUM", "HARD"]
    estimated_minutes: int = Field(ge=1, le=240)
```

Les fournisseurs modernes acceptent un schéma et garantissent la forme. Sinon, valide avec
Pydantic et réessaie une fois en cas d'échec.

> **Le schéma est le même que `ExerciseUpsertRequest` côté Java.** Ce n'est pas un hasard :
> la sortie doit pouvoir être postée telle quelle dans le back-office.

## 6.3 La règle non négociable

**Un exercice généré arrive en `DRAFT`, jamais publié.**

`content-service` a déjà ce cycle éditorial. Un humain relit avant qu'un élève ne voie
l'exercice — un énoncé faux ou un corrigé erroné fait plus de dégâts que pas d'exercice du
tout.

**Checkpoint 6** — trois exercices générés sur une notion, validés par Pydantic, prêts à
poster.

---

# Partie 7 — Correction de devoirs

## 7.1 Deux étapes, dans l'ordre

**Étape 1 — le texte.** L'élève saisit sa réponse, tu corriges.

**Étape 2 — la photo.** L'élève photographie son cahier. Ça demande de l'OCR ou un modèle
multimodal, et `media-service` livre déjà l'URL du fichier.

Ne fais pas la seconde avant que la première ne marche.

## 7.2 Ce que « corriger » veut dire

Ce n'est **pas** donner une note. C'est :

```python
class Correction(BaseModel):
    is_correct: bool
    what_went_well: str          # commence toujours par là
    where_it_broke: str | None   # l'endroit précis de l'erreur
    hint: str                    # une piste, pas la réponse
    related_notions: list[str]   # à retravailler
```

**Le champ `hint` est le plus important.** Donner la réponse n'apprend rien. Une piste fait
retravailler.

## 7.3 Le lien avec le reste

Une correction produit un signal exploitable :

```
ai-service corrige  →  assistant-service  →  learning-service
                                              (EXERCISE_ATTEMPTED, score 0..1)
```

`learning-service` recalcule la maîtrise, `planning-service` reprogramme, et la boucle est
bouclée. **C'est là que le produit prend son sens** — la correction ne reste pas isolée.

---

# Partie 8 — Streaming

## 8.1 SSE, pas WebSocket

Pour une réponse de chat, **Server-Sent Events est le bon choix** : reconnexion
automatique, typage des événements, API navigateur simple (`EventSource`).

Le WebSocket est bidirectionnel — tu n'en as pas besoin ici, et il coûte plus cher en
complexité client.

> Ton `realtime-service` en Go garde le WebSocket pour ce qui est réellement
> bidirectionnel : présence, salles d'étude.

## 8.2 L'implémentation

```python
@router.post("/completion/stream")
async def stream(request: CompletionRequest, provider = Depends(get_provider)):
    async def events():
        try:
            async for chunk in provider.stream(messages):
                yield f"data: {json.dumps({'delta': chunk})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            # Sans ça, le flux meurt sans signal et le client attend indéfiniment.
            yield f"event: error\ndata: {json.dumps({'code': 'engine_error'})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # sinon Nginx tamponne et tue le streaming
        },
    )
```

**Les deux en-têtes ne sont pas décoratifs.** `X-Accel-Buffering: no` désactive le tampon
du reverse proxy : sans lui, le client reçoit tout d'un bloc à la fin, et tu as fait le
streaming pour rien.

## 8.3 Les trois pièges

1. **La fin doit être explicite** — un marqueur `[DONE]`. Sinon le client ne sait pas
   distinguer « terminé » de « connexion perdue ».
2. **Les erreurs en cours de flux** — envoie un `event: error`. Un flux qui meurt en
   silence laisse l'interface en chargement pour toujours.
3. **Les jetons ne sont connus qu'à la fin** — remonte-les dans un dernier événement, sinon
   `assistant-service` ne pourra pas décompter le quota.

---

# Partie 9 — Garde-fous et évaluation

## 9.1 Ce que tu ajoutes ici

`assistant-service` filtre déjà en entrée — détresse, devoirs, hors sujet. **Ne duplique
pas.** Ton apport est en **sortie** :

- La réponse respecte-t-elle le registre ? (longueur, vocabulaire)
- Cite-t-elle des notions qui existent ?
- Ne donne-t-elle pas la réponse d'un exercice quand elle devait donner une piste ?

## 9.2 Valider un flux

C'est le point délicat : tu ne peux pas valider une réponse que tu n'as pas finie.

L'approche courante : **accumuler jusqu'à avoir assez de contexte** — une phrase, un
paragraphe — puis valider ce fragment et l'émettre. Pour du JSON, un fragment valide est un
morceau qui se parse entièrement.

> **Le compromis à assumer :** valider par fragments ajoute de la latence au premier jeton.
> Commence sans, mesure, ajoute si tu observes des sorties problématiques.

## 9.3 L'évaluation : le jeu de questions

**Le seuil minimal est de 50 questions curées à la main. 100, c'est mieux.** En dessous de
50, la variance des métriques empêche de détecter une amélioration réelle.

```
eval/
├── questions.jsonl    50 à 100 questions couvrant les cinq cycles
└── expected.jsonl     ce qu'on attend : notions citées, registre
```

**Ce que tu mesures :**

| Métrique | Répond à |
|---|---|
| Rappel | Est-ce que je récupère les bons extraits ? |
| Précision | Est-ce que ces extraits servent ? |
| MRR / NDCG | Est-ce qu'ils sont bien classés ? |
| Respect du registre | Est-ce adapté à l'âge ? |

**Suis-les dans le temps.** Une métrique isolée ne dit rien ; sa tendance dit tout.

## 9.4 La règle d'or

> **Ne change jamais un prompt sans relancer l'évaluation.**
>
> Un prompt qui améliore une réponse en dégrade souvent trois autres, et sans jeu de test tu
> ne le sauras jamais. C'est exactement le rôle des tests dans les services Java.

---

# Partie 10 — Production

## 10.1 La sécurité

Ce service **n'est pas exposé publiquement**. Seul `assistant-service` l'appelle.

Reprends le motif du secret partagé :

```python
async def require_internal_token(x_internal_token: str = Header(None)):
    if not secrets.compare_digest(x_internal_token or "", settings.internal_token):
        raise ApiError(401, "invalid_internal_token", "Jeton interne invalide.")
```

`secrets.compare_digest` compare à temps constant — même raison qu'en Java.

**Même réserve à écrire :** un secret partagé ne distingue pas les appelants. À remplacer
par une vraie identité de service quand ils se multiplieront.

## 10.2 Le déploiement

```bash
uvicorn ai_service.main:app --host 0.0.0.0 --port 8091 --workers 4
```

**Port 8091** — 8081 à 8089 pour Spring, 8090 pour Go.

⚠️ **Le nombre de workers n'est pas un réglage à copier.** Un service qui attend un modèle
externe est limité par les entrées-sorties, pas par le CPU : peu de workers avec beaucoup
de concurrence async valent mieux que beaucoup de workers. Mesure.

## 10.3 Ce qu'il faut observer

Trois métriques dès le premier jour :

| Métrique | Pourquoi |
|---|---|
| **Latence du premier jeton** | C'est ce que l'élève ressent, bien plus que la durée totale |
| **Jetons par requête** | C'est ta facture |
| **Taux d'échec par fournisseur** | Pour savoir quand basculer |

Et le **traçage distribué** : propage l'identifiant de corrélation venu de
`assistant-service`. Sans ça, tu ne pourras pas relier une réponse lente à la requête qui
l'a demandée.

---

# Partie 11 — Checklist et sources

## 11.1 L'ordre de construction

| # | Étape | Checkpoint |
|---|---|---|
| 1 | Squelette + config | `/health` répond |
| 2 | Port `LLMProvider` + `EchoProvider` | `/completion` répond sans clé d'API |
| 3 | Prompts par registre | Cinq registres, cinq styles visibles |
| 4 | Fournisseur réel | Même endpoint, vraies réponses |
| 5 | RAG : ingestion + index | Les extraits sont filtrés par niveau |
| 6 | Génération d'exercices | JSON validé, statut `DRAFT` |
| 7 | Correction texte | Piste et non réponse |
| 8 | Streaming SSE | Premier jeton en < 1 s |
| 9 | Évaluation | 50 questions, métriques suivies |
| 10 | Branchement Java | `RemoteAiEngine`, `engine=remote` |

## 11.2 La checklist finale

| | |
|---|---|
| ☐ | Le service démarre **sans clé d'API** (`EchoProvider`) |
| ☐ | Aucune règle métier — pas de quota, pas de conversation |
| ☐ | Le schéma correspond exactement à `AiRequest` / `AiReply` |
| ☐ | Les jetons sont remontés dans chaque réponse |
| ☐ | Aucun `async def` ne contient d'appel bloquant |
| ☐ | Le client HTTP est partagé via `lifespan`, pas créé par requête |
| ☐ | Les extraits RAG sont filtrés par niveau **avant** la recherche |
| ☐ | Les prompts sont des fichiers versionnés |
| ☐ | Les exercices générés sortent en `DRAFT` |
| ☐ | Le streaming envoie `[DONE]` et un `event: error` |
| ☐ | Les routes sont protégées par le secret interne |
| ☐ | 50 questions d'évaluation existent et tournent |

## 11.3 Les erreurs qui coûtent cher

| # | Erreur | Conséquence |
|---|---|---|
| 1 | Appel bloquant dans `async def` | Le serveur entier gèle |
| 2 | Client HTTP créé par requête | Latence ×10, épuisement des sockets |
| 3 | RAG sans filtre par niveau | Un élève de 5e reçoit du contenu de Terminale |
| 4 | Changer d'embeddings sans réindexer | Recherche silencieusement dégradée |
| 5 | Vingt extraits au lieu de cinq | Plus cher, et moins bon |
| 6 | Publier un exercice généré | Un corrigé faux atteint un élève |
| 7 | Streaming sans `X-Accel-Buffering: no` | Tout arrive d'un bloc à la fin |
| 8 | Flux sans marqueur de fin | L'interface charge indéfiniment |
| 9 | Ne pas remonter les jetons | Les quotas ne fonctionnent plus |
| 10 | Changer un prompt sans réévaluer | Une amélioration en casse trois |

---

## Sources

Faits vérifiés en ligne à la rédaction :

- [FastAPI Project Structure: Production Guide 2026](https://www.zestminds.com/blog/fastapi-project-structure/)
- [FastAPI in 2026: Building Production APIs with Python 3.14](https://bishrulhaq.com/posts/fastapi-in-2026-building-production-apis-with-python-314)
- [FastAPI Best Practices for Production — 2026](https://fastlaunchapi.dev/blog/fastapi-best-practices-production-2026)
- [Building Production RAG: Architecture, Chunking, Evaluation & Monitoring (2026)](https://blog.premai.io/building-production-rag-architecture-chunking-evaluation-monitoring-2026-guide/)
- [RAG Pipelines in Production: Vector DB Benchmarks, Chunking, Hybrid Search](https://dev.to/pooyagolchian/rag-pipelines-in-production-vector-database-benchmarks-chunking-strategies-and-hybrid-search-data-gbl)
- [Best Chunking Strategies for RAG in 2026 — Firecrawl](https://www.firecrawl.dev/blog/best-chunking-strategies-rag)
- [Streaming AI Agent Responses with FastAPI: SSE](https://callsphere.ai/blog/streaming-ai-agent-responses-fastapi-sse-streaming-response)
- [Streaming AI Responses: SSE, WebSockets, TTFT, Backpressure](https://www.callmissed.com/en/blog/streaming-ai-best-practices)
- [Streaming Structured Data — Guardrails AI](https://www.guardrailsai.com/docs/concepts/streaming_structured_data)
