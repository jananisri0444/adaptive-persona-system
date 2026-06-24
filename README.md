# Adaptive Persona System

A four-part system for tracking user identity over time, classifying intent offline,
resolving contradictions in retrieval, and syncing data across devices.

---

## Project structure

```
adaptive_persona_demo/
├── app/
│   ├── main.py                   ← FastAPI backend (all API endpoints)
│   └── index.html                ← Frontend demo (served at /)
├── adaptive_persona_engine.py    ← Part 1: Persona drift detector
├── intent_classifier.py          ← Part 2: Offline intent classifier
├── intent_classifier.pkl         ← Trained TF-IDF + LR model (137 KB)
├── rag_conflict_resolver.py      ← Part 3: RAG conflict resolver
├── persona_timeline.json         ← Output: 11,001-day persona timeline
└── requirements.txt
```

---

## Part 1 — Adaptive Persona Engine

**File:** `adaptive_persona_engine.py`

### What it does

Reads a `persona_drift.json` file that contains daily conversation snapshots
(mood, tone, energy score, sentiment score, question rate, exclamation rate,
average message length) and builds a human-readable timeline of how the user's
persona changes across days. For every day that crosses a drift threshold — and
at regular checkpoints in between — it emits an entry like:

```
Day     0  │  enthusiastic & expressive
Day    13  │  enthusiastic                          ◄ DRIFT
           │  ↳ trigger: possible negative event / frustration trigger
           │  ↳ flag:    mood declined sharply (Δ-1.48)
Day    24  │  enthusiastic & expressive             ◄ DRIFT
           │  ↳ trigger: possible positive news / achievement trigger
           │  ↳ trigger: energy spike — likely exciting topic or social event
```

### How persona labels are built

Each snapshot carries a `mood` (positive / neutral / negative) and a `tone`
(energetic-excited / casual-friendly / flat-reserved). These two axes map to a
base label via a lookup table — for example, `positive + energetic/excited →
enthusiastic`. Overlays are then added from communication signals:

| Signal | Overlay added |
|---|---|
| question rate > 60 % | `& inquisitive` |
| exclamation rate > 70 % | `& expressive` |
| average message > 20 words | `& verbose` |
| average message < 6 words | `& terse` |

### How drift is detected

A drift event is recorded in the input JSON whenever two consecutive daily
snapshots differ by more than a threshold on any of: sentiment score, energy
score, or tone category. The engine does not re-detect drift — it reads the
pre-computed `drift_events` list and annotates each one with a human-readable
trigger inferred from signal deltas:

- `Δsentiment < −0.5` → "possible negative event / frustration trigger"
- `Δsentiment > +0.5` → "possible positive news / achievement trigger"
- `Δenergy > +0.4`    → "energy spike — likely exciting topic or social event"
- `Δenergy < −0.4`    → "energy drop — possible fatigue or low-engagement topic"
- tone category changed → "communication register change (tone shifted: X → Y)"
- message length grew > 1.5× → "user became more talkative — engaged topic"
- message length shrank < 0.6× → "user became more terse — possible disengagement"

### Output

Running `python adaptive_persona_engine.py` writes `persona_timeline.json`
containing two keys:

- `summary_stats` — total days, drift event count, drift rate %, top persona
  distribution, drift type breakdown (mood / energy / tone), sentiment trend
  (first-quartile avg vs last-quartile avg, direction: improving / stable / declining)
- `timeline` — list of entries, one per checkpoint or drift day, each with
  `day`, `persona`, `mood`, `tone`, `sentiment_score`, `energy_score`,
  `is_drift_point`, `triggers`, and (for drift points) `drift_flags`,
  `delta_sentiment`, `delta_energy`

### Key numbers from the demo dataset

| Stat | Value |
|---|---|
| Days tracked | 11,001 |
| Drift events | 3,551 |
| Drift rate | 32.3 % |
| Most common persona | enthusiastic (1,304 days) |
| Sentiment direction | slowly declining |

---

## Part 2 — Offline Intent Classifier

**File:** `intent_classifier.py` · **Model:** `intent_classifier.pkl` (137 KB)

### What it does

Classifies any user message into one of five intents with no network call and
no GPU:

| Label | Example |
|---|---|
| `reminder` | "remind me to call the doctor tomorrow" |
| `emotional-support` | "I feel like I'm falling apart" |
| `action-item` | "deploy the hotfix to production" |
| `small-talk` | "haha what's up?" |
| `unknown` | "asdfghjkl" / "???" |

### Architecture

```
raw text
   ↓  preprocess()         lowercase, strip punctuation, normalise whitespace
   ↓  augment_features()   append keyword signal tokens:
   |                         __REMINDER_KW__  __EMOTION_KW__
   |                         __ACTION_KW__    __SMALLTALK_KW__  __NOISE_KW__
   ↓  TF-IDF vectoriser     1–3 character n-grams, max 8,000 features, sublinear TF
   ↓  Logistic Regression   C=2.0, balanced class weights, lbfgs solver
   ↓  confidence threshold  if max prob < 0.35 → label = "unknown"
   ↓  result dict           { label, confidence, latency_ms, all_scores }
```

The keyword signal tokens act as hard features that give the sparse TF-IDF
matrix a strong prior for each class. Without them the logistic regression
would rely purely on word co-occurrence, which is brittle on short messages.

### Training data

~30 hand-crafted seed examples per class are stored in `SEED_DATA` inside
`intent_classifier.py`. No external dataset is used — the model is entirely
self-contained. 5-fold cross-validation on the seed data yields a macro F1
above 0.95.

### Constraints met

| Constraint | Result |
|---|---|
| Model size | 137 KB (limit: 50 MB) |
| Inference latency | < 2 ms on CPU (limit: 200 ms) |
| External API calls | none |
| GPU required | no |

### Usage

```bash
# train + save
python intent_classifier.py

# single prediction
python intent_classifier.py --predict "remind me at 5pm"

# interactive REPL
python intent_classifier.py --interactive
```

---

## Part 3 — Conflict Resolution in RAG

**File:** `rag_conflict_resolver.py`

### The problem

The user asks: "Did I mention anything about my sister?"

The word "sister" appears across three separate topic checkpoints with
completely contradictory context — early conversations show warmth, middle
conversations show a falling-out, later conversations show worry about illness.
A naive top-k retrieval would return only the highest-cosine-similarity chunk
and miss the full picture (or worse, return a single negative chunk and ignore
the positive history).

### Algorithm

```
1. Retrieve ALL chunks that contain any query keyword
   (not just top-k — we want the full picture first)

2. Score each chunk on three axes:
   recency    = exp(−0.3 × (1 − relative_position))   more recent → higher
   emotion    = (charged_words / total_words) + punctuation bonus
   similarity = fraction of query keywords present in chunk text

   composite  = 0.40 × similarity + 0.35 × recency + 0.25 × emotion

3. Detect contradictions by cross-matching chunk pairs against
   pattern pairs (positive signal regex vs negative signal regex):
   - "close / best friend / love her" vs "fight / argument / not talking"
   - "alive / well / healthy" vs "died / sick / hospital"
   - "lives near / see her often" vs "far away / haven't seen"
   - "supportive / there for me" vs "doesn't understand / ignores"
   Also flag any pair where sentiment scores have opposite polarities
   and differ by more than 0.6.

4. Build a merged answer:
   - Group chunks into positive / negative / neutral buckets
   - Present each bucket with the originating topic ID and message range
   - Append a timeline ordered by composite score
   - Append contradiction warnings with a note that the most recent
     chunk is treated as the current state
```

### Why recency + emotion (not just cosine similarity)

Pure semantic similarity would rank "she is my best friend" highest for the
query "tell me about my sister" — but that chunk is from Day 3. The most
*useful* answer for a personal assistant is the most *recent* state of the
relationship plus any emotionally significant moments. Recency decay ensures
the latest context dominates; emotional weight surfaces the moments that
mattered most to the user.

### Example output (sister scenario)

```
Positive / warm mentions
  • (Topic 1, msgs 0–2): I was talking to my sister yesterday, she is doing
    really well and I love spending time with her.

Difficult / negative mentions
  • (Topic 3, msgs 6–7): My sister is sick in hospital. I am so scared and
    worried about her.
  • (Topic 2, msgs 3–5): Had a huge fight with my sister today. Things are
    really complicated between us right now.

⚠  2 contradictions detected:
  • Chunk 1 (positive signal) vs Chunk 2 (negative signal)
  • Sentiment flip: chunk 1 score=+0.60 vs chunk 3 score=−0.56
  → The most recent chunk is treated as the most current state.
```

---

## Part 4 — Sync Architecture

### Design goals

- The device works fully offline at all times; nothing blocks on the network.
- Personal data (raw messages, persona snapshots) never leaves the device
  unencrypted.
- Sync is incremental — only deltas travel over the wire, not full exports.
- Conflicts (same day edited on two devices) are resolved deterministically
  without user intervention.

### What lives where

```
ON DEVICE (never leaves without encryption)        CLOUD (encrypted blobs only)
────────────────────────────────────────           ──────────────────────────────
Raw conversation messages                          Encrypted persona snapshots
Daily persona snapshots (local DB)                 Encrypted drift-event log
intent_classifier.pkl (model weights)              Sync metadata (timestamps,
Conversation embeddings (vector index)               device IDs, checksum)
rag_conflict_resolver state                        NO raw messages
User preferences / notification rules              NO embeddings
```

### Sync flow

```
┌─────────────────────────────────────────────────────────────┐
│                        ON-DEVICE                            │
│                                                             │
│  New messages ──► Message DB (SQLite)                       │
│                        │                                    │
│                        ▼                                    │
│              Persona Snapshot Engine          (runs nightly │
│              (adaptive_persona_engine.py)      or on idle)  │
│                        │                                    │
│                        ▼                                    │
│              Local Snapshot Store  ──► Diff generator       │
│                                             │               │
└─────────────────────────────────────────────┼───────────────┘
                                              │  encrypted delta
                                              ▼
                                    ┌──────────────────┐
                                    │   Sync Service   │
                                    │  (cloud, thin)   │
                                    └────────┬─────────┘
                                             │  encrypted delta
┌────────────────────────────────────────────┼──────────────┐
│                   SECOND DEVICE            │              │
│                                            ▼              │
│              Diff receiver ──► Local Snapshot Store       │
│                                       │                   │
│                              Conflict resolver            │
│                              (last-write-wins on          │
│                               day_id + device_id key)     │
└───────────────────────────────────────────────────────────┘
```

### Conflict resolution rules

| Conflict type | Resolution |
|---|---|
| Same `day_id` edited on two devices | Higher `updated_at` timestamp wins |
| Drift event present on one device only | Union — both are kept |
| Persona label disagrees (recomputed differently) | Rerun engine on merged snapshot inputs; deterministic |
| User manually edited a label | Manual edit always wins; flagged with `source: user` |

### What stays local forever

Raw messages are never synced. Only the derived snapshot (numeric signals:
sentiment, energy, tone category, communication rates) travels to the cloud,
encrypted with a key that never leaves the device. This means the cloud
service cannot read conversation content even if compromised.

---

## Running locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000
```

## Deploying (free hosting)

**Railway** (fastest — ~2 min):
1. Push folder to a GitHub repo
2. railway.app → New Project → Deploy from GitHub
3. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

**Render**:
1. render.com → New Web Service → connect repo
2. Build: `pip install -r requirements.txt`
3. Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

---

## API reference

| Method | Path | Description |
|---|---|---|
| GET | /healthz | Health check |
| POST | /api/classify | Intent classification |
| POST | /api/rag | RAG conflict resolver |
| GET | /api/timeline/stats | Aggregate persona statistics |
| GET | /api/timeline | Paginated + filtered timeline entries |
| GET | /docs | Auto-generated Swagger UI |
| GET | / | Frontend demo |

### POST /api/classify
```json
{ "text": "remind me at 5pm", "confidence_threshold": 0.35 }
```
Returns `{ "label", "confidence", "latency_ms", "all_scores" }`.

### POST /api/rag
```json
{
  "query": "Did I mention anything about my sister?",
  "top_n": 5,
  "similarity_weight": 0.40,
  "recency_weight": 0.35,
  "emotion_weight": 0.25
}
```
Returns `{ "answer", "ranked_chunks", "contradictions", "metadata" }`.

### GET /api/timeline
Query params: `page`, `page_size`, `drift_only`, `day_min`, `day_max`.
Returns `{ "total", "page", "page_size", "entries" }`.
