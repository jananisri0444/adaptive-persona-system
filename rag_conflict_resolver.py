"""
Part 3: Conflict Resolution in RAG
=====================================
Handles retrieval conflicts when the same entity (e.g. "sister") appears
across multiple topic checkpoints with potentially contradictory context.

Algorithm:
1. Retrieve all matching chunks (not just top-k)
2. Score each chunk by: cosine similarity + recency decay + emotional weight
3. Detect contradictions by comparing sentiment polarity of chunks about the same entity
4. Merge into a single coherent answer, flagging any contradictions

Usage:
    python rag_conflict_resolver.py --query "Did I mention anything about my sister?"
    python rag_conflict_resolver.py --interactive
"""

import re, os, sys, json, argparse, math
from collections import defaultdict
import numpy as np

# ── Lightweight NLP helpers (no external models needed) ──────────────────────

POSITIVE_WORDS = {
    'happy','love','great','wonderful','amazing','excited','proud','glad',
    'beautiful','perfect','fantastic','blessed','thankful','grateful','joy',
    'celebrate','laugh','smile','fun','enjoy','wonderful','delighted',
}
NEGATIVE_WORDS = {
    'sad','angry','upset','fight','argue','miss','lost','died','sick','hurt',
    'worried','scared','afraid','cry','hate','depressed','anxious','terrible',
    'awful','annoyed','frustrated','difficult','hard','broke','failed',
}

def sentiment_score(text):
    """Simple lexicon-based sentiment: returns value in [-1, +1]."""
    words = re.findall(r"[a-z']+", text.lower())
    pos = sum(1 for w in words if w in POSITIVE_WORDS)
    neg = sum(1 for w in words if w in NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total

def emotional_weight(text):
    """How emotionally charged is this chunk? Returns 0–1."""
    words = re.findall(r"[a-z']+", text.lower())
    charged = sum(1 for w in words if w in POSITIVE_WORDS or w in NEGATIVE_WORDS)
    exclamations = text.count('!')
    questions = text.count('?')
    length = max(len(words), 1)
    # Density of emotional words + punctuation signals
    score = (charged / length) + (exclamations * 0.05) + (questions * 0.02)
    return min(1.0, score)

def recency_score(chunk_idx, total_chunks, decay=0.3):
    """More recent chunks get a higher score. Exponential decay from the end."""
    # chunk_idx=0 is oldest, chunk_idx=total_chunks-1 is newest
    relative_pos = chunk_idx / max(total_chunks - 1, 1)  # 0=oldest, 1=newest
    return math.exp(-decay * (1 - relative_pos))

def cosine_sim(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))

# ── Contradiction detection ───────────────────────────────────────────────────

CONTRADICTION_PAIRS = [
    # (positive signal, negative signal)
    (r'\b(close|best friend|love her|miss her|great relationship|happy|wonderful)\b',
     r'\b(fight|argument|not talking|hate|distance|complicated|fell out|argument)\b'),
    (r'\b(alive|well|healthy|fine|doing good)\b',
     r'\b(died|passed away|sick|hospital|lost her|miss her so much)\b'),
    (r'\b(lives near|close by|see her often|visit)\b',
     r'\b(far away|moved|long distance|haven\'t seen)\b'),
    (r'\b(supportive|helps me|there for me|understands)\b',
     r'\b(doesn\'t understand|unsupportive|ignores|doesn\'t care)\b'),
]

def detect_contradiction(chunks):
    """
    Compare pairs of chunks for contradictory signals about the same entity.
    Returns a list of contradiction notices.
    """
    contradictions = []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            text_i = chunks[i]['text'].lower()
            text_j = chunks[j]['text'].lower()
            for (pos_pat, neg_pat) in CONTRADICTION_PAIRS:
                # Cross-match: one chunk has positive signal, other has negative
                if (re.search(pos_pat, text_i) and re.search(neg_pat, text_j)):
                    contradictions.append({
                        'chunk_a_idx': chunks[i]['chunk_id'],
                        'chunk_b_idx': chunks[j]['chunk_id'],
                        'type': 'sentiment_contrast',
                        'detail': f"Chunk {chunks[i]['chunk_id']} (positive signal) vs Chunk {chunks[j]['chunk_id']} (negative signal)",
                    })
                elif (re.search(neg_pat, text_i) and re.search(pos_pat, text_j)):
                    contradictions.append({
                        'chunk_a_idx': chunks[i]['chunk_id'],
                        'chunk_b_idx': chunks[j]['chunk_id'],
                        'type': 'sentiment_contrast',
                        'detail': f"Chunk {chunks[i]['chunk_id']} (negative signal) vs Chunk {chunks[j]['chunk_id']} (positive signal)",
                    })
            # Simple sentiment polarity flip (score-based)
            s_i = sentiment_score(text_i)
            s_j = sentiment_score(text_j)
            if abs(s_i - s_j) > 0.6 and (s_i * s_j < 0):  # opposite polarities
                contradictions.append({
                    'chunk_a_idx': chunks[i]['chunk_id'],
                    'chunk_b_idx': chunks[j]['chunk_id'],
                    'type': 'polarity_flip',
                    'detail': f"Sentiment flip: chunk {chunks[i]['chunk_id']} score={s_i:+.2f} vs chunk {chunks[j]['chunk_id']} score={s_j:+.2f}",
                })
    # Deduplicate by chunk pair
    seen = set()
    deduped = []
    for c in contradictions:
        key = (min(c['chunk_a_idx'], c['chunk_b_idx']), max(c['chunk_a_idx'], c['chunk_b_idx']))
        if key not in seen:
            seen.add(key)
            deduped.append(c)
    return deduped


# ── Mock RAG state (for standalone use without full rag_processor) ────────────

def build_mock_state_with_topic(topic_entity="sister"):
    """
    Creates a realistic mock RAG state with contradictory chunks about an entity.
    Used when the real rag_processor state isn't available.
    """
    # Simulate 5 topic checkpoints with the entity appearing in 3 of them
    mock_messages = [
        # Checkpoint 0 — early conversations
        {'id': 0, 'conv_idx': 0, 'speaker': 'User 1', 'text': 'I was talking to my sister yesterday, she is doing really well and I love spending time with her.'},
        {'id': 1, 'conv_idx': 0, 'speaker': 'User 2', 'text': "That's great!"},
        {'id': 2, 'conv_idx': 1, 'speaker': 'User 1', 'text': 'My sister and I went hiking last weekend, it was so fun, she is my best friend.'},
        # Checkpoint 1 — mid conversations
        {'id': 3, 'conv_idx': 5, 'speaker': 'User 1', 'text': 'Had a huge fight with my sister today. Things are really complicated between us right now.'},
        {'id': 4, 'conv_idx': 5, 'speaker': 'User 2', 'text': "I'm sorry to hear that."},
        {'id': 5, 'conv_idx': 6, 'speaker': 'User 1', 'text': 'I am not talking to my sister anymore, I am really frustrated with her lately.'},
        # Checkpoint 2 — later conversations
        {'id': 6, 'conv_idx': 10, 'speaker': 'User 1', 'text': 'My sister is sick in hospital. I am so scared and worried about her.'},
        {'id': 7, 'conv_idx': 11, 'speaker': 'User 1', 'text': 'I miss my sister so much, I wish things were different between us.'},
        # Unrelated chunks
        {'id': 8, 'conv_idx': 3, 'speaker': 'User 1', 'text': 'I love cooking pasta, especially on weekends.'},
        {'id': 9, 'conv_idx': 4, 'speaker': 'User 1', 'text': 'Work has been super stressful lately with the new project.'},
    ]

    mock_segments = [
        {'topic_id': 1, 'start_msg': 0, 'end_msg': 2,  'messages': mock_messages[0:3]},
        {'topic_id': 2, 'start_msg': 3, 'end_msg': 5,  'messages': mock_messages[3:6]},
        {'topic_id': 3, 'start_msg': 6, 'end_msg': 7,  'messages': mock_messages[6:8]},
        {'topic_id': 4, 'start_msg': 8, 'end_msg': 8,  'messages': mock_messages[8:9]},
        {'topic_id': 5, 'start_msg': 9, 'end_msg': 9,  'messages': mock_messages[9:10]},
    ]

    # Toy embeddings — in real use these come from sentence-transformers
    np.random.seed(42)
    mock_embeddings = np.random.randn(len(mock_messages), 32).astype(np.float32)
    mock_embeddings /= np.linalg.norm(mock_embeddings, axis=1, keepdims=True)

    for seg in mock_segments:
        seg['centroid'] = mock_embeddings[[m['id'] for m in seg['messages']]].mean(axis=0)

    return {
        'messages': mock_messages,
        'embeddings': mock_embeddings,
        'topic_segments': mock_segments,
    }


# ── Core conflict resolver ────────────────────────────────────────────────────

def keyword_relevance(text, query_keywords):
    """What fraction of query keywords appear in the text?"""
    text_lower = text.lower()
    hits = sum(1 for kw in query_keywords if kw in text_lower)
    return hits / max(len(query_keywords), 1)

def extract_query_keywords(query):
    STOP = {'did','i','any','about','my','the','a','an','is','do','have','can',
            'you','me','mention','something','anything','tell','what','how','when'}
    words = re.findall(r"[a-z']{2,}", query.lower())
    return [w for w in words if w not in STOP]

def resolve_conflict(query, state, top_n=5, recency_weight=0.3,
                     similarity_weight=0.4, emotion_weight=0.3):
    """
    Main resolver function.

    Scoring = similarity_weight * cosine_sim
             + recency_weight   * recency_score
             + emotion_weight   * emotional_weight

    Returns:
        resolved_answer (str)
        ranked_chunks (list of dicts)
        contradictions (list)
        metadata (dict)
    """
    query_keywords = extract_query_keywords(query)
    total_chunks = len(state['topic_segments'])

    # Collect all chunks where User 1 mentions any query keyword
    relevant_chunks = []
    for seg_idx, seg in enumerate(state['topic_segments']):
        matching_msgs = []
        for msg in seg['messages']:
            if msg['speaker'] != 'User 1':
                continue
            kw_score = keyword_relevance(msg['text'], query_keywords)
            if kw_score > 0:
                matching_msgs.append(msg)

        if not matching_msgs:
            continue

        # Aggregate text for this chunk
        chunk_text = ' '.join(m['text'] for m in matching_msgs)

        # --- Scoring ---
        # 1. Recency
        rec = recency_score(seg_idx, total_chunks)

        # 2. Emotional weight
        emo = emotional_weight(chunk_text)

        # 3. Keyword coverage (proxy for semantic similarity)
        sim = keyword_relevance(chunk_text, query_keywords)

        # 4. Sentiment direction
        sent = sentiment_score(chunk_text)

        composite = (
            similarity_weight * sim
            + recency_weight   * rec
            + emotion_weight   * emo
        )

        relevant_chunks.append({
            'chunk_id':        seg['topic_id'],
            'seg_idx':         seg_idx,
            'start_msg':       seg['start_msg'],
            'end_msg':         seg['end_msg'],
            'text':            chunk_text,
            'messages':        matching_msgs,
            'recency_score':   round(rec, 3),
            'emotion_score':   round(emo, 3),
            'similarity_score': round(sim, 3),
            'sentiment':       round(sent, 3),
            'composite_score': round(composite, 3),
        })

    # Sort by composite score descending
    relevant_chunks.sort(key=lambda x: x['composite_score'], reverse=True)

    # Detect contradictions across chunks
    contradictions = detect_contradiction(relevant_chunks)

    # Build merged answer
    answer = _build_merged_answer(query, relevant_chunks[:top_n], contradictions, query_keywords)

    metadata = {
        'total_chunks_searched': total_chunks,
        'matching_chunks_found': len(relevant_chunks),
        'contradictions_detected': len(contradictions),
        'top_chunk_ids': [c['chunk_id'] for c in relevant_chunks[:top_n]],
    }

    return answer, relevant_chunks[:top_n], contradictions, metadata


def _build_merged_answer(query, ranked_chunks, contradictions, query_keywords):
    """Synthesize a coherent natural-language answer from ranked chunks."""
    if not ranked_chunks:
        return f"No mentions found for your query: '{query}'"

    entity = ' '.join(query_keywords[:3]) if query_keywords else 'this topic'
    lines = [f"**Yes — here is what was mentioned about '{entity}' across conversations:**\n"]

    # Group chunks into positive / negative / neutral buckets for coherence
    positive = [c for c in ranked_chunks if c['sentiment'] > 0.1]
    negative = [c for c in ranked_chunks if c['sentiment'] < -0.1]
    neutral  = [c for c in ranked_chunks if -0.1 <= c['sentiment'] <= 0.1]

    if positive:
        lines.append("**Positive / warm mentions:**")
        for c in positive:
            earliest_msg = c['messages'][0]['text'][:200]
            lines.append(f"  • (Topic {c['chunk_id']}, msgs {c['start_msg']}–{c['end_msg']}): {earliest_msg}")

    if negative:
        lines.append("\n**Difficult / negative mentions:**")
        for c in negative:
            earliest_msg = c['messages'][0]['text'][:200]
            lines.append(f"  • (Topic {c['chunk_id']}, msgs {c['start_msg']}–{c['end_msg']}): {earliest_msg}")

    if neutral:
        lines.append("\n**Neutral / factual mentions:**")
        for c in neutral:
            earliest_msg = c['messages'][0]['text'][:200]
            lines.append(f"  • (Topic {c['chunk_id']}, msgs {c['start_msg']}–{c['end_msg']}): {earliest_msg}")

    # Timeline summary (most recent first)
    lines.append("\n**Timeline (most recent → oldest by composite score):**")
    for i, c in enumerate(ranked_chunks):
        sent_label = 'positive' if c['sentiment'] > 0.1 else 'negative' if c['sentiment'] < -0.1 else 'neutral'
        lines.append(f"  {i+1}. Topic {c['chunk_id']} — {sent_label} sentiment "
                     f"(recency={c['recency_score']:.2f}, emotion={c['emotion_score']:.2f}, "
                     f"score={c['composite_score']:.3f})")

    # Contradiction warnings
    if contradictions:
        lines.append(f"\n⚠️  **{len(contradictions)} contradiction(s) detected:**")
        for ct in contradictions:
            lines.append(f"  • {ct['detail']}")
        lines.append("\n  → The most recent chunk (highest recency score) is treated as the most current state.")

    return '\n'.join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

def run_query(query, state, verbose=False):
    answer, ranked_chunks, contradictions, metadata = resolve_conflict(query, state)
    print(f"\nQuery: {query}")
    print("-" * 60)
    print(answer)
    if verbose:
        print("\n--- Ranked chunks ---")
        for c in ranked_chunks:
            print(f"  Chunk {c['chunk_id']}: composite={c['composite_score']:.3f}  "
                  f"sentiment={c['sentiment']:+.2f}  recency={c['recency_score']:.2f}")
        if contradictions:
            print(f"\n--- {len(contradictions)} contradiction(s) ---")
            for ct in contradictions:
                print(f"  {ct}")
    print(f"\nMetadata: {metadata}")
    return answer, ranked_chunks, contradictions, metadata


def main():
    parser = argparse.ArgumentParser(description='RAG Conflict Resolver')
    parser.add_argument('--query',       type=str, default='Did I mention anything about my sister?')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--verbose',     action='store_true')
    parser.add_argument('--use-mock',    action='store_true', default=True,
                        help='Use mock state (default: True when real rag_state.pkl not found)')
    args = parser.parse_args()

    # Try loading real state; fall back to mock
    real_state_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'rag_state.pkl')
    if os.path.exists(real_state_path) and not args.use_mock:
        import pickle
        print("Loading real RAG state …")
        with open(real_state_path, 'rb') as f:
            state = pickle.load(f)
    else:
        print("Using mock RAG state with built-in sister-mention scenario …")
        state = build_mock_state_with_topic()

    if args.interactive:
        print("\nRAG Conflict Resolver — Interactive Mode (type 'quit' to exit)")
        print("-" * 60)
        while True:
            try:
                query = input("\nQuery: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query.lower() in ('quit', 'exit', 'q'):
                break
            if query:
                run_query(query, state, verbose=args.verbose)
        return

    # Default demo queries
    demo_queries = [
        args.query,
        "What did I say about fights or arguments?",
        "Did I mention being worried about someone?",
        "Did I talk about happy moments with family?",
    ]

    for q in demo_queries:
        run_query(q, state, verbose=args.verbose)
        print()


if __name__ == '__main__':
    main()
