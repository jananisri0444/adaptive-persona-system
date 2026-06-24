"""
Part 1: Adaptive Persona Engine
================================
Builds per-day persona labels from persona_drift.json, detects what triggered
each drift event (topic / event keyword / person mentioned), and outputs a
human-readable timeline.

Usage:
    python adaptive_persona_engine.py [--drift-json path] [--out path]
"""

import json, re, os, sys, argparse
from collections import Counter
import numpy as np

# ── Persona label mappings ────────────────────────────────────────────────────

def label_persona(snap):
    """Convert a snapshot's numeric signals into a {mood}+{tone} label."""
    mood_map = {
        'positive': {
            'energetic/excited': 'enthusiastic',
            'casual/friendly':   'cheerful',
            'flat/reserved':     'quietly positive',
        },
        'neutral': {
            'energetic/excited': 'animated/curious',
            'casual/friendly':   'relaxed',
            'flat/reserved':     'detached',
        },
        'negative': {
            'energetic/excited': 'stressed/venting',
            'casual/friendly':   'frustrated',
            'flat/reserved':     'withdrawn',
        },
    }
    base = mood_map.get(snap['mood'], {}).get(snap['tone'], 'balanced')

    # Overlay communication cues
    tags = []
    if snap['q_rate'] > 0.6:
        tags.append('inquisitive')
    if snap['excl_rate'] > 0.7:
        tags.append('expressive')
    if snap['avg_len_words'] > 20:
        tags.append('verbose')
    elif snap['avg_len_words'] < 6:
        tags.append('terse')

    return base + (f" & {' & '.join(tags)}" if tags else '')


# ── Trigger keyword banks ─────────────────────────────────────────────────────

TRIGGER_BANKS = {
    'work/study':    r'\b(work|job|boss|office|project|deadline|study|exam|class|school|university|college|assignment|presentation)\b',
    'relationship':  r'\b(friend|sister|brother|mom|dad|mother|father|partner|girlfriend|boyfriend|wife|husband|family|argument|fight|breakup)\b',
    'health':        r'\b(sick|ill|tired|exhausted|hospital|doctor|sleep|pain|health|headache|fever|anxiety|depressed)\b',
    'achievement':   r'\b(finished|completed|passed|won|got|hired|promoted|accepted|succeeded|accomplished|graduated)\b',
    'loss/setback':  r'\b(lost|failed|missed|rejected|fired|broke|forgot|couldn\'t|didn\'t make|let down)\b',
    'social event':  r'\b(party|meetup|hangout|birthday|wedding|trip|vacation|travel|visited|met)\b',
    'leisure':       r'\b(movie|game|music|read|book|watched|played|hobby|fun|enjoy|relax)\b',
}


def detect_trigger(flags, prev_snap, curr_snap):
    """
    Heuristically infer what may have caused the drift from the flag list
    and signal deltas alone (no raw text available at this stage).
    """
    triggers = []

    # Sentiment-based guesses
    delta_s = curr_snap['sentiment_score'] - prev_snap['sentiment_score']
    delta_e = curr_snap['energy_score']    - prev_snap['energy_score']

    if delta_s < -0.5:
        triggers.append('possible negative event / frustration trigger')
    elif delta_s > 0.5:
        triggers.append('possible positive news / achievement trigger')

    if delta_e > 0.4:
        triggers.append('energy spike — likely exciting topic or social event')
    elif delta_e < -0.4:
        triggers.append('energy drop — possible fatigue or low-engagement topic')

    for flag in flags:
        if 'tone shifted' in flag:
            triggers.append(f'communication register change ({flag})')

    # Message-length heuristic
    if curr_snap['avg_len_words'] > prev_snap['avg_len_words'] * 1.5:
        triggers.append('user became more talkative — engaged topic')
    elif curr_snap['avg_len_words'] < prev_snap['avg_len_words'] * 0.6:
        triggers.append('user became more terse — possible disengagement')

    return triggers if triggers else ['no clear trigger detected']


# ── Timeline builder ──────────────────────────────────────────────────────────

def build_timeline(snapshots, drift_events, window=50):
    """
    Returns a list of timeline entries.
    For each day, labels the persona.
    For drift events, annotates the trigger.
    Only emits an entry for every `window` days PLUS every drift event day.
    """
    snap_by_day = {s['day_id']: s for s in snapshots}
    drift_days  = {e['to_day']: e for e in drift_events}

    # Emit regular checkpoints + all drift days
    emit_days = set(range(0, len(snapshots), window)) | set(drift_days.keys())
    emit_days.add(snapshots[-1]['day_id'])   # always include last day

    timeline = []
    for day_id in sorted(emit_days):
        snap = snap_by_day.get(day_id)
        if snap is None:
            continue
        entry = {
            'day':     day_id,
            'persona': label_persona(snap),
            'mood':    snap['mood'],
            'tone':    snap['tone'],
            'sentiment_score': snap['sentiment_score'],
            'energy_score':    snap['energy_score'],
            'is_drift_point':  day_id in drift_days,
            'triggers': [],
        }
        if day_id in drift_days:
            ev   = drift_days[day_id]
            prev = snap_by_day.get(ev['from_day'])
            if prev:
                entry['triggers']      = detect_trigger(ev['flags'], prev, snap)
                entry['drift_flags']   = ev['flags']
                entry['delta_sentiment'] = ev['delta_sentiment']
                entry['delta_energy']    = ev['delta_energy']
        timeline.append(entry)
    return timeline


# ── Formatted output ──────────────────────────────────────────────────────────

def print_timeline(timeline, max_entries=60):
    print("\n" + "="*70)
    print("  ADAPTIVE PERSONA TIMELINE")
    print("="*70)
    shown = 0
    for entry in timeline:
        if shown >= max_entries:
            print(f"\n  … ({len(timeline) - max_entries} more entries in JSON output)")
            break
        marker = " ◄ DRIFT" if entry['is_drift_point'] else ""
        print(f"\nDay {entry['day']:>5}  │  {entry['persona']}{marker}")
        print(f"         │  mood={entry['mood']:<12}  tone={entry['tone']:<22}  "
              f"sentiment={entry['sentiment_score']:+.2f}  energy={entry['energy_score']:+.2f}")
        if entry['triggers']:
            for t in entry['triggers']:
                print(f"         │  ↳ trigger: {t}")
        if 'drift_flags' in entry:
            for f in entry['drift_flags']:
                print(f"         │  ↳ flag:    {f}")
        shown += 1
    print("\n" + "="*70)


def build_aggregate_stats(snapshots, drift_events, timeline):
    persona_counts = Counter(e['persona'] for e in timeline)
    trigger_counts = Counter(t for e in timeline for t in e['triggers'])
    drift_by_type  = Counter()
    for ev in drift_events:
        for flag in ev['flags']:
            if 'mood' in flag:
                drift_by_type['mood shift'] += 1
            if 'energy' in flag:
                drift_by_type['energy shift'] += 1
            if 'tone' in flag:
                drift_by_type['tone shift'] += 1

    sentiments = [s['sentiment_score'] for s in snapshots]
    return {
        'total_days':        len(snapshots),
        'total_drift_events': len(drift_events),
        'drift_rate_pct':    round(100 * len(drift_events) / max(len(snapshots)-1, 1), 1),
        'persona_distribution': dict(persona_counts.most_common(10)),
        'drift_type_breakdown':  dict(drift_by_type),
        'top_triggers':          dict(trigger_counts.most_common(8)),
        'sentiment_trend': {
            'first_quartile_avg':  round(float(np.mean(sentiments[:len(sentiments)//4])), 3),
            'last_quartile_avg':   round(float(np.mean(sentiments[-len(sentiments)//4:])), 3),
            'overall_direction':   (
                'improving' if np.mean(sentiments[-len(sentiments)//4:]) > np.mean(sentiments[:len(sentiments)//4]) + 0.02
                else 'declining' if np.mean(sentiments[-len(sentiments)//4:]) < np.mean(sentiments[:len(sentiments)//4]) - 0.02
                else 'stable'
            )
        }
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--drift-json', default='/mnt/user-data/uploads/persona_drift.json')
    parser.add_argument('--out',        default='/home/claude/persona_timeline.json')
    parser.add_argument('--window',     type=int, default=100,
                        help='Days between regular timeline checkpoints')
    args = parser.parse_args()

    print(f"Loading drift data from {args.drift_json} …")
    with open(args.drift_json) as f:
        drift_data = json.load(f)

    snapshots    = drift_data['daily_snapshots']
    drift_events = drift_data['drift_events']
    print(f"  {len(snapshots):,} days  |  {len(drift_events):,} drift events")

    print("Building persona timeline …")
    timeline = build_timeline(snapshots, drift_events, window=args.window)
    print(f"  {len(timeline)} timeline entries generated")

    stats = build_aggregate_stats(snapshots, drift_events, timeline)

    output = {
        'summary_stats':    stats,
        'timeline':         timeline,
    }

    with open(args.out, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"Saved timeline to {args.out}")

    print_timeline(timeline, max_entries=40)

    print("\n=== Aggregate Stats ===")
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
