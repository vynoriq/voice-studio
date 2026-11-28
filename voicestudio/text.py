"""Languages and sentence handling (pure Python, easy to test)."""
from __future__ import annotations

import re

# VoxCPM2 speaks these without a language tag. The third value tells the translator how to write it.
LANGS = [
    ('en', 'English', 'English'), ('es', 'Spanish (Spain)', 'Spanish (Spain)'),
    ('es-MX', 'Spanish (Latin America)', 'natural Latin-American Spanish'),
    ('hi', 'Hindi', 'Hindi in Devanagari script'), ('ur', 'Urdu (spoken)', 'Hindustani/Urdu, written in Devanagari script'),
    ('ar', 'Arabic', 'Arabic'), ('fr', 'French', 'French'), ('de', 'German', 'German'), ('it', 'Italian', 'Italian'),
    ('pt', 'Portuguese', 'Brazilian Portuguese'), ('ru', 'Russian', 'Russian'), ('tr', 'Turkish', 'Turkish'),
    ('id', 'Indonesian', 'Indonesian'), ('ms', 'Malay', 'Malay'), ('tl', 'Tagalog', 'Tagalog (Filipino)'),
    ('zh', 'Chinese', 'Simplified Chinese (Mandarin)'), ('ja', 'Japanese', 'Japanese'), ('ko', 'Korean', 'Korean'),
    ('th', 'Thai', 'Thai'), ('vi', 'Vietnamese', 'Vietnamese'), ('nl', 'Dutch', 'Dutch'), ('pl', 'Polish', 'Polish'),
    ('sv', 'Swedish', 'Swedish'), ('no', 'Norwegian', 'Norwegian'), ('da', 'Danish', 'Danish'), ('fi', 'Finnish', 'Finnish'),
    ('el', 'Greek', 'Greek'), ('he', 'Hebrew', 'Hebrew'), ('sw', 'Swahili', 'Swahili'),
]
LANG_BY = {c: (n, w) for c, n, w in LANGS}
# Whisper language codes for a "source language" choice. Spoken Urdu is transcribed as Hindi (same speech, Devanagari
# text), which the voice model reads best.
WHISPER = {'es-MX': 'es', 'ur': 'hi'}
END = r'[.!?।؟。！？]'


def split_sentences(text: str, short: int = 18, long: int = 280) -> list[str]:
    """Split text into sentences for speaking: tiny bits join the previous sentence, very long ones break at a comma."""
    text = re.sub(r'[ \t]+', ' ', str(text or '')).strip()
    parts = [s.strip() for para in re.split(r'\n+', text) for s in re.split(r'(?<=' + END + r')\s+', para.strip()) if s.strip()]
    out: list[str] = []
    for s in parts:
        if out and len(s) < short and len(out[-1]) < 220:
            out[-1] += ' ' + s
            continue
        while len(s) > long:
            cut = max(s.rfind(',', 0, long - 20), s.rfind(' ', 0, long - 20))
            cut = cut if cut > 80 else long - 20
            out.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        if s:
            out.append(s)
    return out


def sentences_from_chunks(chunks: list[dict]) -> list[dict]:
    """Whisper chunks [{s, e, text}] -> whole sentences with start/end times (time inside a chunk split by characters)."""
    pieces = []
    for c in chunks:
        parts = [x for x in re.split(r'(?<=' + END + r')\s+', str(c['text']).strip()) if x]
        total = sum(len(x) for x in parts) or 1
        t = float(c['s'])
        for x in parts:
            d = (float(c['e']) - float(c['s'])) * len(x) / total
            pieces.append({'s': t, 'e': t + d, 'text': x})
            t += d
    out: list[dict] = []
    for p in pieces:
        if out and not re.search(END + r'$', out[-1]['text']) and len(out[-1]['text']) < 240:
            out[-1]['text'] += ' ' + p['text']
            out[-1]['e'] = p['e']
        else:
            out.append(dict(p))
    for o in out:
        o['s'], o['e'] = round(o['s'], 2), round(o['e'], 2)
    return [o for o in out if o['text'].strip()]


def place_lines(sentences: list[dict], durations: list[float | None], min_gap: float = 0.45, max_gap: float = 0.9) -> list[dict]:
    """Start every new line where the original sentence started, at the voice's natural pace (never sped up).
    When a translation runs longer, later lines move back and keep a calm pause between sentences."""
    plan, end_prev = [], 0.0
    for i, (s, d) in enumerate(zip(sentences, durations)):
        if d is None:
            continue
        gap = min(max_gap, max(min_gap, s['s'] - (sentences[i - 1]['e'] if i else 0)))
        start = max(s['s'], end_prev + gap) if plan else s['s']
        plan.append({'i': i, 'start': round(start, 3)})
        end_prev = start + d
    return plan


def safe_name(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9]+', '', str(text or ''))[:24] or 'voice'
