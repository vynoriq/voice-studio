"""Voices: clone from a sample, or design one from a description.

Clone only your own voice, or a voice whose owner has given you permission. Adding a sample needs
an explicit "I have the right to use this voice" tick.
A designed voice is made by the model from a text description, so it is nobody's real voice.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import uuid
from pathlib import Path

from . import store

AUDIO = ('.wav', '.mp3', '.m4a', '.ogg', '.opus', '.webm', '.flac', '.aac', '.mp4')
CLEAN = ('highpass=f=70,afftdn=nr=10:nf=-45,silenceremove=start_periods=1:start_threshold=-45dB,'
         'areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,loudnorm=I=-18:TP=-2:LRA=7')
CREATE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
DESIGN_TEXT = ('Have you ever noticed how the strongest trees grow slowly? Their roots go deep before anyone can see them. '
               'And life works exactly the same way.')


def _dir() -> Path:
    return store.home() / 'voices'


def _id(vid: str) -> str:
    if not re.fullmatch(r'[a-f0-9]{12}', str(vid or '')):
        raise ValueError('Unknown voice.')
    return vid


def list_voices() -> list[dict]:
    out = []
    for d in sorted(_dir().iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        m = store.read_json(d / 'meta.json')
        if not m:
            continue
        out.append({'id': d.name, **m, 'ready': (d / 'ref.wav').is_file()})
    return out


def get(vid: str) -> dict:
    d = _dir() / _id(vid)
    m = store.read_json(d / 'meta.json')
    if not m:
        raise ValueError('Unknown voice.')
    return {'id': vid, **m, 'ref': str(d / 'ref.wav'), 'ready': (d / 'ref.wav').is_file()}


def _probe_seconds(ff: str, path: Path) -> float:
    r = subprocess.run([ff, '-hide_banner', '-i', str(path)], capture_output=True, creationflags=CREATE)
    m = re.search(rb'Duration: (\d+):(\d+):([\d.]+)', r.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def add_clone(name: str, sample: Path, consent: bool, control: str = '', words: str = '') -> dict:
    name = re.sub(r'\s+', ' ', str(name or '')).strip()[:40]
    if len(name) < 2:
        raise ValueError('Give the voice a name.')
    if consent is not True:
        raise ValueError('Tick the box: clone only your own voice or one you have permission to use.')
    if Path(sample).suffix.lower() not in AUDIO:
        raise ValueError('Use an audio file: WAV, MP3, M4A, OGG, WEBM or MP4.')
    vid = uuid.uuid4().hex[:12]
    d = _dir() / vid
    d.mkdir(parents=True)
    ff = store.ffmpeg()
    subprocess.run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(sample), '-vn', '-af', CLEAN, '-t', '30', '-ac', '1', '-ar', '48000',
                    str(d / 'ref.wav')], capture_output=True, timeout=300, creationflags=CREATE)
    secs = _probe_seconds(ff, d / 'ref.wav') if (d / 'ref.wav').is_file() else 0
    if secs < 5:
        shutil.rmtree(d, ignore_errors=True)
        raise ValueError('The sample needs at least 5 seconds of clear speech (best: 15-30 s, one person, no music).')
    meta = {'name': name, 'kind': 'clone', 'control': str(control or '').strip()[:300], 'words': str(words or '').strip()[:600],
            'seconds': round(secs, 1), 'created': store.stamp()}
    store.write_json(d / 'meta.json', meta)
    return {'id': vid, **meta}


def add_design(name: str, description: str) -> dict:
    """The reference audio is made by the first job that uses this voice (it needs the model loaded)."""
    name = re.sub(r'\s+', ' ', str(name or '')).strip()[:40]
    description = re.sub(r'\s+', ' ', str(description or '')).strip()[:300]
    if len(name) < 2 or len(description) < 10:
        raise ValueError('Give the voice a name and describe it (age, tone, accent, pace).')
    vid = uuid.uuid4().hex[:12]
    (_dir() / vid).mkdir(parents=True)
    meta = {'name': name, 'kind': 'design', 'control': description, 'words': '', 'created': store.stamp()}
    store.write_json(_dir() / vid / 'meta.json', meta)
    return {'id': vid, **meta}


def update(vid: str, name: str | None = None, control: str | None = None) -> None:
    d = _dir() / _id(vid)
    m = store.read_json(d / 'meta.json', {})
    if name and name.strip():
        m['name'] = name.strip()[:40]
    if control is not None and m.get('kind') == 'clone':
        m['control'] = control.strip()[:300]
    store.write_json(d / 'meta.json', m)


def delete(vid: str) -> None:
    shutil.rmtree(_dir() / _id(vid), ignore_errors=True)


def tts_job(vid: str) -> dict:
    """The voice part of a worker job."""
    v = get(vid)
    job = {'reference': v['ref']}
    if v.get('kind') == 'design':
        job['design'] = {'control': v['control'], 'text': DESIGN_TEXT}
    else:
        job['control'] = v.get('control', '')
        job['prompt_text'] = v.get('words', '')
    return job

