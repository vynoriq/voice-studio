"""Files of Voice Studio, all in one folder (default ~/VynoriqVoiceStudio, or set VOICESTUDIO_HOME):

    settings.json          ffmpeg path, translator, quality
    voices/<id>/ref.wav    a cleaned voice sample (mono 48 kHz, max 30 s) + meta.json
    outputs/               finished audio and video, with index.json
    work/                  temporary files of running jobs
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

LOCK = threading.RLock()
DEFAULTS = {
    'ffmpeg': '',
    'translator': 'ollama',                  # ollama | openai | off
    'translator_url': 'http://127.0.0.1:11434',
    'translator_model': 'qwen3:8b',
    'translator_key': '',                    # only for OpenAI-compatible endpoints; stays on this computer
    'asr_model': 'openai/whisper-large-v3-turbo',
    'steps': 30,                             # VoxCPM quality (10 = fast draft)
}


def home() -> Path:
    env = os.environ.get('VOICESTUDIO_HOME')
    p = Path(env) if env else Path.home() / 'VynoriqVoiceStudio'
    for sub in ('', 'voices', 'outputs', 'work'):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.tmp-')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def settings() -> dict:
    s = dict(DEFAULTS)
    s.update({k: v for k, v in (read_json(home() / 'settings.json', {}) or {}).items() if k in DEFAULTS})
    return s


def save_settings(changes: dict) -> dict:
    with LOCK:
        cur = {k: v for k, v in (read_json(home() / 'settings.json', {}) or {}).items() if k in DEFAULTS}
        for k, v in changes.items():
            if k in DEFAULTS and not (k == 'translator_key' and v == '__keep__'):
                cur[k] = int(v) if isinstance(DEFAULTS[k], int) else str(v).strip()
        write_json(home() / 'settings.json', cur)
        if os.name != 'nt':
            os.chmod(home() / 'settings.json', 0o600)
    return settings()


def public_settings() -> dict:
    s = settings()
    s['translator_key'] = '__keep__' if s['translator_key'] else ''
    return s


def ffmpeg() -> str:
    c = settings()['ffmpeg']
    if c and Path(c).is_file():
        return c
    found = shutil.which('ffmpeg')
    if not found:
        raise RuntimeError('ffmpeg was not found. Install it (https://ffmpeg.org) or set its path in Settings.')
    return found


def stamp() -> str:
    return time.strftime('%Y-%m-%d %H:%M')


# ---------------------------------------------------------------- outputs index
def outputs() -> list:
    return read_json(home() / 'outputs' / 'index.json', []) or []


def add_output(rec: dict) -> None:
    with LOCK:
        write_json(home() / 'outputs' / 'index.json', ([rec] + outputs())[:200])


def delete_output(oid: str) -> None:
    with LOCK:
        rows = outputs()
        for r in rows:
            if r.get('id') == oid:
                for f in r.get('files', []):
                    p = (home() / 'outputs' / f).resolve()
                    if (home() / 'outputs').resolve() in p.parents:
                        p.unlink(missing_ok=True)
        write_json(home() / 'outputs' / 'index.json', [r for r in rows if r.get('id') != oid])
