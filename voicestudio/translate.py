"""Translate sentences with a language model, keeping exactly one output line per input line.

ollama: a local model (free, private). openai: any OpenAI-compatible chat endpoint.
"""
from __future__ import annotations

import json
import re
import urllib.request

from .text import LANG_BY


def _post(url: str, payload: dict, key: str = '', timeout: int = 600) -> dict:
    h = {'Content-Type': 'application/json'}
    if key:
        h['Authorization'] = 'Bearer ' + key
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask(cfg: dict, prompt: str, json_mode: bool = True, post=_post) -> str:
    url = cfg['translator_url'].rstrip('/')
    if cfg['translator'] == 'ollama':
        p = {'model': cfg['translator_model'], 'stream': False, 'think': False, 'messages': [{'role': 'user', 'content': prompt}],
             'options': {'temperature': 0.2, 'num_ctx': 8192}}
        if json_mode:
            p['format'] = 'json'
        txt = (post(url + '/api/chat', p).get('message') or {}).get('content') or ''
    elif cfg['translator'] == 'openai':
        r = post(url + '/chat/completions', {'model': cfg['translator_model'], 'temperature': 0.2,
                                             'messages': [{'role': 'user', 'content': prompt}]}, cfg.get('translator_key', ''))
        txt = ((r.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
    else:
        raise RuntimeError('Translation is off. Choose a translator in Settings.')
    return re.sub(r'(?s)<think>.*?</think>', '', txt).strip()


def _lines(txt: str):
    m = re.search(r'\{.*\}', txt, re.S)
    data = json.loads(m.group(0) if m else txt)
    return data.get('lines') if isinstance(data, dict) else data


def translate_lines(cfg: dict, lines: list[str], target: str, say=None, post=_post, step: int = 20) -> list[str]:
    lang = LANG_BY.get(target, (target, target))[1]
    out: list[str] = []
    for k in range(0, len(lines), step):
        batch = lines[k:k + step]
        if say:
            say(f'Translating {min(len(lines), k + step)}/{len(lines)} sentences')
        prompt = ('Translate every line into ' + lang + '. Write natural, fluent SPOKEN ' + lang + ' for a voice-over, '
                  'about the same length as the original; do not add or explain anything. Keep names, but spell them the '
                  'way a ' + lang + ' speaker reads them aloud. Answer ONLY with JSON {"lines": [...]} with exactly '
                  + str(len(batch)) + ' strings in the same order.\n\n' + json.dumps({'lines': batch}, ensure_ascii=False))
        got = None
        for _ in range(2):
            try:
                cand = _lines(ask(cfg, prompt, post=post))
                if isinstance(cand, list) and len(cand) == len(batch) and all(isinstance(x, str) for x in cand):
                    got = [x.strip() for x in cand]
                    break
            except Exception:
                continue
        if got is None:   # one at a time: slower, but the count always matches
            got = []
            for s in batch:
                try:
                    got.append(ask(cfg, 'Translate into ' + lang + ' for a voice-over. Answer with the translation only.\n\n' + s,
                                   json_mode=False, post=post).strip().strip('"'))
                except Exception:
                    got.append(s)
        out.extend(got)
    return out
