"""The two jobs: Speak (text -> voice) and Dub (audio or video -> the same words, or a translation, in another voice).

One job runs at a time in a background thread; the screen polls status().
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import store, translate, voices
from .text import LANG_BY, WHISPER, place_lines, safe_name, sentences_from_chunks, split_sentences

CREATE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
TRIM = ('silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.04,areverse,'
        'silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.06,areverse')
VIDEO = ('.mp4', '.mov', '.mkv', '.webm')
MAX_TEXT = 20000

_lock = threading.Lock()
_state: dict = {'id': None, 'status': 'idle', 'message': '', 'progress': 0, 'result': None, 'error': ''}
_cancel = threading.Event()


class Cancelled(Exception):
    pass


def status() -> dict:
    return dict(_state)


def _say(msg: str, progress: float | None = None) -> None:
    _state['message'] = msg
    if progress is not None:
        _state['progress'] = round(progress * 100, 1)
    if _cancel.is_set():
        raise Cancelled()


def cancel() -> None:
    _cancel.set()


def _start(fn, params: dict) -> dict:
    if not _lock.acquire(blocking=False):
        raise ValueError('Another job is running. Wait for it or cancel it.')
    _cancel.clear()
    jid = uuid.uuid4().hex[:10]
    _state.update(id=jid, status='running', message='Starting ...', progress=0, result=None, error='')

    def run():
        work = store.home() / 'work' / jid
        work.mkdir(parents=True, exist_ok=True)
        try:
            _state['result'] = fn(work, params)
            _state.update(status='done', message='Ready', progress=100)
        except Cancelled:
            _state.update(status='cancelled', message='Cancelled')
        except Exception as e:
            _state.update(status='failed', error=str(e)[:500], message='Failed')
        finally:
            shutil.rmtree(work, ignore_errors=True)
            _lock.release()
    threading.Thread(target=run, daemon=True).start()
    return {'id': jid}


# ---------------------------------------------------------------- helpers
def _run(cmd, timeout=900):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout, creationflags=CREATE)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or b'').decode('utf-8', 'replace')[-600:])
    return r


def _worker(args, work: Path, on_line=None, timeout=4 * 3600):
    """Run a worker step, stream its output to work/log.txt, stop it on Cancel."""
    proc = subprocess.Popen([sys.executable, '-m', 'voicestudio.worker', *map(str, args)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parents[1]), creationflags=CREATE)
    tail = []
    t0 = time.time()
    with open(work / 'log.txt', 'a', encoding='utf-8') as lf:
        for raw in proc.stdout:
            line = raw.decode('utf-8', 'replace').rstrip()
            if 'it/s]' in line or 's/it]' in line:
                continue
            lf.write(line + '\n')
            tail = (tail + [line])[-8:]
            if on_line and line.startswith(('OK ', 'FAIL ')):
                on_line()
            if _cancel.is_set() or time.time() - t0 > timeout:
                proc.kill()
                break
    proc.wait(timeout=60)
    if _cancel.is_set():
        raise Cancelled()
    if proc.returncode != 0:
        raise RuntimeError('A processing step failed: ' + ' | '.join(tail)[-400:])


def _duration(ff, path) -> float:
    r = subprocess.run([ff, '-hide_banner', '-i', str(path)], capture_output=True, creationflags=CREATE)
    m = re.search(rb'Duration: (\d+):(\d+):([\d.]+)', r.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def _tts(texts, vid, work, label, p0, p1, fast):
    cfg = store.settings()
    outs = [work / f'line{i:04d}.wav' for i in range(len(texts))]
    job = {**voices.tts_job(vid), 'steps': 10 if fast else int(cfg['steps']), 'cfg': 2.0,
           'lines': [{'text': t, 'out': str(o)} for t, o in zip(texts, outs) if t.strip()]}
    (work / 'tts.json').write_text(json.dumps(job, ensure_ascii=False), encoding='utf-8')
    n, done = len(job['lines']), [0]
    _say(f'{label}0/{n} sentences (the model loads first, about a minute)', p0)

    def tick():
        done[0] += 1
        _say(f'{label}{done[0]}/{n} sentences', p0 + (p1 - p0) * done[0] / max(1, n))
    _worker(['tts', work / 'tts.json'], work, tick)
    got = [o if o.is_file() and o.stat().st_size > 2000 else None for o in outs]
    if not any(got):
        raise RuntimeError('No voice was made. See the log in the job folder.')
    return got


def _finish(work, wav, kind, p, extra=(), meta=None):
    ff = store.ffmpeg()
    v = voices.get(p['voice'])
    base = f"{time.strftime('%Y%m%d-%H%M%S')}_{safe_name(v['name'])}_{p['language']}"
    outd = store.home() / 'outputs'
    files = []
    for f in extra:
        dst = outd / (base + Path(f).suffix)
        shutil.move(str(f), str(dst))
        files.append(dst.name)
    _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(wav), '-b:a', '192k', str(outd / (base + '.mp3'))])
    _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(wav), '-ar', '48000', str(outd / (base + '.wav'))])
    files += [base + '.mp3', base + '.wav']
    rec = {'id': base, 'kind': kind, 'voice': v['name'], 'language': LANG_BY[p['language']][0], 'files': files,
           'duration': round(_duration(ff, outd / (base + '.wav')), 1), 'created': store.stamp(), **(meta or {})}
    store.add_output(rec)
    return rec


# ---------------------------------------------------------------- speak
def speak(body: dict) -> dict:
    text = str(body.get('text') or '').strip()
    if len(text) < 2:
        raise ValueError('Write some text first.')
    if len(text) > MAX_TEXT:
        raise ValueError(f'Keep the text under {MAX_TEXT} characters.')
    p = {'voice': voices.get(str(body.get('voice') or ''))['id'], 'language': body.get('language') if body.get('language') in LANG_BY else 'en',
         'text': text, 'translate': body.get('translate') is True, 'fast': body.get('fast') is True}
    return _start(_speak, p)


def _speak(work: Path, p: dict):
    ff = store.ffmpeg()
    lines = split_sentences(p['text'])
    if p['translate']:
        _say('Translating ...', 0.05)
        lines = translate.translate_lines(store.settings(), lines, p['language'], lambda m: _say(m, 0.1))
    outs = _tts(lines, p['voice'], work, 'Speaking: ', 0.15, 0.95, p['fast'])
    parts = []
    for i, o in enumerate(outs):
        if o:
            t = work / f'trim{i:04d}.wav'
            _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(o), '-af', TRIM, '-ar', '48000', '-ac', '1', str(t)])
            parts.append(t)
    gap = work / 'gap.wav'
    _run([ff, '-hide_banner', '-nostdin', '-y', '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=mono', '-t', '0.35', str(gap)])
    lst = work / 'list.txt'
    lst.write_text(''.join(f"file '{x.as_posix()}'\nfile '{gap.as_posix()}'\n" for x in parts), encoding='utf-8')
    joined = work / 'joined.wav'
    _run([ff, '-hide_banner', '-nostdin', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst), '-af', 'loudnorm=I=-16:TP=-1.5:LRA=9',
          '-ar', '48000', str(joined)])
    return _finish(work, joined, 'speak', p, meta={'text': ' '.join(lines)[:400]})


# ---------------------------------------------------------------- dub
def dub(body: dict) -> dict:
    src = store.home() / 'work' / 'uploads' / str(body.get('upload') or '')
    if not re.fullmatch(r'[a-f0-9]{16}\.\w{2,5}', src.name) or not src.is_file():
        raise ValueError('Upload an audio or video file first.')
    source = body.get('source') if body.get('source') in LANG_BY else 'auto'
    p = {'voice': voices.get(str(body.get('voice') or ''))['id'], 'language': body.get('language') if body.get('language') in LANG_BY else 'en',
         'source': source, 'media': str(src), 'name': str(body.get('name') or src.name)[:80],
         'translate': body.get('translate') is not False, 'keep_bg': body.get('keep_bg') is not False, 'fast': body.get('fast') is True}
    return _start(_dub, p)


def _dub(work: Path, p: dict):
    ff, cfg = store.ffmpeg(), store.settings()
    src = Path(p['media'])
    has_video = src.suffix.lower() in VIDEO
    dur = _duration(ff, src)
    a16, a44 = work / 'a16.wav', work / 'a44.wav'
    _say('1/5 Preparing the audio ...', 0.02)
    _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(src), '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(a16)])
    _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(src), '-vn', '-ac', '2', '-ar', '44100', str(a44)])
    has_video = has_video and b'Video:' in subprocess.run([ff, '-hide_banner', '-i', str(src)], capture_output=True,
                                                            creationflags=CREATE).stderr

    _say('2/5 Listening (Whisper) ...', 0.05)
    lang = WHISPER.get(p['source'], p['source'])
    _worker(['asr', cfg['asr_model'], a16, lang if p['source'] != 'auto' else 'auto', work / 'asr.json'], work)
    asr = json.loads((work / 'asr.json').read_text(encoding='utf-8'))
    sents = sentences_from_chunks(asr['chunks'])
    if not sents:
        raise RuntimeError('No speech was found in the recording.')
    texts = [s['text'] for s in sents]

    target = WHISPER.get(p['language'], p['language']).split('-')[0]
    same = (asr.get('language') or '') == target
    if p['translate'] and not same:
        _say(f'3/5 Translating to {LANG_BY[p["language"]][0]} ...', 0.12)
        texts = translate.translate_lines(cfg, texts, p['language'], lambda m: _say('3/5 ' + m, 0.15))
    (work / 'script.json').write_text(json.dumps([{**s, 'out': t} for s, t in zip(sents, texts)], ensure_ascii=False, indent=0),
                                      encoding='utf-8')

    bg = None
    if p['keep_bg']:
        _say('4/5 Separating the old voice from the music (Demucs) ...', 0.2)
        try:
            _worker(['sep', a44, work / 'orig_voice.wav', work / 'orig_bg.wav'], work)
            bg = work / 'orig_bg.wav'
        except Cancelled:
            raise
        except Exception:
            bg = None   # keep going without the background

    outs = _tts(texts, p['voice'], work, '5/5 New voice: ', 0.25, 0.9, p['fast'])
    _say('Matching the timing and mixing ...', 0.92)
    trimmed = []
    for i, o in enumerate(outs):
        if not o:
            trimmed.append(None)
            continue
        t = work / f'fit{i:04d}.wav'
        _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(o), '-af', TRIM, '-ar', '48000', '-ac', '1', str(t)])
        trimmed.append(t)
    plan = place_lines(sents, [_duration(ff, t) if t else None for t in trimmed])
    rms = None
    if (work / 'orig_voice.wav').is_file():
        r = subprocess.run([ff, '-hide_banner', '-nostdin', '-i', str(work / 'orig_voice.wav'), '-af', 'astats=metadata=0:measure_overall=RMS_level',
                            '-f', 'null', '-'], capture_output=True, timeout=300, creationflags=CREATE)
        m = re.findall(r'RMS level dB:\s*(-?[\d.]+)', r.stderr.decode('utf-8', 'replace'))
        rms = 10 ** (float(m[-1]) / 20) * 1.6 if m else None   # speech-only RMS is higher than the whole track's
    (work / 'mix.json').write_text(json.dumps({'out': str(work / 'mixed.wav'), 'sr': 48000, 'duration': dur, 'voice_rms': rms,
                                               'background': str(bg) if bg else None,
                                               'lines': [{'file': str(trimmed[x['i']]), 'start': x['start']} for x in plan]}),
                                   encoding='utf-8')
    _worker(['mix', work / 'mix.json'], work)
    final = work / 'final.wav'
    _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(work / 'mixed.wav'), '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-ar', '48000', str(final)])
    extra = []
    if has_video:
        _say('Putting the new voice on the video ...', 0.97)
        vout = work / 'dubbed.mp4'
        _run([ff, '-hide_banner', '-nostdin', '-y', '-i', str(src), '-i', str(final), '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy',
              '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(vout)], 1800)
        extra.append(vout)
    rec = _finish(work, final, 'dub', p, extra, {'source': p['name'], 'sentences': len(plan), 'translated': p['translate'] and not same})
    try:
        Path(p['media']).unlink()
    except OSError:
        pass
    return rec
