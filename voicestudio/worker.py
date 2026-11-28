"""Heavy steps, each in its own process so the GPU memory is freed when it ends.

    python -m voicestudio.worker tts  job.json   VoxCPM2: one WAV per line, cloned from a reference (or a designed voice)
    python -m voicestudio.worker asr  <model> <16k mono wav> <language|auto> <out.json>   Whisper with timestamps
    python -m voicestudio.worker sep  <in.wav> <voice.wav> <background.wav>              Demucs: voice / music split
    python -m voicestudio.worker mix  plan.json                                          place lines, add background

Every step prints short status lines (OK <i>, ASRDONE, SEPDONE, MIXDONE) that the job runner reads.
"""
import json
import os
import sys
import wave
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')


# ---------------------------------------------------------------- text to speech
def _chars(text):
    return max(1, sum(1 for c in text if not c.isspace() and c not in '.,!?;:।،؟'))


def tts(path):
    """job = {"reference": wav, "design": {"control", "text"}?, "control": "", "prompt_text": "", "steps": 30, "cfg": 2.0,
              "lines": [{"text", "out"}]}"""
    job = json.loads(Path(path).read_text(encoding='utf-8'))
    import soundfile as sf
    from voxcpm import VoxCPM
    model = VoxCPM.from_pretrained(job.get('model') or 'openbmb/VoxCPM2', load_denoiser=False)
    sr = model.tts_model.sample_rate
    d = job.get('design')
    if d and not os.path.isfile(job['reference']):   # Voice Design: make the reference once from a description
        wav = model.generate(text='(' + d['control'] + ')' + d['text'], cfg_value=2.0, inference_timesteps=30)
        sf.write(job['reference'], wav, sr)
        print('DESIGNED', flush=True)
    extra = {'reference_wav_path': job['reference']}
    if job.get('prompt_text'):   # the sample's own words as a prompt as well: closest match to the original voice
        extra.update(prompt_wav_path=job['reference'], prompt_text=job['prompt_text'])

    def speak(text):
        if job.get('control') and not job.get('prompt_text'):
            text = '(' + job['control'].strip().strip('()') + ')' + text
        return model.generate(text=text, cfg_value=float(job.get('cfg', 2.0)), inference_timesteps=int(job.get('steps', 30)), **extra)

    def save(wav, out):
        sf.write(out + '.part.wav', wav, sr)
        os.replace(out + '.part.wav', out)

    rate = {}
    for i, ln in enumerate(job['lines']):
        try:
            wav = speak(ln['text'])
            save(wav, ln['out'])
            rate[i] = len(wav) / sr / _chars(ln['text'])
            print('OK', i, flush=True)
        except Exception as e:   # one bad line must not lose the others
            print('FAIL', i, repr(e)[:300], flush=True)
    # A line much longer than the others for its text usually has extra babble at the end: make it again (2 tries).
    if len(rate) >= 3:
        med = sorted(rate.values())[len(rate) // 2]
        for i, r in list(rate.items()):
            if r <= med * 1.45:
                continue
            best = r
            for _ in range(2):
                try:
                    wav = speak(job['lines'][i]['text'])
                except Exception:
                    continue
                rr = len(wav) / sr / _chars(job['lines'][i]['text'])
                if rr < best:
                    best = rr
                    save(wav, job['lines'][i]['out'])
                if best <= med * 1.3:
                    break
            print('REDO', i, f'{r / med:.2f}x -> {best / med:.2f}x', flush=True)
    print('ALLDONE', flush=True)


# ---------------------------------------------------------------- speech to text
def asr(model_id, wav_path, language, out_path):
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype, use_safetensors=True).to(device).eval()
    pipe = pipeline('automatic-speech-recognition', model=model, tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor, device=0 if device == 'cuda' else -1, torch_dtype=dtype)
    with wave.open(wav_path, 'rb') as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768
    kw = {'task': 'transcribe'}
    detected = ''
    if language not in ('', 'auto'):
        kw['language'] = detected = language
    else:
        try:   # detect from the first 30 seconds
            feats = processor(audio[:16000 * 30], sampling_rate=16000, return_tensors='pt').input_features.to(device, dtype)
            with torch.inference_mode():
                lid = model.detect_language(feats)
            detected = processor.tokenizer.decode(lid[0] if lid.dim() else lid).strip().strip('<|>')
        except Exception:
            detected = ''
    with torch.inference_mode():
        out = pipe({'raw': audio, 'sampling_rate': 16000}, chunk_length_s=30, batch_size=4, return_timestamps=True, generate_kwargs=kw)
    chunks, last, total = [], 0.0, len(audio) / 16000
    for c in out.get('chunks') or []:
        s, e = c.get('timestamp') or (None, None)
        s = last if s is None else float(s)
        e = min(total, s + 8) if e is None else float(e)
        if (c.get('text') or '').strip():
            chunks.append({'s': round(s, 2), 'e': round(max(e, s + 0.2), 2), 'text': c['text'].strip()})
        last = e
    if not chunks and (out.get('text') or '').strip():
        chunks = [{'s': 0.0, 'e': round(total, 2), 'text': out['text'].strip()}]
    Path(out_path).write_text(json.dumps({'language': detected, 'duration': round(total, 2), 'chunks': chunks}, ensure_ascii=False),
                              encoding='utf-8')
    print('ASRDONE', len(chunks), flush=True)


# ---------------------------------------------------------------- voice / music split
def sep(src, voice_out, bg_out):
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    x, sr = sf.read(src, dtype='float32', always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    m = get_model('htdemucs_ft')
    m.eval()
    t = torch.from_numpy(x.T.copy())
    ref = t.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        y = apply_model(m, ((t - mu) / sd)[None], device='cuda' if torch.cuda.is_available() else 'cpu',
                        shifts=1, split=True, overlap=0.25, progress=False)[0]
    y = y * sd + mu
    i = m.sources.index('vocals')
    sf.write(voice_out, y[i].numpy().T, sr)
    sf.write(bg_out, (y.sum(0) - y[i]).numpy().T, sr)
    print('SEPDONE', flush=True)


# ---------------------------------------------------------------- mix
def _read(path, sr):
    import numpy as np
    import soundfile as sf
    x, r = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(1)
    if r != sr:
        n = int(round(len(x) * sr / r))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype('float32')
    return x


def mix(plan_path):
    """plan = {"out", "sr", "duration", "lines": [{"file", "start"}], "background": wav|null, "voice_rms": float|null}"""
    import numpy as np
    import soundfile as sf
    p = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    sr = int(p.get('sr') or 48000)
    lines = [(float(ln['start']), _read(ln['file'], sr)) for ln in p['lines'] if os.path.isfile(ln['file'])]
    end = max([s + len(a) / sr for s, a in lines] + [float(p.get('duration') or 0)]) + 0.4
    voice = np.zeros(int(end * sr) + 1, 'float32')
    for s, a in lines:
        i = int(s * sr)
        voice[i:i + len(a)] += a[:len(voice) - i]
    act = np.abs(voice) > 1e-4
    if p.get('voice_rms') and act.any():   # as loud as the voice in the original recording
        voice *= float(p['voice_rms']) / max(float(np.sqrt(np.mean(voice[act] ** 2))), 1e-6)
    out = np.stack([voice, voice], 1)
    bg = p.get('background')
    if bg and os.path.isfile(bg):
        b, r = sf.read(bg, dtype='float32', always_2d=True)
        if b.shape[1] == 1:
            b = np.repeat(b, 2, 1)
        if r != sr:
            n = int(round(len(b) * sr / r))
            b = np.stack([np.interp(np.linspace(0, len(b) - 1, n), np.arange(len(b)), b[:, k]) for k in range(2)], 1).astype('float32')
        if len(b) < len(out):   # the new speech runs longer: keep the music going with a crossfaded loop
            loop = b[min(len(b) // 4, sr * 5):]
            xf = min(sr * 3, len(loop) // 4)
            while len(b) < len(out):
                ramp = np.linspace(0, 1, xf, dtype='float32')[:, None]
                b = np.concatenate([b[:-xf], b[-xf:] * (1 - ramp) + loop[:xf] * ramp, loop[xf:]])
        out += b[:len(out)]
    peak = float(np.abs(out).max())
    if peak > 0.98:
        out *= 0.98 / peak
    sf.write(p['out'], out, sr)
    print('MIXDONE', round(len(out) / sr, 2), flush=True)


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    {'tts': tts, 'asr': asr, 'sep': sep, 'mix': mix}[cmd](*args)
