# Vynoriq Voice Studio

**Turn text into speech in a cloned or designed voice, and dub audio and video into 29 languages. It's free, open source, and runs on your own PC.**

A free, private alternative to paid voice and dubbing services, for the everyday jobs: a voice-over for a video, a long text read aloud, or your video in another language with the background music kept.

![Voice Studio](docs/studio.jpg)

- **Nothing leaves your computer.** Voice model, speech-to-text, music separation and (with Ollama) translation all run locally on `127.0.0.1`.
- **Your voice, or a new one.** Clone from a 15–30 second recording of your own voice, or describe a voice ("a calm, warm narrator") and the model designs one that belongs to nobody.
- **Real dubbing, not just text-to-speech.** It finds every sentence and its timing, translates it, speaks it where the original started, and keeps the music and sound effects. You get the dubbed video back.
- **Natural pace.** Lines are never sped up to fit. A longer translation keeps calm pauses, and the music keeps playing underneath.

## What it does

| Tab | What you get |
| --- | --- |
| **Text to voice** | Paste any length of text. It is split into sentences, optionally translated, spoken in the chosen voice, then joined with natural pauses and loudness-normalised. MP3 and WAV. |
| **Dub audio / video** | Drop a voice note, audio or video. [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) writes down what is said with timings. The translator turns it into the new language. [Demucs](https://github.com/adefossez/demucs) separates the old voice from the music. The new voice speaks each sentence at its original time, at the original loudness, over the kept background. You get MP3, WAV and an MP4 with the new audio. |
| **Voices** | Clone from a sample (cleaned, de-noised and trimmed for you). This needs a consent tick. Or design a voice from a description. Listen to every sample. |
| **Settings** | Translator: local [Ollama](https://ollama.com) or any OpenAI-compatible endpoint. Speech model, quality steps, ffmpeg path. |

![Voices](docs/voices.jpg)

Speech uses [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (Apache-2.0). It speaks 30 languages without a language tag and supports cloning, voice design and delivery hints such as "slow and warm". Lines that come out much longer than the others, a sign of extra babble, are made again automatically.

## Start

You need **Python 3.10–3.12**, **[FFmpeg](https://ffmpeg.org/download.html)** on your PATH, and an **NVIDIA GPU with about 8 GB of VRAM** for comfortable speed. The CPU works, but slowly.

**Windows:** double-click `START_WINDOWS.bat`. The first start installs PyTorch with CUDA and the models' Python packages into `.venv` (several GB), then opens `http://127.0.0.1:3220`. Models download from Hugging Face the first time they are used.

**Any system:**

```bash
python -m venv .venv
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124   # or the CPU build
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m voicestudio            # opens http://127.0.0.1:3220
```

For translation, install [Ollama](https://ollama.com) and run `ollama pull qwen3:8b`, or set an OpenAI-compatible endpoint in Settings. Without a translator you can still speak and dub in the same language.

## Use voices responsibly

- Clone **only your own voice**, or a voice whose owner has given you permission. The app asks you to confirm this for every sample.
- Don't use cloned voices to deceive, impersonate, or get around a voice-based security check.
- Dub only content you have the rights to, and label AI voices where the platform or the law asks you to.
- Designed voices are generated from a description and are not copies of a real person.

## Files

Everything lives in `~/VynoriqVoiceStudio`. Set `VOICESTUDIO_HOME` to move it.

```text
voices/<id>/ref.wav, meta.json   your voices
outputs/                         finished MP3 / WAV / MP4 and index.json
work/                            temporary files (cleaned after every job)
settings.json                    settings (an API key, if you set one, stays here on your PC)
```

## Develop

```bash
python -m unittest discover -s tests -v      # no GPU, models or network needed
```

| File | Job |
| --- | --- |
| `voicestudio/jobs.py` | the Speak and Dub pipelines, progress, cancel |
| `voicestudio/worker.py` | heavy steps in their own process: VoxCPM2, Whisper, Demucs, mix |
| `voicestudio/text.py` | languages, sentence splitting, timing of dubbed lines |
| `voicestudio/translate.py` | translation that always keeps one line per sentence |
| `voicestudio/voices.py` | clone and design voices |
| `voicestudio/server.py`, `web/index.html` | the local screen |

## Licence

MIT. The models are downloaded separately under their own licences: VoxCPM2 (Apache-2.0), Whisper (MIT), Demucs (MIT). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Made by [Vynoriq](https://vynoriq.com). More free tools: [github.com/vynoriq](https://github.com/vynoriq).
