# NeuroscribeAI — Intelligent Meeting Assistant

Prosody-aware meeting-intelligence system. Records Google Meet / Zoom calls,
transcribes them, adds speaker diarization, intent detection and prosody
(pitch / energy / emotion / urgency) analysis, produces an LLM summary with
action items, caches derived features in an encrypted local vault, and exposes
a chatbot over the results — all driven from a Tkinter desktop UI.

## Architecture

```
Meeting URL ──Selenium──▶ browser joins call
                 │
   screen (OpenCV) + system audio (sounddevice) ──MoviePy──▶ recordings/<platform>_<ts>_final.mp4
                 │
     ┌───────────┼─────────────────────────────┐
     ▼           ▼                             ▼
 Groq Whisper    Deepgram nova-3         prosody_extraction_2.py
 (large-v3)      (diarization + intents) (Whisper + WhisperX + Praat + Librosa + TextBlob)
     │           │                             │
     └───────────┴───────────┬─────────────────┘
                             ▼
     features ──▶ SecureFeatureVault (AES-256-GCM encrypted cache, keyed by meeting id)
                             ▼
             recordings/<stem>_complete_analysis.txt
                             ▼
                 Groq llama-3.1-8b ──▶ summary + to-do list
                             ▼
             MeetingChatbot (Groq llama-3.3-70b) answers questions
```

### Tech stack by layer

| Layer | Module(s) | Tech |
|---|---|---|
| Desktop UI / orchestrator | `app.py` | Tkinter, threading |
| Meeting capture | `meet3.py` | Selenium, PyAutoGUI, OpenCV, sounddevice, soundfile, MoviePy, FFmpeg |
| ASR | `Transcript.py` | Groq API `whisper-large-v3`, pydub (chunking) |
| Prosody | `prosody_extraction_2.py` | Whisper + WhisperX (word alignment), Praat/Parselmouth, Librosa, TextBlob, regex lexicons |
| Diarization + intent | `DeepgramProcessor` in `app.py` | `deepgram-sdk==2.12.0`, model `nova-3` |
| Summarization | `summarize_transcript.py` | Groq `llama-3.1-8b-instant` |
| Chatbot | `meeting_chatbot.py` (shared) + `bot4.py`, `bot_UI.py`, `desktop_chatbot_tkinter*.py` | Groq `llama-3.3-70b-versatile` |
| Encrypted cache | `secure_lfv.py` | `cryptography` AES-256-GCM, PBKDF2-HMAC-SHA256 |
| Evaluation | `evaluation_suite.py`, `run_evaluation.py`, `signal_quality_eval.py` | WER/CER, SciPy, LLM-as-judge |

External APIs: **Groq** (`api.groq.com`) and **Deepgram** (`api.deepgram.com`).
Everything else (Praat/Librosa signal analysis, the feature vault) runs locally.

## Setup

Requires **Python 3.11** and **FFmpeg** on `PATH`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Unix)
pip install -r requirements.txt
python -m textblob.download_corpora

cp .env.example .env              # then edit .env with your own keys
```

### Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | **required** — LLM + Whisper ASR |
| `DEEPGRAM_API_KEY` | optional — diarization + intent (disabled if absent) |
| `LFV_PASSWORD` | optional — password for the encrypted feature vault |
| `ENABLE_LFV_CACHE` | optional — `true`/`false` |
| `NEUROSCRIBE_RECORDINGS_DIR` | optional — override the recordings/transcripts folder |
| `CHROME_PROFILE_PATH` | optional — Chrome profile for a logged-in recorder session |

> The `.env` file is git-ignored. Never commit real credentials.

## Usage

```bash
python app.py            # full desktop app (record / upload / analyse / chat)
python bot4.py           # terminal chatbot over ./recordings
python bot_UI.py         # Flask web chatbot  (FLASK_DEBUG=1 for debug mode)
python run_evaluation.py # evaluate the most recent processed meeting
```

## Tests

```bash
pip install numpy cryptography
python tests/test_lfv.py   # Secure Feature Vault: store, retrieve, integrity check, delete, key export
python tests/test_paths.py # paths.py: default and NEUROSCRIBE_RECORDINGS_DIR resolution, incl. Windows separators
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs this on every push and pull request,
along with a byte-compile and a `ruff` syntax check.

## Troubleshooting & platform notes

### FFmpeg not on `PATH`

Recording doesn't need FFmpeg on `PATH`, because MoviePy uses the FFmpeg binary bundled
with `imageio-ffmpeg`. Analysis does need it, in three places:

- pydub chunking in `Transcript.py` prints `Couldn't find ffmpeg or avconv` and then
  fails with `FileNotFoundError` on any file that isn't WAV.
- Whisper and WhisperX call `ffmpeg` to load audio.
- `prosody_extraction_2.py` calls `ffmpeg` to turn a video into a 16 kHz mono mp3.

`app.py` runs the prosody script as a subprocess, so in the desktop app a missing FFmpeg
shows up only as `⚠️ No prosody data generated`.

To fix it, install FFmpeg (`winget install Gyan.FFmpeg`, `brew install ffmpeg` or
`apt install ffmpeg`), open a new terminal, and check that `ffmpeg -version` runs.

### Chrome and Selenium (meeting recorder)

- `meet3.py` drives **Google Chrome**, so Chrome must be installed. Selenium 4.38 includes
  Selenium Manager, which downloads a matching ChromeDriver on the first run. That first run
  needs internet access. When offline or behind a proxy, put a `chromedriver` whose major
  version matches Chrome on `PATH`.
- If `CHROME_PROFILE_PATH` is set, close every Chrome window that uses that profile first.
  Otherwise Chrome fails with `user data directory is already in use`.
- `headless=True` starts a virtual display with PyVirtualDisplay, which needs Xvfb and works
  only on Linux. On Windows and macOS, leave `headless=False`.

### `LFV_PASSWORD` unset with the cache on

No code reads `ENABLE_LFV_CACHE` yet, so the feature cache is always on. If `LFV_PASSWORD` is
empty, the first run generates a random AES-256 key and writes it in plain form to
`secure_vault/.master_key`. A password-derived key is stored in the same file. Either way:

- Anyone who can read `secure_vault/` can decrypt the cache. On Windows, the `chmod 0o600`
  doesn't restrict access, so keep the folder out of shared drives and backups.
- Once `.master_key` exists, setting `LFV_PASSWORD` has no effect. To switch to a password,
  clear the vault (**Clear Cache** in the app's Secure Feature Vault panel, or delete
  `secure_vault/` while the app is closed). Then restart the app before analysing anything:
  until the restart it keeps the old key in memory, and anything it caches can't be read later.
- If `.master_key` is deleted or lost, the cached features can't be decrypted. They are
  recomputed the next time a meeting is analysed. To move the cache to another machine,
  use **Export Key**.

### Recording consent

Tell everyone in the meeting before you record it, and check that recording is legal where
each participant is.

## Repository

<https://github.com/anishkaagarwal/neuroscribe>

## Notes

<img width="960" height="564" alt="image" src="https://github.com/user-attachments/assets/8bc010a6-9454-46a8-8891-eae66a4e616e" />


- `Transcript/Transcript.py` is a legacy duplicate of `Transcript.py`; prefer the latter.
- The `evaluation_suite.py` overall score is the plain mean of the available
  dimension scores (0–100), no manual adjustments.
- No secrets, generated media, `recordings/`, `secure_vault/`, or virtualenvs
  are tracked — see `.gitignore`.

<!-- minor doc update -->
