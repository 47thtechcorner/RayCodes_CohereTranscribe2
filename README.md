<div align="center">
  <a href="https://youtu.be/1gHYURC89JI">
    <img src="https://img.youtube.com/vi/1gHYURC89JI/0.jpg" alt="Cohere Transcribe 2.0: 450M Speech AI Beats Whisper Large-v3! (4.39% WER)">
  </a>
  <h3>📺 <a href="https://youtu.be/1gHYURC89JI">Watch the full tutorial on YouTube</a></h3>
</div>

# Cohere Transcribe 2.0 — Local 10ms Speech & Alignment Suite

![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)
![Model Size](https://img.shields.io/badge/Models-2B_%26_450M_Nano-emerald.svg)
![Open ASR WER](https://img.shields.io/badge/English_WER-4.39%25-gold.svg)
![Languages](https://img.shields.io/badge/Languages-14_Supported-purple.svg)

> **Cohere Transcribe 2** is an open-weight Apache 2.0 speech recognition model from Cohere Labs that pairs a FastConformer encoder with a Transformer decoder to deliver 14-language transcription, 10 ms word-level timestamps, forced script alignment, verbatim/clean mode switching, and 0.00% silence hallucinations in a single pass.

---

## 📊 Production Test Workflows

| Workflow | Capability Tested | Input Artifact | Expected Deliverable |
| :--- | :--- | :--- | :--- |
| **YouTube Retake & Pause Finder** | Spots filler words, long pauses, and repeated takes | Spoken creator voiceover recording with natural stumbles | Interactive waveform timeline flagging every cut point |
| **Word-by-Word Kinetic Subtitles** | Maps exact start and end times per word | Short spoken weather clip with verbal hesitations | Synced caption files with live word-highlight preview |
| **Multilingual Batch Audio Scanner** | Tests automatic language detection on mixed speech | Bilingual English and Hindi customer support clip | Searchable dashboard with transcript and speed stats |

---

## ⚡ Quick Start (Windows PowerShell)

### Step 1: Setup Environment & Download Weights

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" huggingface_hub librosa soundfile

hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir models/cohere-transcribe-2.0-nano
```

### Step 2: Run Production Pipeline

```powershell
python main.py
```

---

## 🌟 Practical Use Cases

- 🎙️ **Podcast & Video Rough-Cut Automation:** Pinpoint every `"uh"`, `"um"`, and dead-air gap down to 10 ms without manual scrubbing.
- 🎬 **Frame-Accurate Kinetic Captions:** Generate word-timed `.srt` and `.ass` subtitles directly from the same encoder pass that transcribes speech.
- 🌍 **Mixed-Language Support Triage:** Auto-detect English, Spanish, French, German, Arabic, Japanese, Korean, Mandarin, and 6 more languages in one batch.
- 🔇 **Zero-Hallucination Dictation:** Keep background music and silence completely clean without phantom text appearing in your notes.
- 🔒 **Offline Air-Gapped Audio Processing:** Run the 450M Nano model locally on consumer GPUs or via CrispASR GGUF builds with zero cloud uploads.

---

## 🗺️ Future Feature Roadmap

- 🗣️ **Speaker Diarization Pairing:** Combine Cohere Transcribe 2 word timestamps with an external speaker-turn model for multi-guest interviews.
- ⚡ **CrispASR GGUF Backend Toggle:** Add a native C++ / GGUF execution flag for ultra-light CPU-only laptops.
- 📡 **VAD-Segmented WebSocket Streamer:** Pair voice-activity chunking with 4+ second buffers for near-live dictation workflows.
- 📄 **Script-to-Audio Forced Aligner Mode:** Expose encoder-only alignment to sync existing teleprompter scripts against raw studio takes.

---

<sub>**Keywords:** cohere transcribe 2.0, cohere transcribe nano, cohere asr, whisper large v3 alternative, local speech recognition, multilingual speech recognition, auto caption python, verbatim transcription, srt generator ai, python speech recognition</sub>

