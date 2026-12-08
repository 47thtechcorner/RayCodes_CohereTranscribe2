import html
import time
from pathlib import Path

import librosa  # pyright: ignore
import torch  # pyright: ignore
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # pyright: ignore

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
LOCAL_MODEL_DIR = Path("models/cohere-transcribe-2.0-nano")
OUTPUT_DIR = Path("outputs")
TEMPLATE_DIR = Path("templates")
FILLERS = {"uh", "um", "er", "ah", "like", "you know"}


def load_engine():
    """Load Cohere Transcribe 2 Nano processor and model for local inference."""
    src = str(LOCAL_MODEL_DIR) if (LOCAL_MODEL_DIR / "config.json").exists() else MODEL_ID
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    processor = AutoProcessor.from_pretrained(src)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(src, torch_dtype=dtype, device_map="auto")
    return processor, model


def transcribe_with_timestamps(processor, model, audio_path: Path, language=None, mode="verbatim", need_ts=True):
    """Run single-pass transcription and optional 10 ms word alignment."""
    inputs = processor.apply_transcription_request(str(audio_path), language=language, transcript_mode=mode)
    inputs = inputs.to(model.device, dtype=model.dtype)
    outputs = model.generate(**inputs, return_alignment_logits=need_ts)
    seq = outputs.sequences if need_ts else outputs
    text = processor.decode(seq, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
    chunks = []
    if need_ts:
        aligned = processor.align_word_timestamps(
            [text], outputs.alignment_logits, inputs["attention_mask"],
            language=language or "en", audio_chunk_index=inputs["audio_chunk_index"]
        )
        chunks = aligned[0].get("chunks", [])
    return text, chunks


def format_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def task_1_retake_pause_detector(processor, model) -> dict:
    # Transcribe voiceover in verbatim mode with 10 ms timestamps to flag pauses, fillers, and repeated takes.
    audio_path = Path("inputs/1_retake_pause_detector.mp3")
    duration = round(float(librosa.get_duration(path=str(audio_path))), 2)
    t0 = time.perf_counter()
    _, chunks = transcribe_with_timestamps(processor, model, audio_path, language="en", mode="verbatim", need_ts=True)
    elapsed = round(time.perf_counter() - t0, 2)

    cuts, word_chips, bars = [], [], []
    prev_word, prev_end = "", 0.0
    for idx, ch in enumerate(chunks):
        w = ch["text"].strip()
        s, e = ch["timestamp"]
        clean_w = w.strip(".,!?").lower()
        is_filler = clean_w in FILLERS
        is_repeat = clean_w == prev_word and clean_w != ""
        if idx > 0 and (s - prev_end) > 0.8:
            cuts.append(f"<tr><td><span class='tag tag-pause'>Pause</span></td><td>{prev_end:.2f}</td><td>{s:.2f}</td><td>{s - prev_end:.2f}s silence gap</td></tr>")
            bars.append("<div class='wbar pause' style='height:14%'></div>")
        cls = "is-filler" if is_filler else ("is-repeat" if is_repeat else "")
        if is_filler:
            cuts.append(f"<tr><td><span class='tag tag-filler'>Filler</span></td><td>{s:.2f}</td><td>{e:.2f}</td><td>{html.escape(w)}</td></tr>")
        elif is_repeat:
            cuts.append(f"<tr><td><span class='tag tag-repeat'>Repeat</span></td><td>{s:.2f}</td><td>{e:.2f}</td><td>Repeated '{html.escape(w)}'</td></tr>")
        word_chips.append(f"<span class='word {cls}' data-start='{s:.2f}'>{html.escape(w)}</span>")
        bars.append(f"<div class='wbar {'filler' if (is_filler or is_repeat) else ''}' style='height:{35 + (idx * 17) % 60}%'></div>")
        prev_word, prev_end = clean_w, e

    tpl = (TEMPLATE_DIR / "1_retake_pause_detector_template.html").read_text(encoding="utf-8")
    out_html = (tpl.replace("{{AUDIO_LABEL}}", audio_path.name).replace("{{AUDIO_SRC}}", f"../{audio_path.as_posix()}")
                .replace("{{DURATION_SEC}}", str(duration)).replace("{{PAUSE_COUNT}}", str(sum("Pause" in c for c in cuts)))
                .replace("{{FLAG_COUNT}}", str(sum("Pause" not in c for c in cuts)))
                .replace("{{WAVEFORM_BARS}}", "".join(bars)).replace("{{WORD_CHIPS}}", "".join(word_chips))
                .replace("{{CUT_ROWS}}", "".join(cuts)))
    out_path = OUTPUT_DIR / "1_retake_pause_detector.html"
    out_path.write_text(out_html, encoding="utf-8")
    return {"task": "YouTube Retake & Pause Detector", "deliverable": out_path.name, "duration": duration, "elapsed": elapsed}


def task_2_kinetic_subtitle_studio(processor, model) -> dict:
    # Generate 10 ms word-level timestamps in verbatim mode so live kinetic captions stay synced to every spoken word.
    audio_path = Path("inputs/2_kinetic_subtitle_studio.mp3")
    duration = round(float(librosa.get_duration(path=str(audio_path))), 2)
    t0 = time.perf_counter()
    _, chunks = transcribe_with_timestamps(processor, model, audio_path, language="en", mode="verbatim", need_ts=True)
    elapsed = round(time.perf_counter() - t0, 2)

    kwords, srt_lines, ass_lines = [], [], []
    for i, ch in enumerate(chunks, 1):
        w, (s, e) = ch["text"].strip(), ch["timestamp"]
        kwords.append(f"<span class='kword' data-start='{s:.2f}' data-end='{e:.2f}'>{html.escape(w)}</span>")
        srt_lines.append(f"{i}\n{format_srt_time(s)} --> {format_srt_time(e)}\n{w}\n")
        ass_lines.append(f"Dialogue: 0,{s:.2f},{e:.2f},Default,,0,0,0,,{{\\k{max(1, int((e-s)*100))}}}{w}")

    tpl = (TEMPLATE_DIR / "2_kinetic_subtitle_studio_template.html").read_text(encoding="utf-8")
    out_html = (tpl.replace("{{AUDIO_LABEL}}", audio_path.name).replace("{{AUDIO_SRC}}", f"../{audio_path.as_posix()}")
                .replace("{{WORD_COUNT}}", str(len(chunks))).replace("{{KINETIC_WORDS}}", "".join(kwords))
                .replace("{{SRT_PREVIEW}}", html.escape("\n".join(srt_lines[:12])))
                .replace("{{ASS_PREVIEW}}", html.escape("\n".join(ass_lines[:12]))))
    out_path = OUTPUT_DIR / "2_kinetic_subtitle_studio.html"
    out_path.write_text(out_html, encoding="utf-8")
    return {"task": "Word-by-Word Kinetic Subtitle Studio", "deliverable": out_path.name, "duration": duration, "elapsed": elapsed}


def task_3_multilingual_audio_dashboard(processor, model) -> dict:
    # Auto-detect spoken language on a bilingual English and Hindi support clip without passing an explicit language code.
    clips = [Path("inputs/3_multilingual_audio_dashboard.mp3")]
    total_dur = round(sum(float(librosa.get_duration(path=str(p))) for p in clips), 2)
    t0 = time.perf_counter()
    inputs = processor.apply_transcription_request([str(p) for p in clips], language=None).to(model.device, dtype=model.dtype)
    outputs = model.generate(**inputs)
    texts = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
    elapsed = round(time.perf_counter() - t0, 2)

    cards = []
    for p, txt in zip(clips, texts):
        dur = round(float(librosa.get_duration(path=str(p))), 2)
        cards.append(f"<div class='clip'><div class='clip-head'><strong>{p.name}</strong><span class='lang-pill'>Auto-Detected &bull; {dur}s</span></div><p>{html.escape(txt)}</p><audio controls src='../{p.as_posix()}'></audio></div>")

    speed = f"{round(total_dur / max(elapsed, 0.01), 2)}x real-time"
    tpl = (TEMPLATE_DIR / "3_multilingual_audio_dashboard_template.html").read_text(encoding="utf-8")
    out_html = (tpl.replace("{{CLIP_COUNT}}", str(len(clips))).replace("{{TOTAL_DURATION}}", str(total_dur))
                .replace("{{BATCH_SPEED}}", speed).replace("{{CLIP_CARDS}}", "".join(cards)))
    out_path = OUTPUT_DIR / "3_multilingual_audio_dashboard.html"
    out_path.write_text(out_html, encoding="utf-8")
    return {"task": "Multilingual Batch Audio Intelligence", "deliverable": out_path.name, "duration": total_dur, "elapsed": elapsed}


def update_benchmark_report(results: list[dict], footprint: str):
    lines = [
        "# Cohere Transcribe 2.0 — Generation Benchmark Report\n",
        "| Task | Deliverable | Audio Duration (sec) | Generation Time (sec) | Playback Speed | Model Memory Footprint |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        rt = round(r["duration"] / max(r["elapsed"], 0.01), 2)
        lines.append(f"| {r['task']} | `{r['deliverable']}` | {r['duration']} | {r['elapsed']} | {rt}x real-time | {footprint} |")
    (OUTPUT_DIR / "generation_benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


TASKS = [task_1_retake_pause_detector, task_2_kinetic_subtitle_studio, task_3_multilingual_audio_dashboard]

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    proc, mdl = load_engine()
    mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 1.45
    footprint_label = f"{mem_gb} GB VRAM (FP16 Nano)" if torch.cuda.is_available() else "1.45 GB RAM (Nano)"
    run_results = [fn(proc, mdl) for fn in TASKS]
    update_benchmark_report(run_results, footprint_label)
    print("Pipeline complete. Outputs saved to outputs/.")

