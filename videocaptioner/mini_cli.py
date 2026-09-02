#!/usr/bin/env python3
"""Minimal single-file CLI: ASR → word/sentence split → translate → subtitle.

Mirrors VideoCaptioner's core pipeline without GUI/optimize/synthesize:

    audio/video  →  ASR (word timestamps)
                 →  切词 (multilingual word split + phoneme timing)
                 →  断句 (time-gap / punctuation / LLM)
                 →  translate (Bing or OpenAI-compatible LLM)
                 →  .srt

Examples:
    python -m videocaptioner.mini_cli video.mp4 --to en
    python -m videocaptioner.mini_cli video.mp4 --asr whisper-api --to zh-Hans
    python -m videocaptioner.mini_cli existing.srt --to ja --no-asr
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence
from urllib.parse import urlparse, urlunparse

import requests

# ---------------------------------------------------------------------------
# Constants (aligned with videocaptioner.core.split / asr / translate)
# ---------------------------------------------------------------------------

WORD_SPLIT_PATTERN = (
    r"[a-zA-Z\u00c0-\u00ff\u0100-\u017f']+"
    r"|[\u0400-\u04ff]+"
    r"|[\u0370-\u03ff]+"
    r"|[\u0600-\u06ff]+"
    r"|[\u0590-\u05ff]+"
    r"|\d+"
    r"|[\u4e00-\u9fff]"
    r"|[\u3040-\u309f]"
    r"|[\u30a0-\u30ff]"
    r"|[\uac00-\ud7af]"
    r"|[\u0e00-\u0e7f][\u0e30-\u0e3a\u0e47-\u0e4e]*"
    r"|[\u0900-\u097f]"
    r"|[\u0980-\u09ff]"
    r"|[\u0e80-\u0eff]"
    r"|[\u1000-\u109f]"
)

NO_SPACE_LANGUAGES = (
    r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af"
    r"\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u0900-\u0dff]"
)

CHARS_PER_PHONEME = 4
MAX_WORD_COUNT_CJK = 18
MAX_WORD_COUNT_ENGLISH = 12
RULE_SPLIT_GAP_MS = 500
MAX_GAP_MS = 1500
RULE_MIN_SEGMENT_SIZE = 4
PREFIX_WORD_RATIO = 0.6
SUFFIX_WORD_RATIO = 0.4
MATCH_SIMILARITY_THRESHOLD = 0.5
MATCH_MAX_SHIFT = 30
WORD_LEVEL_THRESHOLD = 0.8

PREFIX_SPLIT_WORDS = {
    "and", "or", "but", "if", "then", "because", "as", "until", "while",
    "what", "when", "where", "nor", "yet", "so", "for", "however", "moreover",
    "和", "及", "与", "但", "而", "或", "因", "我", "你", "他", "她", "它",
    "咱", "您", "这", "那", "哪",
}
SUFFIX_SPLIT_WORDS = {
    ".", ",", "!", "?", "。", "，", "！", "？",
    "的", "了", "着", "过", "吗", "呢", "吧", "啊", "呀", "嘛", "啦",
    "mine", "yours", "hers", "its", "ours", "theirs", "either", "neither",
}

BING_AUTH = "https://edge.microsoft.com/translate/auth"
BING_TRANSLATE = "https://api-edge.cognitive.microsofttranslator.com/translate"
BCUT_BASE = "https://member.bilibili.com/x/bcut/rubick-interface"
BCUT_HEADERS = {
    "User-Agent": "Bilibili/1.0.0 (https://www.bilibili.com)",
    "Content-Type": "application/json",
}

BING_LANGS = {
    "zh-Hans": "zh-Hans", "zh": "zh-Hans", "zh-CN": "zh-Hans",
    "zh-Hant": "zh-Hant", "zh-TW": "zh-Hant",
    "en": "en", "ja": "ja", "ko": "ko", "yue": "yue",
    "th": "th", "vi": "vi", "id": "id", "ms": "ms", "tl": "fil",
    "fr": "fr", "de": "de", "es": "es", "ru": "ru", "pt": "pt",
    "pt-BR": "pt", "pt-PT": "pt-PT", "it": "it", "nl": "nl", "pl": "pl",
    "tr": "tr", "el": "el", "cs": "cs", "sv": "sv", "da": "da",
    "fi": "fi", "nb": "nb", "hu": "hu", "ro": "ro", "bg": "bg",
    "uk": "uk", "ar": "ar", "he": "he", "fa": "fa",
}

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".wma"}
SUBTITLE_EXTS = {".srt"}
SPLIT_PROMPT = """\
你是一位专业的字幕分句专家。将连续文本按句子结构拆分，在自然停顿点插入 <br>。
规则:
1. 只插入 <br>，不增删改原文，不要翻译
2. CJK 每段≤ {max_cjk} 字；拉丁语每段≤ {max_en} 词
3. 直接输出，用 <br> 分隔，不要解释
"""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class Seg:
    text: str
    start: int
    end: int
    translated: str = ""

    def to_srt_ts(self) -> str:
        return f"{_ms_to_srt(self.start)} --> {_ms_to_srt(self.end)}"


@dataclass
class MiniConfig:
    asr: str = "bijian"
    language: str = ""
    target_language: str = ""
    translator: str = "bing"
    split: str = "auto"  # auto | rules | llm | off
    whisper_api_base: str = "https://api.openai.com/v1"
    whisper_api_key: str = ""
    whisper_model: str = "whisper-1"
    whisper_prompt: str = ""
    llm_api_base: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    layout: str = "target-above"
    max_cjk: int = MAX_WORD_COUNT_CJK
    max_english: int = MAX_WORD_COUNT_ENGLISH
    need_asr: bool = True
    need_translate: bool = False


# ---------------------------------------------------------------------------
# Text helpers (from videocaptioner.core.utils.text_utils / asr_data)
# ---------------------------------------------------------------------------


def is_mainly_cjk(text: str, threshold: float = 0.5) -> bool:
    if not text:
        return False
    no_space = len(re.findall(NO_SPACE_LANGUAGES, text))
    total = len("".join(text.split()))
    return (no_space / total > threshold) if total else False


def count_words(text: str) -> int:
    if not text:
        return 0
    char_count = len(re.findall(NO_SPACE_LANGUAGES, text))
    word_text = re.sub(NO_SPACE_LANGUAGES, " ", text)
    return char_count + len(word_text.strip().split())


def is_pure_punctuation(text: str) -> bool:
    return not re.search(r"\w", text, re.UNICODE)


def join_words(texts: Sequence[str]) -> str:
    blob = "".join(texts)
    sep = "" if is_mainly_cjk(blob) else " "
    return sep.join(t.strip() for t in texts if t.strip())


def _ms_to_srt(ms: int) -> str:
    total_seconds, milliseconds = divmod(max(ms, 0), 1000)
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def _srt_to_ms(ts: str) -> int:
    ts = ts.strip().replace(",", ".")
    h, m, rest = ts.split(":")
    sec, frac = rest.split(".")
    return (int(h) * 3600 + int(m) * 60 + int(sec)) * 1000 + int(frac.ljust(3, "0")[:3])


def normalize_base_url(base_url: str) -> str:
    url = (base_url or "").strip()
    if not url:
        return ""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


# ---------------------------------------------------------------------------
# Word split  切词
# ---------------------------------------------------------------------------


def is_word_timestamp(segments: Sequence[Seg]) -> bool:
    if not segments:
        return False
    word_like = 0
    for seg in segments:
        text = seg.text.strip()
        if is_mainly_cjk(text):
            word_like += int(len(text) <= 2)
        else:
            word_like += int(len(text.split()) == 1)
    return word_like / len(segments) >= WORD_LEVEL_THRESHOLD


def split_to_word_segments(segments: Sequence[Seg]) -> List[Seg]:
    """Split sentence-level cues into words and allocate time by phoneme estimate."""
    out: List[Seg] = []
    for seg in segments:
        matches = list(re.finditer(WORD_SPLIT_PATTERN, seg.text))
        if not matches:
            continue
        duration = max(seg.end - seg.start, 1)
        total_phonemes = sum(
            math.ceil(len(m.group()) / CHARS_PER_PHONEME) for m in matches
        )
        time_per = duration / max(total_phonemes, 1)
        current = seg.start
        for match in matches:
            word = match.group()
            word_ms = int(time_per * math.ceil(len(word) / CHARS_PER_PHONEME))
            end = min(current + word_ms, seg.end)
            out.append(Seg(word, current, end))
            current = end
    return out


def ensure_word_segments(segments: Sequence[Seg]) -> List[Seg]:
    cleaned = [s for s in segments if s.text.strip() and not is_pure_punctuation(s.text)]
    if is_word_timestamp(cleaned):
        return list(cleaned)
    return split_to_word_segments(cleaned)


# ---------------------------------------------------------------------------
# Sentence split  断句
# ---------------------------------------------------------------------------


def group_by_time_gaps(segments: Sequence[Seg], max_gap: int) -> List[List[Seg]]:
    if not segments:
        return []
    groups: List[List[Seg]] = [[segments[0]]]
    for prev, cur in zip(segments, segments[1:]):
        if cur.start - prev.end > max_gap:
            groups.append([cur])
        else:
            groups[-1].append(cur)
    return groups


def _split_by_common_words(segments: Sequence[Seg], max_words: int) -> List[List[Seg]]:
    result: List[List[Seg]] = []
    current: List[Seg] = []
    for i, seg in enumerate(segments):
        text = seg.text.strip()
        if current and len(current) >= int(max_words * PREFIX_WORD_RATIO):
            if any(text.lower().startswith(w) for w in PREFIX_SPLIT_WORDS):
                result.append(current)
                current = []
        if (
            current
            and i > 0
            and len(current) >= int(max_words * SUFFIX_WORD_RATIO)
            and any(segments[i - 1].text.lower().endswith(w) for w in SUFFIX_SPLIT_WORDS)
        ):
            result.append(current)
            current = []
        current.append(seg)
    if current:
        result.append(current)
    return result


def _split_long_group(segments: Sequence[Seg], max_words: int) -> List[Seg]:
    queue: List[List[Seg]] = [list(segments)]
    result: List[Seg] = []
    while queue:
        group = queue.pop(0)
        if not group:
            continue
        merged = join_words([s.text for s in group])
        n = len(group)
        if count_words(merged) <= max_words or n < RULE_MIN_SEGMENT_SIZE:
            result.append(Seg(merged, group[0].start, group[-1].end))
            continue
        gaps = [group[i + 1].start - group[i].end for i in range(n - 1)]
        if gaps and all(abs(g - gaps[0]) < 1e-6 for g in gaps):
            split_at = n // 2
        else:
            start_idx = max(n // 6, 1)
            end_idx = min((5 * n) // 6, n - 2)
            split_at = max(
                range(start_idx, end_idx + 1) if end_idx >= start_idx else [n // 2],
                key=lambda i: group[i + 1].start - group[i].end,
                default=n // 2,
            )
            if split_at <= 0 or split_at >= n - 1:
                split_at = n // 2
        queue.extend([group[: split_at + 1], group[split_at + 1 :]])
    result.sort(key=lambda s: s.start)
    return result


def split_by_rules(
    words: Sequence[Seg],
    max_cjk: int = MAX_WORD_COUNT_CJK,
    max_english: int = MAX_WORD_COUNT_ENGLISH,
) -> List[Seg]:
    """Rule fallback from SubtitleSplitter._process_by_rules."""
    sentences: List[Seg] = []
    for gap_group in group_by_time_gaps(words, RULE_SPLIT_GAP_MS):
        sample = join_words([s.text for s in gap_group])
        limit = max_cjk if is_mainly_cjk(sample) else max_english
        pieces = (
            _split_by_common_words(gap_group, limit)
            if count_words(sample) > limit
            else [list(gap_group)]
        )
        for piece in pieces:
            sentences.extend(_split_long_group(piece, limit))
    return sentences


def merge_words_by_sentences(words: Sequence[Seg], sentences: Sequence[str]) -> List[Seg]:
    """Align LLM sentences back onto word timestamps (sliding-window match)."""
    asr_texts = [w.text for w in words]
    asr_len = len(asr_texts)
    cursor = 0
    merged: List[Seg] = []

    def normalize(s: str) -> str:
        return " ".join(s.lower().split())

    for sentence in sentences:
        target = normalize(sentence)
        word_count = max(count_words(sentence), 1)
        best_ratio = 0.0
        best_pos = None
        best_size = 0
        max_window = min(word_count * 2, asr_len - cursor)
        min_window = max(1, word_count // 2)
        for window in range(min_window, max_window + 1):
            last_start = min(cursor + MATCH_MAX_SHIFT, asr_len - window)
            for start in range(cursor, last_start + 1):
                window_text = normalize("".join(asr_texts[start : start + window]))
                ratio = _ratio(target, window_text)
                if ratio > best_ratio:
                    best_ratio, best_pos, best_size = ratio, start, window
                if ratio == 1.0:
                    break
            if best_ratio == 1.0:
                break
        if best_ratio >= MATCH_SIMILARITY_THRESHOLD and best_pos is not None:
            group = list(words[best_pos : best_pos + best_size])
            for gap_group in group_by_time_gaps(group, MAX_GAP_MS):
                merged.append(
                    Seg(join_words([s.text for s in gap_group]), gap_group[0].start, gap_group[-1].end)
                )
            cursor = best_pos + best_size
        else:
            cursor = min(cursor + 1, max(asr_len - 1, 0))
    return merged or split_by_rules(words)


def _ratio(a: str, b: str) -> float:
    import difflib

    return difflib.SequenceMatcher(None, a, b).ratio()


def split_sentences_llm(
    words: Sequence[Seg],
    config: MiniConfig,
    chat: Optional[Callable[[List[dict], MiniConfig], str]] = None,
) -> List[Seg]:
    text = join_words([w.text for w in words])
    if not text.strip():
        return []
    chat_fn = chat or llm_chat
    prompt = SPLIT_PROMPT.format(max_cjk=config.max_cjk, max_en=config.max_english)
    raw = chat_fn(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Please split with <br>:\n{text}"},
        ],
        config,
    )
    parts = [p.strip() for p in re.sub(r"\n+", "", raw).split("<br>") if p.strip()]
    if not parts:
        return split_by_rules(words, config.max_cjk, config.max_english)
    aligned = merge_words_by_sentences(words, parts)
    refined: List[Seg] = []
    for seg in aligned:
        limit = config.max_cjk if is_mainly_cjk(seg.text) else config.max_english
        if count_words(seg.text) > limit:
            refined.extend(
                split_by_rules(
                    [w for w in words if w.start >= seg.start and w.end <= seg.end]
                    or [seg],
                    config.max_cjk,
                    config.max_english,
                )
            )
        else:
            refined.append(seg)
    return refined or split_by_rules(words, config.max_cjk, config.max_english)


def split_sentences(words: Sequence[Seg], config: MiniConfig) -> List[Seg]:
    mode = config.split
    if mode == "off":
        return split_by_rules(words, max_cjk=10**6, max_english=10**6)
    if mode == "llm" or (mode == "auto" and config.llm_api_key):
        try:
            return split_sentences_llm(words, config)
        except Exception as exc:
            print(f"LLM split failed, falling back to rules: {exc}", file=sys.stderr)
    return split_by_rules(words, config.max_cjk, config.max_english)


# ---------------------------------------------------------------------------
# ASR
# ---------------------------------------------------------------------------


def extract_audio(src: Path, dest: Path) -> Path:
    if src.suffix.lower() in AUDIO_EXTS and src.suffix.lower() in {".mp3", ".wav"}:
        return src
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH (needed to extract audio)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
        "-b:a", "64k", "-y", str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(result.stderr.strip() or "ffmpeg failed to extract audio")
    return dest


def transcribe_bijian(audio_bytes: bytes, progress: Callable[[str], None] = print) -> List[Seg]:
    progress("ASR: uploading to Bcut")
    create = requests.post(
        f"{BCUT_BASE}/resource/create",
        data=json.dumps({
            "type": 2, "name": "audio.mp3", "size": len(audio_bytes),
            "ResourceFileType": "mp3", "model_id": "8",
        }),
        headers=BCUT_HEADERS,
        timeout=30,
    )
    create.raise_for_status()
    data = create.json()["data"]
    etags = []
    per_size = data["per_size"]
    for i, url in enumerate(data["upload_urls"]):
        chunk = audio_bytes[i * per_size : (i + 1) * per_size]
        resp = requests.put(url, data=chunk, headers=BCUT_HEADERS, timeout=60)
        resp.raise_for_status()
        if resp.headers.get("Etag"):
            etags.append(resp.headers["Etag"])
    commit = requests.post(
        f"{BCUT_BASE}/resource/create/complete",
        data=json.dumps({
            "InBossKey": data["in_boss_key"],
            "ResourceId": data["resource_id"],
            "Etags": ",".join(etags),
            "UploadId": data["upload_id"],
            "model_id": "8",
        }),
        headers=BCUT_HEADERS,
        timeout=30,
    )
    commit.raise_for_status()
    download_url = commit.json()["data"]["download_url"]
    task = requests.post(
        f"{BCUT_BASE}/task",
        json={"resource": download_url, "model_id": "8"},
        headers=BCUT_HEADERS,
        timeout=30,
    )
    task.raise_for_status()
    task_id = task.json()["data"]["task_id"]
    progress("ASR: waiting for Bcut result")
    result = None
    for _ in range(500):
        query = requests.get(
            f"{BCUT_BASE}/task/result",
            params={"model_id": 7, "task_id": task_id},
            headers=BCUT_HEADERS,
            timeout=30,
        )
        query.raise_for_status()
        result = query.json()["data"]
        if result["state"] == 4:
            break
        time.sleep(1)
    if not result or result["state"] != 4:
        raise RuntimeError("Bcut ASR timed out")
    payload = json.loads(result["result"])
    segs: List[Seg] = []
    for utt in payload.get("utterances", []):
        words = utt.get("words") or []
        if words:
            for w in words:
                segs.append(Seg(w["label"].strip(), int(w["start_time"]), int(w["end_time"])))
        else:
            segs.append(Seg(utt["transcript"], int(utt["start_time"]), int(utt["end_time"])))
    return segs


def transcribe_whisper_api(audio_bytes: bytes, config: MiniConfig) -> List[Seg]:
    if not config.whisper_api_key:
        raise RuntimeError("whisper-api requires --whisper-api-key")
    base = normalize_base_url(config.whisper_api_base)
    url = f"{base.rstrip('/')}/audio/transcriptions"
    form = [
        ("model", config.whisper_model),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
        ("prompt", config.whisper_prompt or (
            "你好，我们需要使用简体中文，以下是普通话的句子"
            if config.language in {"", "zh"} else ""
        )),
    ]
    if config.language:
        form.append(("language", config.language))
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {config.whisper_api_key}"},
        data=form,
        files={"file": ("audio.mp3", audio_bytes, "audio/mpeg")},
        timeout=120,
    )
    resp.raise_for_status()
    payload = resp.json()
    words = payload.get("words") or []
    if words:
        return [
            Seg(str(w.get("word", "")).strip(), int(float(w["start"]) * 1000), int(float(w["end"]) * 1000))
            for w in words if str(w.get("word", "")).strip()
        ]
    return [
        Seg(str(s.get("text", "")).strip(), int(float(s["start"]) * 1000), int(float(s["end"]) * 1000))
        for s in payload.get("segments", []) if str(s.get("text", "")).strip()
    ]


def transcribe(audio_path: Path, config: MiniConfig) -> List[Seg]:
    audio_bytes = audio_path.read_bytes()
    if config.asr == "whisper-api":
        return transcribe_whisper_api(audio_bytes, config)
    if config.asr == "bijian":
        return transcribe_bijian(audio_bytes)
    raise ValueError(f"Unsupported ASR engine: {config.asr}")


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------


def translate_bing(texts: Sequence[str], target: str) -> List[str]:
    lang = BING_LANGS.get(target, target)
    session = requests.Session()
    token = session.get(BING_AUTH, timeout=20)
    token.raise_for_status()
    headers = {
        "authorization": f"Bearer {token.text}",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
        ),
    }
    out: List[str] = []
    batch = 20
    for i in range(0, len(texts), batch):
        chunk = [{"Text": t[:5000]} for t in texts[i : i + batch]]
        resp = session.post(
            BING_TRANSLATE,
            params={"to": lang, "api-version": "3.0", "includeSentenceLength": "true"},
            headers=headers,
            json=chunk,
            timeout=20,
        )
        resp.raise_for_status()
        for item in resp.json():
            out.append(item["translations"][0]["text"])
    return out


def llm_chat(messages: List[dict], config: MiniConfig) -> str:
    if not config.llm_api_key:
        raise RuntimeError("LLM features require --llm-api-key")
    base = normalize_base_url(config.llm_api_base)
    resp = requests.post(
        f"{base.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {config.llm_api_key}",
            "Content-Type": "application/json",
        },
        json={"model": config.llm_model, "messages": messages},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def translate_llm(texts: Sequence[str], target: str, config: MiniConfig) -> List[str]:
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))
    raw = llm_chat(
        [
            {
                "role": "system",
                "content": (
                    f"Translate each numbered line into {target}. "
                    "Keep the same numbering. Do not merge or split lines. "
                    "Return only the numbered translations."
                ),
            },
            {"role": "user", "content": numbered},
        ],
        config,
    )
    mapped = {}
    for line in raw.splitlines():
        m = re.match(r"\s*(\d+)[\.\)]\s*(.*)$", line)
        if m:
            mapped[int(m.group(1))] = m.group(2).strip()
    return [mapped.get(i, texts[i - 1]) for i in range(1, len(texts) + 1)]


def translate_segments(segments: List[Seg], config: MiniConfig) -> List[Seg]:
    texts = [s.text for s in segments]
    if config.translator == "llm":
        translations = translate_llm(texts, config.target_language, config)
    else:
        translations = translate_bing(texts, config.target_language)
    for seg, translated in zip(segments, translations):
        seg.translated = translated
    return segments


# ---------------------------------------------------------------------------
# Subtitle I/O
# ---------------------------------------------------------------------------


def parse_srt(text: str) -> List[Seg]:
    blocks = re.split(r"\n\s*\n", text.strip())
    segs: List[Seg] = []
    ts_re = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})"
    )
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        match = None
        text_start = 1
        for i, line in enumerate(lines):
            match = ts_re.search(line)
            if match:
                text_start = i + 1
                break
        if not match:
            continue
        body = "\n".join(lines[text_start:]).strip()
        segs.append(Seg(body, _srt_to_ms(match.group(1)), _srt_to_ms(match.group(2))))
    return segs


def render_srt(segments: Sequence[Seg], layout: str = "target-above") -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        original, translated = seg.text.strip(), (seg.translated or "").strip()
        if layout == "target-above" and translated:
            body = f"{translated}\n{original}"
        elif layout == "source-above" and translated:
            body = f"{original}\n{translated}"
        elif layout == "target-only":
            body = translated or original
        else:
            body = original
        lines.append(f"{i}\n{seg.to_srt_ts()}\n{body}\n")
    return "\n".join(lines).rstrip() + "\n"


def save_srt(path: Path, segments: Sequence[Seg], layout: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_srt(segments, layout), encoding="utf-8")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(input_path: Path, output_path: Path, config: MiniConfig) -> Path:
    if input_path.suffix.lower() in SUBTITLE_EXTS or not config.need_asr:
        print(f"Load subtitle: {input_path}")
        segments = parse_srt(input_path.read_text(encoding="utf-8"))
    else:
        with tempfile.TemporaryDirectory(prefix="mini_cli_") as tmp:
            audio = extract_audio(input_path, Path(tmp) / "audio.mp3")
            print(f"ASR [{config.asr}]: {audio.name}")
            segments = transcribe(audio, config)
    if not segments:
        raise RuntimeError("No speech/subtitle segments found")

    print(f"切词: {len(segments)} raw cues → word-level")
    words = ensure_word_segments(segments)
    print(f"切词完成: {len(words)} words")

    print(f"断句: mode={config.split}")
    sentences = split_sentences(words, config)
    print(f"断句完成: {len(sentences)} lines")

    if config.need_translate and config.target_language:
        print(f"Translate [{config.translator}] → {config.target_language}")
        sentences = translate_segments(sentences, config)

    save_srt(output_path, sentences, config.layout)
    print(f"Wrote {output_path} ({len(sentences)} cues)")
    return output_path


def default_output_path(src: Path, config: MiniConfig) -> Path:
    suffix = f"_{config.target_language}" if config.need_translate and config.target_language else ""
    return src.with_name(f"{src.stem}{suffix}.srt")


def build_config(args: argparse.Namespace) -> MiniConfig:
    target = args.to or ""
    need_translate = bool(target) and not args.no_translate
    split = args.split
    llm_key = args.llm_api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("VIDEOCAPTIONER_LLM_API_KEY", "")
    llm_base = args.llm_api_base or os.environ.get("OPENAI_BASE_URL") or os.environ.get("VIDEOCAPTIONER_LLM_API_BASE", "https://api.openai.com/v1")
    whisper_key = args.whisper_api_key or os.environ.get("VIDEOCAPTIONER_WHISPER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    whisper_base = args.whisper_api_base or os.environ.get("VIDEOCAPTIONER_WHISPER_API_BASE") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return MiniConfig(
        asr=args.asr,
        language="" if args.language in {None, "auto"} else (args.language or ""),
        target_language=target,
        translator=args.translator,
        split=split,
        whisper_api_base=whisper_base,
        whisper_api_key=whisper_key,
        whisper_model=args.whisper_model,
        llm_api_base=llm_base,
        llm_api_key=llm_key,
        llm_model=args.llm_model,
        layout=args.layout,
        max_cjk=args.max_cjk,
        max_english=args.max_english,
        need_asr=not args.no_asr and Path(args.input).suffix.lower() not in SUBTITLE_EXTS,
        need_translate=need_translate,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mini-cli",
        description="Minimal ASR + 切词断句 + translate → subtitle file",
    )
    p.add_argument("input", help="Video/audio file, or .srt to skip ASR")
    p.add_argument("-o", "--output", help="Output .srt path")
    p.add_argument("--asr", choices=["bijian", "whisper-api"], default="bijian",
                   help="ASR engine. whisper-api accepts any OpenAI-compatible endpoint")
    p.add_argument("--language", default="auto", help="Source language ISO 639-1, or auto")
    p.add_argument("--to", dest="to", default="", help="Target language, e.g. en / zh-Hans / ja")
    p.add_argument("--translator", choices=["bing", "llm"], default="bing")
    p.add_argument("--split", choices=["auto", "rules", "llm", "off"], default="auto",
                   help="断句: auto uses LLM when --llm-api-key is set, else rules")
    p.add_argument("--no-asr", action="store_true", help="Skip ASR (input must be .srt)")
    p.add_argument("--no-translate", action="store_true")
    p.add_argument("--whisper-api-base", default="")
    p.add_argument("--whisper-api-key", default="")
    p.add_argument("--whisper-model", default="whisper-1")
    p.add_argument("--llm-api-base", default="")
    p.add_argument("--llm-api-key", default="")
    p.add_argument("--llm-model", default="gpt-4o-mini")
    p.add_argument("--layout", choices=["target-above", "source-above", "target-only", "source-only"],
                   default="target-above")
    p.add_argument("--max-cjk", type=int, default=MAX_WORD_COUNT_CJK)
    p.add_argument("--max-english", type=int, default=MAX_WORD_COUNT_ENGLISH)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    src = Path(args.input)
    if not src.exists():
        print(f"Input not found: {src}", file=sys.stderr)
        return 2
    config = build_config(args)
    if config.need_asr is False and src.suffix.lower() not in SUBTITLE_EXTS:
        print("--no-asr requires a .srt input", file=sys.stderr)
        return 2
    if config.asr == "whisper-api" and config.need_asr and not config.whisper_api_key:
        print("whisper-api needs --whisper-api-key", file=sys.stderr)
        return 2
    if config.split == "llm" and not config.llm_api_key:
        print(" --split llm needs --llm-api-key", file=sys.stderr)
        return 2
    if config.need_translate and config.translator == "llm" and not config.llm_api_key:
        print("LLM translator needs --llm-api-key", file=sys.stderr)
        return 2
    dest = Path(args.output) if args.output else default_output_path(src, config)
    try:
        run_pipeline(src, dest, config)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
