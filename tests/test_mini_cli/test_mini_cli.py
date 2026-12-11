"""Unit tests for the single-file mini CLI (no network)."""

from pathlib import Path

import pytest

from videocaptioner.mini_cli import (
    MiniConfig,
    Seg,
    build_parser,
    count_words,
    ensure_word_segments,
    group_by_time_gaps,
    is_mainly_cjk,
    is_word_timestamp,
    join_words,
    main,
    merge_words_by_sentences,
    parse_srt,
    render_srt,
    run_pipeline,
    split_by_rules,
    split_sentences,
    split_sentences_llm,
    split_to_word_segments,
)

CJK_WORDS = [
    Seg("大", 0, 200),
    Seg("家", 200, 400),
    Seg("好", 400, 600),
    Seg("今", 1600, 1800),
    Seg("天", 1800, 2000),
    Seg("天", 2000, 2200),
    Seg("气", 2200, 2400),
    Seg("真", 2400, 2600),
    Seg("好", 2600, 2800),
]


class TestTextHelpers:
    def test_cjk_detection_and_word_count(self):
        assert is_mainly_cjk("大家好今天天气真好")
        assert not is_mainly_cjk("hello world")
        assert count_words("大家好") == 3
        assert count_words("hello world") == 2

    def test_join_words_cjk_and_english(self):
        assert join_words(["大", "家", "好"]) == "大家好"
        assert join_words(["hello", "world"]) == "hello world"


class TestWordSplit:
    def test_sentence_to_word_segments_cjk(self):
        words = split_to_word_segments([Seg("大家好", 0, 1200)])
        assert [w.text for w in words] == ["大", "家", "好"]
        assert words[0].start == 0
        assert words[-1].end == 1200
        assert words[0].end <= words[1].start

    def test_sentence_to_word_segments_english(self):
        words = split_to_word_segments([Seg("Hello world", 0, 2000)])
        assert [w.text for w in words] == ["Hello", "world"]
        assert words[0].start == 0
        assert words[-1].end == 2000

    def test_already_word_level_is_kept(self):
        assert is_word_timestamp(CJK_WORDS)
        kept = ensure_word_segments(CJK_WORDS)
        assert [w.text for w in kept] == [w.text for w in CJK_WORDS]

    def test_skips_pure_punctuation(self):
        segs = [Seg("你好", 0, 500), Seg("。。。", 500, 800), Seg("世界", 800, 1200)]
        words = ensure_word_segments(segs)
        assert "。" not in "".join(w.text for w in words)


class TestSentenceSplit:
    def test_group_by_pause(self):
        groups = group_by_time_gaps(CJK_WORDS, max_gap=500)
        assert len(groups) == 2
        assert "".join(s.text for s in groups[0]) == "大家好"
        assert "".join(s.text for s in groups[1]) == "今天天气真好"

    def test_rules_split_on_time_gap(self):
        sentences = split_by_rules(CJK_WORDS, max_cjk=18, max_english=12)
        assert [s.text for s in sentences] == ["大家好", "今天天气真好"]
        assert sentences[0].start == 0
        assert sentences[0].end == 600
        assert sentences[1].start == 1600
        assert sentences[1].end == 2800

    def test_rules_split_long_cjk_line(self):
        words = [Seg(ch, i * 100, i * 100 + 80) for i, ch in enumerate("这是一句非常非常非常非常非常非常长的中文测试句子")]
        sentences = split_by_rules(words, max_cjk=8, max_english=12)
        assert len(sentences) >= 2
        assert all(count_words(s.text) <= 8 or len(s.text) < 4 for s in sentences)
        assert "".join(s.text for s in sentences) == "".join(w.text for w in words)

    def test_align_llm_sentences_onto_words(self):
        sentences = merge_words_by_sentences(CJK_WORDS, ["大家好", "今天天气真好"])
        assert [s.text for s in sentences] == ["大家好", "今天天气真好"]
        assert sentences[0].end == 600
        assert sentences[1].start == 1600

    def test_llm_split_uses_injected_chat(self):
        def fake_chat(messages, config):
            return "大家好<br>今天天气真好"

        result = split_sentences_llm(CJK_WORDS, MiniConfig(), chat=fake_chat)
        assert [s.text for s in result] == ["大家好", "今天天气真好"]

    def test_auto_split_without_llm_key_uses_rules(self):
        result = split_sentences(CJK_WORDS, MiniConfig(split="auto", llm_api_key=""))
        assert [s.text for s in result] == ["大家好", "今天天气真好"]


class TestSrtRoundtrip:
    def test_render_and_parse_bilingual(self):
        segs = [
            Seg("大家好", 0, 600, translated="Hello everyone"),
            Seg("今天天气真好", 1600, 2800, translated="The weather is great today"),
        ]
        text = render_srt(segs, layout="target-above")
        assert "Hello everyone" in text
        assert "01:00:00" not in text
        assert "00:00:00,000 --> 00:00:00,600" in text
        parsed = parse_srt(text)
        assert len(parsed) == 2
        assert parsed[0].start == 0
        assert parsed[0].end == 600
        assert "Hello everyone" in parsed[0].text

    def test_source_only_layout(self):
        segs = [Seg("大家好", 0, 600, translated="Hello")]
        text = render_srt(segs, layout="source-only")
        assert "Hello" not in text
        assert "大家好" in text


class TestPipelineFromSrt:
    def test_srt_input_splits_and_skips_asr(self, tmp_path: Path, monkeypatch):
        src = tmp_path / "raw.srt"
        src.write_text(
            "1\n00:00:00,000 --> 00:00:01,200\n大家好今天天气真好\n",
            encoding="utf-8",
        )
        dest = tmp_path / "out.srt"
        config = MiniConfig(split="rules", need_asr=False, need_translate=False)
        run_pipeline(src, dest, config)
        cues = parse_srt(dest.read_text(encoding="utf-8"))
        assert len(cues) >= 1
        assert "大家好" in "".join(s.text for s in cues)

    def test_translate_injected_via_monkeypatch(self, tmp_path: Path, monkeypatch):
        src = tmp_path / "raw.srt"
        src.write_text(
            "1\n00:00:00,000 --> 00:00:00,600\n大家好\n\n"
            "2\n00:00:01,600 --> 00:00:02,600\n今天天气真好\n",
            encoding="utf-8",
        )
        dest = tmp_path / "en.srt"

        def fake_bing(texts, target):
            mapping = {"大家好": "Hello everyone", "今天天气真好": "Nice weather today"}
            return [mapping.get(t, t) for t in texts]

        monkeypatch.setattr("videocaptioner.mini_cli.translate_bing", fake_bing)
        config = MiniConfig(
            split="rules",
            need_asr=False,
            need_translate=True,
            target_language="en",
            translator="bing",
            layout="target-above",
        )
        run_pipeline(src, dest, config)
        text = dest.read_text(encoding="utf-8")
        assert "Hello everyone" in text
        assert "Nice weather today" in text
        assert "大家好" in text


class TestCliParser:
    def test_help(self):
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["--help"])
        assert exc.value.code == 0

    def test_missing_input_file(self, tmp_path: Path):
        assert main([str(tmp_path / "missing.mp4")]) == 2

    def test_no_asr_rejects_video(self, tmp_path: Path):
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"not-a-video")
        assert main([str(video), "--no-asr"]) == 2

    def test_end_to_end_from_srt(self, tmp_path: Path, monkeypatch):
        src = tmp_path / "in.srt"
        src.write_text(
            "1\n00:00:00,000 --> 00:00:02,000\n大家好今天天气真好\n",
            encoding="utf-8",
        )
        dest = tmp_path / "out.srt"
        monkeypatch.setattr(
            "videocaptioner.mini_cli.translate_bing",
            lambda texts, target: ["Hello"] * len(texts),
        )
        code = main([str(src), "-o", str(dest), "--to", "en", "--split", "rules"])
        assert code == 0
        assert dest.exists()
        assert "Hello" in dest.read_text(encoding="utf-8")
