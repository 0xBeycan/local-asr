from local_asr.transcript import Chunk, Segment, Transcript, Word, assemble, build_segments, split_units, to_srt, to_vtt


def words(*items):
    return [Word(text, start, end) for text, start, end in items]


def test_split_units_follows_the_aligner_word_split():
    assert split_units("Hello, world. It's well-known — yes!") == [
        ("", "Hello,"),
        (" ", "world."),
        (" ", "It's"),
        (" ", "well-known —"),
        (" ", "yes!"),
    ]


def test_split_units_times_each_cjk_character_and_keeps_its_punctuation():
    assert split_units("你好，我用iPhone。") == [("", "你"), ("", "好，"), ("", "我"), ("", "用"), ("", "iPhone。")]


def test_segments_end_at_sentence_punctuation_and_keep_it():
    text = "Hello there. General Kenobi!"
    ws = words(("Hello", 0.0, 0.3), ("there", 0.3, 0.6), ("General", 0.8, 1.2), ("Kenobi", 1.2, 1.6))
    assert build_segments(text, ws) == [Segment(0.0, 0.6, "Hello there."), Segment(0.8, 1.6, "General Kenobi!")]


def test_segments_break_at_a_long_pause():
    ws = words(("one", 0.0, 0.2), ("two", 0.3, 0.5), ("three", 2.0, 2.3))
    assert [s.text for s in build_segments("one two three", ws)] == ["one two", "three"]


def test_segments_never_pass_max_chars():
    names = [f"word{i:02d}" for i in range(40)]
    ws = words(*((n, i * 0.3, i * 0.3 + 0.25) for i, n in enumerate(names)))
    segments = build_segments(" ".join(names), ws, max_chars=30, max_seconds=60)
    assert all(len(s.text) <= 30 for s in segments)
    assert " ".join(s.text for s in segments) == " ".join(names)


def test_segments_end_at_a_clause_once_half_full():
    text = "one two three four, five, six"
    names = ["one", "two", "three", "four", "five", "six"]
    ws = words(*((n, i * 0.3, i * 0.3 + 0.25) for i, n in enumerate(names)))
    texts = [s.text for s in build_segments(text, ws, max_chars=30)]
    assert texts == ["one two three four,", "five, six"]


def test_segments_fall_back_to_words_when_text_and_words_differ():
    ws = words(("alpha", 0.0, 0.2), ("beta", 0.3, 0.5))
    assert build_segments("completely different text here", ws) == [Segment(0.0, 0.5, "alpha beta")]
    assert build_segments("completely different text here", ws, fallback=False) is None


def test_chinese_segments_join_without_spaces():
    text = "你好。再见。"
    ws = words(("你", 0.0, 0.2), ("好", 0.2, 0.4), ("再", 0.6, 0.8), ("见", 0.8, 1.0))
    assert [s.text for s in build_segments(text, ws)] == ["你好。", "再见。"]


def test_assemble_moves_times_by_offset_and_sums_cost():
    chunks = [
        Chunk(0.0, 10.0, "First part.", language="en", words=words(("First", 1.0, 1.4), ("part", 1.4, 1.8)), cost=0.1),
        Chunk(10.0, 5.0, "Second.", segments=[Segment(0.5, 1.5, "Second.")], cost=0.2),
        Chunk(15.0, 5.0, ""),
    ]
    t = assemble(chunks, model="m", duration=20.0, language=None)
    assert t.text == "First part. Second."
    assert t.language == "en"
    assert t.segments == [Segment(1.0, 1.8, "First part."), Segment(10.5, 11.5, "Second.")]
    assert t.words[1] == Word("part", 1.4, 1.8)
    assert round(t.cost, 3) == 0.3


def test_assemble_uses_one_segment_when_there_are_no_times():
    t = assemble([Chunk(4.0, 3.0, "No times here")], model="m", duration=7.0, language="en")
    assert t.segments == [Segment(4.0, 7.0, "No times here")]


def test_subtitle_formats():
    t = Transcript("a b", "en", 3.0, "m", segments=[Segment(0.0, 1.5, "a"), Segment(61.25, 3725.0, "b")])
    assert to_srt(t) == "1\n00:00:00,000 --> 00:00:01,500\na\n\n2\n00:01:01,250 --> 01:02:05,000\nb\n"
    assert to_vtt(t).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\na\n")


def test_dict_round_trip():
    t = Transcript("x", "en", 1.0, "m", [Segment(0.0, 1.0, "x")], [Word("x", 0.1, 0.9)], cost=0.01)
    assert Transcript.from_dict(t.to_dict()) == t
