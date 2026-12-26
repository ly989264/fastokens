"""`Encoding.attention_mask`, `type_ids` and `special_tokens_mask` hold what the
post-processor, padding, edits and merges make of them, whichever call encodes."""

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from fastokens._native import Encoding, Tokenizer

VOCAB = {chr(code): code - 32 for code in range(32, 127)}  # " " .. "~"
BOS, EOS = len(VOCAB), len(VOCAB) + 1

#: From here on, `encode` releases the GIL.
GIL_RELEASE_BYTES = 32 * 1024
#: From here on (in tokens), the `ids` list is built while encoding.
PREBUILT_IDS = 64 * 1024


def template(*pieces):
    """A template of `(piece, type id)`s, `"A"` being the encoded text."""
    return {
        "type": "TemplateProcessing",
        "single": [
            {"Sequence": {"id": "A", "type_id": type_id}}
            if piece == "A"
            else {"SpecialToken": {"id": piece, "type_id": type_id}}
            for piece, type_id in pieces
        ],
        "pair": [],
        "special_tokens": {
            "<s>": {"id": "<s>", "ids": [BOS], "tokens": ["<s>"]},
            "</s>": {"id": "</s>", "ids": [EOS], "tokens": ["</s>"]},
        },
    }


BYTE_LEVEL = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}

#: name -> post-processor, and what it makes of `n` tokens of text: the type ids
#: and the special-tokens mask.
POST_PROCESSORS = {
    "none": (None, lambda n: ([0] * n, [0] * n)),
    "byte_level": (BYTE_LEVEL, lambda n: ([0] * n, [0] * n)),
    "bos_eos": (
        template(("<s>", 0), ("A", 0), ("</s>", 0)),
        lambda n: ([0] * (n + 2), [1] + [0] * n + [1]),
    ),
    "typed_text": (template(("A", 1)), lambda n: ([1] * n, [0] * n)),
    "typed_eos": (
        template(("<s>", 0), ("A", 0), ("</s>", 1)),
        lambda n: ([0] * (n + 1) + [1], [1] + [0] * n + [1]),
    ),
    "typed_bos": (template(("<s>", 2), ("A", 0)), lambda n: ([2] + [0] * n, [1] + [0] * n)),
    "text_twice": (
        template(("A", 0), ("</s>", 0), ("A", 3)),
        lambda n: ([0] * (n + 1) + [3] * n, [0] * n + [1] + [0] * n),
    ),
    "sequence": (
        {"type": "Sequence", "processors": [BYTE_LEVEL, template(("<s>", 0), ("A", 0))]},
        lambda n: ([0] * (n + 1), [1] + [0] * n),
    ),
}


def tokenizer(post_processor=None, segment_cache=0):
    tok = Tokenizer.from_json_str(json.dumps({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": post_processor,
        "decoder": None,
        "model": {"type": "BPE", "vocab": VOCAB, "merges": []},
    }))
    tok.enable_segment_cache(segment_cache)
    return tok


def sides(encoding):
    return encoding.attention_mask, encoding.type_ids, encoding.special_tokens_mask


TEXTS = ["", "a", "hello", "hello world, " * 30, "x" * GIL_RELEASE_BYTES, "hello world, " * (PREBUILT_IDS // 8)]


@pytest.mark.parametrize("segment_cache", [0, 1 << 20])
@pytest.mark.parametrize("name", POST_PROCESSORS)
def test_side_arrays_of_every_encode_call(name, segment_cache):
    post_processor, expected = POST_PROCESSORS[name]
    tok = tokenizer(post_processor, segment_cache)
    # `add_special_tokens=False` skips the post-processor, type ids included.
    plain = [([1] * n, [0] * n, [0] * n) for n in map(len, TEXTS)]
    processed = [([1] * len(expected(n)[0]), *expected(n)) for n in map(len, TEXTS)]
    for add, want in ((False, plain), (True, processed)):
        assert [sides(tok.encode(t, add)) for t in TEXTS] == want
        assert [sides(e) for e in tok.encode_batch(TEXTS, add)] == want
        assert [len(e) for e in tok.encode_batch(TEXTS, add)] == [len(w[0]) for w in want]
    assert [sides(tok.encode_ordinary(t)) for t in TEXTS] == plain
    assert [sides(tok.encode_segments([(t, True)])) for t in TEXTS] == plain
    assert [sides(tok.post_process(tok.encode(t), None, True)) for t in TEXTS] == processed
    assert tok.encode_batch([], True) == []


@pytest.mark.parametrize("direction", ["left", "right"])
def test_padding_extends_side_arrays(direction):
    def padded(values, pad, count):
        return [pad] * count + values if direction == "left" else values + [pad] * count

    tok = tokenizer(POST_PROCESSORS["typed_eos"][0])
    tok.enable_padding(direction=direction, pad_id=7, pad_type_id=4)
    want = {
        False: [([0, 0, 0], [0, 0, 0]), ([0], [0]), ([], [])],
        True: [([0, 0, 0, 0, 1], [1, 0, 0, 0, 1]), ([0, 0, 1], [1, 0, 1]), ([0, 1], [1, 1])],
    }
    for add, rows in want.items():
        longest = len(rows[0][0])
        got = tok.encode_batch(["abc", "a", ""], add)
        assert [sides(e) for e in got] == [
            (
                padded([1] * len(types), 0, longest - len(types)),
                padded(types, 4, longest - len(types)),
                # Padding counts as special tokens.
                padded(mask, 1, longest - len(types)),
            )
            for types, mask in rows
        ]
    tok.enable_padding(direction=direction, pad_id=7, pad_type_id=0, length=4)
    encoding = tok.encode("ab", False)
    assert encoding.ids == padded([VOCAB["a"], VOCAB["b"]], 7, 2)
    assert sides(encoding) == (padded([1, 1], 0, 2), [0] * 4, padded([0, 0], 1, 2))


@pytest.mark.parametrize("direction", ["left", "right"])
def test_truncation_keeps_the_kept_tokens_values(direction):
    tok = tokenizer(POST_PROCESSORS["typed_eos"][0])
    encoding = tok.encode("abcd", True)
    encoding.truncate(3, direction=direction)
    assert sides(encoding) == (
        ([1] * 3, [0, 0, 1], [0, 0, 1]) if direction == "left" else ([1] * 3, [0, 0, 0], [1, 0, 0])
    )
    tok.enable_truncation(3, direction=direction)
    assert sides(tok.encode("abcd", False)) == ([1] * 3, [0] * 3, [0] * 3)
    assert sides(tok.encode("abcd", True)) == ([1] * 3, [0, 0, 1], [1, 0, 1])


# `transformers` and others may assign any attribute of an encoding. A side array
# at its default follows a new `ids`' length; one with other values keeps its own.
@pytest.mark.parametrize("add", [False, True])
def test_assigning_ids_resizes_default_side_arrays(add):
    tok = tokenizer(BYTE_LEVEL)
    for encoding in (tok.encode("abc", add), tok.encode_batch(["abc", "a"], add)[0]):
        encoding.ids = [5] * 6
        assert (encoding.ids, len(encoding)) == ([5] * 6, 6)
        assert sides(encoding) == ([1] * 6, [0] * 6, [0] * 6)
        encoding.pad(7, pad_id=9, pad_type_id=2)
        assert encoding.ids == [5] * 6 + [9]
        assert sides(encoding) == ([1] * 6 + [0], [0] * 6 + [2], [0] * 6 + [1])


def test_assigning_ids_keeps_other_side_arrays():
    encoding = tokenizer(template(("<s>", 0), ("A", 0))).encode("ab", True)
    encoding.ids = [5]
    assert sides(encoding) == ([1], [0], [1, 0, 0])
    tok = tokenizer(template(("A", 1)))
    encoding = tok.encode("ab", True)
    encoding.ids = [5] * 3
    assert sides(encoding) == ([1] * 3, [1, 1], [0] * 3)
    # No text, so no token of type 1.
    encoding = tok.encode("", True)
    encoding.ids = [5] * 3
    assert sides(encoding) == ([1] * 3, [0] * 3, [0] * 3)


def test_assigned_side_arrays_are_kept():
    tok = tokenizer()
    for name in ("attention_mask", "type_ids", "special_tokens_mask"):
        encoding = tok.encode("abc")
        setattr(encoding, name, [3, 0, 2])
        want = {"attention_mask": [1] * 3, "type_ids": [0] * 3, "special_tokens_mask": [0] * 3}
        want[name] = [3, 0, 2]
        assert {key: getattr(encoding, key) for key in want} == want
        encoding.truncate(2)
        assert {key: getattr(encoding, key) for key in want} == {k: v[:2] for k, v in want.items()}


def test_merge_concatenates_side_arrays():
    tok = tokenizer(POST_PROCESSORS["typed_eos"][0])
    padded = tok.encode("b")
    padded.pad(2, direction="left", pad_id=9, pad_type_id=5)
    merged = Encoding.merge([tok.encode("a", True), tok.encode("cd"), padded, Encoding([4], [0])])
    assert merged.ids == [BOS, VOCAB["a"], EOS, VOCAB["c"], VOCAB["d"], 9, VOCAB["b"], 4]
    assert sides(merged) == (
        [1, 1, 1, 1, 1, 0, 1, 0],
        [0, 0, 1, 0, 0, 5, 0, 0],
        [1, 0, 1, 0, 0, 1, 0, 0],
    )
    assert merged.n_sequences == 4


@pytest.mark.parametrize("add", [False, True])
def test_errors_do_not_depend_on_special_tokens(add):
    tok = tokenizer(BYTE_LEVEL)
    for encode in (lambda t: tok.encode(t, add), lambda t: tok.encode_batch(["a", t], add)):
        with pytest.raises(UnicodeEncodeError):
            encode("a \ud800")
    tok.enable_truncation(2, strategy="only_second")
    for text in ("abc", "x" * GIL_RELEASE_BYTES):
        for encode in (lambda t: tok.encode(t, add), lambda t: tok.encode_batch(["a", t], add)):
            with pytest.raises(ValueError, match="second sequence"):
                encode(text)
    assert sides(tok.encode("ab", add)) == ([1] * 2, [0] * 2, [0] * 2)


def test_concurrent_calls_match_serial_ones():
    tok = tokenizer(POST_PROCESSORS["typed_eos"][0], segment_cache=1 << 20)
    tok.enable_padding(pad_id=7, pad_type_id=4)

    def call(i):
        add, text = i % 2 == 0, TEXTS[i % len(TEXTS)]
        encodings = [tok.encode(text, add), *tok.encode_batch([text, "abc"], add)]
        return [(e.ids, *sides(e)) for e in encodings]

    serial = [call(i) for i in range(2 * len(TEXTS))]
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(call, list(range(len(serial))) * 6)) == serial * 6
