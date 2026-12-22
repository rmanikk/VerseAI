import numpy as np
import pytest

from scripts.singing_router import decode, encode, route, webvtt


def test_select_by_hint_and_script():
    assert route("Tonight", "en-US")[0] == "music"
    assert route("Tonight", "en", baseline=True)[0] == "omni"
    assert route("आज tonight", "en")[::3] == ("omni", True)
    assert route("म तिमीलाई माया गर्छु", "ne")[0] == "omni"
    assert route("आज मौसम", "hi")[0] == "omni"
    assert route("Tonight")[0] == "omni"
    assert route("The sun is shining in the sky and the birds are singing outside")[0] == "music"


@pytest.mark.parametrize("source", ["म तिमीलाई माया गर्छु", "आज मौसम बहुत अच्छा है", "आज love"])
def test_deva_mapping(source):
    vocab = {c: i for i, c in enumerate(sorted(set(source)))}
    ids, lines, words = encode(source, "omni", vocab)
    assert ids == [vocab[c] for c in source]
    assert lines[0]["text"] == source
    for word in words:
        assert source[slice(*word["source_span"])] == word["text"]


def test_music_mapping():
    text = "I’ll  GO!\n\nＩ"
    vocab = {c: i for i, c in enumerate("|i'lgo")}
    ids, lines, words = encode(text, "music", vocab)
    assert ids == [vocab[c] for c in "|i'll|go|i|"]
    assert [w["text"] for w in words] == ["I’ll", "GO!", "Ｉ"]
    assert lines[1]["words"] == []
    with pytest.raises(ValueError, match="cannot encode"):
        encode("म", "music", vocab)


def test_ctc_gates_and_line_bounds(tmp_path):
    encoded = encode("A b\nA", "music", {"|": 1, "a": 2, "b": 3})
    prob = np.full((7, 4), .01)
    prob[np.arange(7), [1, 2, 1, 0, 1, 2, 1]] = .97
    result = decode(encoded, (np.log(prob), dict(enumerate(range(4))), .14), tmp_path)
    assert result["accepted"] == 2
    assert result["complete_lines"] == 1
    assert encoded[1][0]["end_seconds"] == .04
    assert encoded[1][1]["start_seconds"] == .10
    assert encoded[2][1]["start_seconds"] is None
    assert "low_blank_margin" in encoded[2][1]["warnings"]
    preview = webvtt({"segments": encoded[1]})
    assert preview.count("-->") == 2
    assert "<c.yellow>A</c> b" in preview
