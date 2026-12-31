import json

import pytest

from app.services.song_selection.selector import select_section


def phrase(start, length, count=12, confidence=.95):
    step = length / count
    return dict(start_seconds=start, end_seconds=start + length, words=[
        dict(text=f"private{i}", start_seconds=start + i * step,
             end_seconds=start + (i + .9) * step, confidence=confidence)
        for i in range(count)])


@pytest.mark.parametrize("start,length,source,expected", [
    (18, 4, 60, (12.5, 27.5)), (15, 10, 60, (12.5, 27.5)),
    (10, 19, 60, (9.65, 29.45)), (2, 4, 9, (0, 9)),
    (.1, 4, 60, (0, 15)), (55, 4, 60, (45, 60)),
])
def test_continuous_highlight(start, length, source, expected):
    clip = select_section([phrase(start, length)], [], source, 30)[0]
    assert (clip["start_seconds"], clip["end_seconds"]) == pytest.approx(expected)
    assert clip["duration_seconds"] >= min(source, 15)
    if source < 15:
        assert clip["metadata"]["limitation"] == "source_shorter_than_minimum"


@pytest.mark.parametrize("poor", [
    [phrase(5, 4, 1)], [phrase(5, 15, 2, .15)],
    [phrase(5, 1), phrase(11, 1), phrase(17, 1)],
    [phrase(5, 15, 1), phrase(5, 15, 1)],
])
def test_coherent_lyrics_beat_louder_sparse_or_fragmented_passage(poor):
    windows = [dict(start_seconds=0, end_seconds=25, rms=1),
               dict(start_seconds=25, end_seconds=60, rms=.3)]
    clips = select_section(poor + [phrase(35, 16, 18)], windows, 60, 30)
    assert clips[0]["start_seconds"] == 34.65
    assert clips[0]["score"] > clips[1]["score"]
    meta = clips[0]["metadata"]
    assert meta["candidate_count"] == len(meta["evaluated"]) >= 2
    assert "private" not in json.dumps(clips)


def test_equal_scores_break_by_time_independent_of_input_order():
    lines = [phrase(35, 16), phrase(5, 16)]
    clips = select_section(lines, [], 60, 30)
    assert clips == select_section(lines[::-1], [], 60, 30)
    assert clips[0]["score"] == clips[1]["score"]
    assert clips[0]["start_seconds"] == 4.65
    assert clips[0]["metadata"]["recurring_phrase"]


def test_expansion_completes_nearby_phrase():
    clip = select_section([phrase(5, 7), phrase(15, 4)], [], 40, 30)[0]
    assert clip["start_seconds"] <= 5 and clip["end_seconds"] >= 19
