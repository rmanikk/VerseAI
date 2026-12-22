import copy
import numpy as np
import pytest

from scripts.phase_e import activity, refine, tail


def word(start, end):
    return dict(text="echo", start_seconds=start, end_seconds=end,
                confidence=.81, timestamp_assigned=start is not None)


def recording(*words):
    return {"segments":[dict(words=words,start_seconds=words[0]["start_seconds"],
                             end_seconds=words[-1]["end_seconds"])]}


def test_sustained_pitch_stops_at_gap_without_restarting():
    track = np.full(100, 70.)
    track[38:46] = np.nan
    assert tail(5,12,100,track,np.zeros(100)) == (38,"contour_break")


def test_competing_token_cuts_hold():
    letters = np.zeros(100)
    letters[42] = .9
    assert tail(4,10,90,np.full(100, 60.),letters) == (42,"competing_token")


def test_no_anchor_or_isolated_peaks():
    track = np.full(50,np.nan)
    track[15:30] = 60
    assert tail(2,12,50,track,np.zeros(50))[0] == 12
    track[11:13] = 60
    assert tail(2,12,50,track,np.zeros(50))[0] == 12


def test_pitch_jump_and_fading_vowel():
    track = np.r_[np.linspace(70,76,25),np.full(60,95.)]
    assert tail(2,10,85,track,np.zeros(85))[0] == 25
    rows = np.array([[40,60,12,-4,70,0,20],[10,20,4,-4,71,.6,35],[10,30,12,-15,71,.8,35]])
    np.testing.assert_equal(activity(rows),[40,71,np.nan])


def test_repeated_words_preserve_original_and_guard_rejection():
    src = recording(word(.2,.3),word(.6,.7),word(None,None),word(1.5,1.6))
    original = copy.deepcopy(src)
    out = refine(src,np.full(100,70.),np.zeros(100))
    assert src == original
    line = out["segments"][0]
    words = line["words"]
    assert [w["end_seconds"] for w in words] == [.52,.7,None,2.]
    assert [w["ctc_end_seconds"] for w in words] == [.3,.7,None,1.6]
    assert all(w["confidence"] == .81 for w in words)
    assert line["ctc_end_seconds"] == 1.6 and line["end_seconds"] == 2.
    assert words[2]["start_seconds"] is None


def test_never_crosses_adjacent_boundary():
    src = recording(word(.1,.2),word(.22,.32))
    out = refine(src,np.ones(60),np.zeros(60))
    assert out["segments"][0]["words"][0]["end_seconds"] == .2
    with pytest.raises(ValueError,match="overlap"):
        refine(recording(word(.1,.3),word(.2,.4)),np.ones(60),np.zeros(60))
