import numpy as np
import pytest

from scripts.phase_d_features import prepare
from scripts.phase_d_replay import music, scores
from scripts.phase_d_validation import seconds


def test_buffered_frontend():
    wave = np.random.default_rng(12).normal(size=(1, 32001)).astype(np.float32)
    original = wave.copy()
    np.testing.assert_array_equal(music.features(wave), prepare()(wave))
    np.testing.assert_array_equal(wave, original)


def test_cache_can_project_unseen_targets(tmp_path):
    data = np.zeros((50,921), np.float32)
    data[:, 300] = 2
    np.save(tmp_path/"000.npy",data)
    for ids in ([1,2],[300,2,300]):
        values, cols, duration = scores(tmp_path, {"core":1}, [0], ids, 1.)
        assert duration == 1 and values.shape == (50,3)
        assert set(cols) == {0,*ids}
        if 300 in ids:
            np.testing.assert_allclose(values[:,cols[300]] - values[:,cols[0]], 2.)


@pytest.mark.parametrize("shape", [(49,921),(50,920),(50,)])
def test_invalid_interior_window(tmp_path, shape):
    np.save(tmp_path/"000.npy",np.zeros(shape,np.float32))
    with pytest.raises(ValueError):
        scores(tmp_path, {"core":1}, [0], [1], 2.)


def test_vtt_clock():
    assert seconds("00:04:33.620") == 273.62
