"""Lightweight CTC forced alignment against supplied Romanized lyrics."""

import re
import subprocess
import unicodedata
from pathlib import Path

import numpy as np


MODEL_DIR = (
    Path(__file__).resolve().parents[3]
    / "models"
    / "alignment"
    / "omnilingual"
)
MODEL_PATH = MODEL_DIR / "model.int8.onnx"
TOKENS_PATH = MODEL_DIR / "tokens.txt"
FRAME_SECONDS = 0.020

_SESSION = None
_VOCAB = None


def _load_vocab():
    global _VOCAB

    if _VOCAB is not None:
        return _VOCAB

    vocab = {}
    for line in TOKENS_PATH.read_text(encoding="utf-8").splitlines():
        token, separator, index = line.rpartition(" ")
        if separator:
            vocab[token] = int(index)

    if vocab.get("<s>") != 0 or vocab.get(" ") != 4:
        raise RuntimeError("Unexpected CTC vocabulary format.")

    _VOCAB = vocab
    return vocab


def _load_session():
    global _SESSION

    if _SESSION is None:
        import onnxruntime as ort

        if not MODEL_PATH.is_file():
            raise RuntimeError(f"CTC model not found: {MODEL_PATH}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1

        _SESSION = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    return _SESSION


def _read_audio(path):
    """Decode mono 16 kHz float32 audio using the installed FFmpeg."""
    command = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "16000",
        "-f", "f32le", "pipe:1",
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            timeout=180,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Could not decode audio for CTC alignment.") from exc

    audio = np.frombuffer(result.stdout, dtype="<f4").copy()

    if audio.size < 1600:
        raise ValueError("Audio is too short for CTC alignment.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid samples.")

    return audio.reshape(1, -1)


def _make_target(lyrics, vocab):
    """Create character targets while preserving word and line boundaries."""
    lines = [line.strip() for line in str(lyrics).splitlines() if line.strip()]
    if not lines:
        raise ValueError("Romanized lyrics are empty.")

    chars = []
    word_positions = []
    line_word_indices = []
    word_texts = []

    for line in lines:
        current_line = []

        for word in re.findall(r"\S+", line):
            normalized = unicodedata.normalize("NFC", word).casefold()
            normalized = "".join(
                char for char in normalized
                if char.isalnum() or char == "'"
            )

            if not normalized:
                continue

            word_index = len(word_texts)
            positions = []

            if chars:
                chars.append(" ")

            for char in normalized:
                if char not in vocab:
                    raise ValueError(
                        f"Character {char!r} is missing from the CTC vocabulary."
                    )
                positions.append(len(chars))
                chars.append(char)

            word_positions.append(positions)
            word_texts.append(word)
            current_line.append(word_index)

        line_word_indices.append(current_line)

    if not chars or len(chars) > 1500:
        raise ValueError("Lyrics are empty or too long for one alignment pass.")

    return chars, word_positions, word_texts, lines, line_word_indices


def _ctc_viterbi(logits, target_ids, blank_id=0):
    """Find the highest-scoring CTC path for a known character sequence."""
    frames, vocabulary_size = logits.shape
    if not target_ids:
        raise ValueError("CTC target contains no characters.")

    if any(token_id < 0 or token_id >= vocabulary_size for token_id in target_ids):
        raise ValueError("CTC target contains a token outside the model vocabulary.")

    # Every target character needs a frame. Identical adjacent characters
    # additionally need a separating blank frame under the CTC rules.
    minimum_frames = len(target_ids) + sum(
        left == right
        for left, right in zip(target_ids, target_ids[1:])
    )
    if frames < minimum_frames:
        raise ValueError("Audio is too short for the supplied lyric sequence.")

    unique_ids = list(dict.fromkeys([blank_id, *target_ids]))
    id_to_col = {token_id: i for i, token_id in enumerate(unique_ids)}

    # Compute only the needed token log-probabilities in small chunks.
    emissions = np.empty((frames, len(unique_ids)), dtype=np.float32)

    for start in range(0, frames, 128):
        end = min(frames, start + 128)
        chunk = logits[start:end]
        maximum = np.max(chunk, axis=1, keepdims=True)
        normalizer = maximum + np.log(
            np.exp(chunk - maximum).sum(axis=1, keepdims=True)
        )

        for col, token_id in enumerate(unique_ids):
            emissions[start:end, col] = (
                chunk[:, token_id] - normalizer[:, 0]
            )

    state_ids = [blank_id]
    state_cols = [id_to_col[blank_id]]

    for token_id in target_ids:
        state_ids.extend([token_id, blank_id])
        state_cols.extend([id_to_col[token_id], id_to_col[blank_id]])

    states = len(state_ids)
    negative = np.float32(-1e30)

    previous = np.full(states, negative, dtype=np.float32)
    previous[0] = emissions[0, state_cols[0]]
    previous[1] = emissions[0, state_cols[1]]

    back = np.zeros((frames, states), dtype=np.int8)

    for frame in range(1, frames):
        current = previous.copy()

        # Transition from the previous state.
        better = previous[:-1] > current[1:]
        current[1:][better] = previous[:-1][better]
        back[frame, 1:][better] = 1

        # CTC skip transition, only across a blank and unequal labels.
        for state in range(2, states):
            if (
                state_ids[state] != blank_id
                and state_ids[state] != state_ids[state - 2]
                and previous[state - 2] > current[state]
            ):
                current[state] = previous[state - 2]
                back[frame, state] = 2

        current += emissions[frame, state_cols]
        previous = current

    final_state = states - 1
    if states > 1 and previous[states - 2] > previous[states - 1]:
        final_state = states - 2

    if previous[final_state] <= negative / 2:
        raise ValueError("No valid CTC alignment path was found.")

    path = np.empty(frames, dtype=np.int32)
    state = final_state

    for frame in range(frames - 1, -1, -1):
        path[frame] = state
        if frame:
            state -= int(back[frame, state])

    return path, emissions, id_to_col


def align_audio_reference(audio_path, lyrics, offset_seconds=0.0, calibration_ms=0.0):
    """Align supplied Romanized lyrics directly against audio."""
    vocab = _load_vocab()
    chars, word_positions, word_texts, lines, line_indices = (
        _make_target(lyrics, vocab)
    )

    target_ids = [vocab[char] for char in chars]
    audio = _read_audio(audio_path)

    session = _load_session()
    logits = session.run(
        None,
        {session.get_inputs()[0].name: audio},
    )[0][0]

    if logits.ndim != 2 or logits.shape[1] != len(vocab):
        raise RuntimeError("Unexpected CTC model output shape.")

    path, emissions, id_to_col = _ctc_viterbi(logits, target_ids)

    word_results = []
    for word, positions in zip(word_texts, word_positions):
        frame_groups = []
        confidence_values = []

        for position in positions:
            state_index = 2 * position + 1
            selected = np.flatnonzero(path == state_index)

            if selected.size:
                frame_groups.append(selected)
                token_id = target_ids[position]
                col = id_to_col[token_id]
                confidence_values.extend(
                    np.exp(emissions[selected, col]).tolist()
                )

        if not frame_groups:
            word_results.append({
                "text": word,
                "display_text": word,
                "start_seconds": None,
                "end_seconds": None,
                "original_start_seconds": None,
                "original_end_seconds": None,
                "confidence": None,
                "alignment_confidence": None,
                "uncertain": True,
                "matched": None,
                "timestamp_assigned": False,
            })
            continue

        selected_frames = np.concatenate(frame_groups)
        start = float(selected_frames.min()) * FRAME_SECONDS
        end = float(selected_frames.max() + 1) * FRAME_SECONDS

        # Apply the configured synchronization correction exactly once.
        correction = float(calibration_ms) / 1000.0
        start = max(0.0, start + correction)
        end = max(start + 0.001, end + correction)

        confidence = float(np.mean(confidence_values))

        word_results.append({
            "text": word,
            "display_text": word,
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "original_start_seconds": round(offset_seconds + start, 3),
            "original_end_seconds": round(offset_seconds + end, 3),
            # This is a forced path, not proof that the audio contains this word.
            # Keep the raw posterior diagnostic separate from calibrated confidence.
            "confidence": None,
            "alignment_confidence": None,
            "ctc_token_posterior_mean": round(confidence, 4),
            "uncertain": True,
            "matched": None,
            "timestamp_assigned": True,
        })

    segments = []
    for line, indices in zip(lines, line_indices):
        words = [word_results[index] for index in indices]
        timed = [
            word for word in words
            if word.get("timestamp_assigned", word.get("matched"))
            and word["start_seconds"] is not None
        ]

        starts = [word["start_seconds"] for word in timed]
        ends = [word["end_seconds"] for word in timed]

        segments.append({
            "text": line,
            "original_text": line,
            "display_text": line,
            "start_seconds": min(starts) if starts else None,
            "end_seconds": max(ends) if ends else None,
            "original_start_seconds": (
                min(word["original_start_seconds"] for word in timed)
                if timed else None
            ),
            "original_end_seconds": (
                max(word["original_end_seconds"] for word in timed)
                if timed else None
            ),
            "confidence": None,
            "alignment_confidence": None,
            "words": words,
        })

    total = len(word_results)
    timestamped = sum(
        word["timestamp_assigned"] for word in word_results
    )

    return segments, {
        "status": "forced_alignment_unverified",
        "matched_ratio": None,
        "matched_words": None,
        "reference_words": total,
        "unmatched_reference_words": None,
        "timestamped_words": timestamped,
        "untimestamped_words": total - timestamped,
        "alignment_confidence": None,
        "timings_source": "ctc_forced_alignment_romanized_reference",
        "model": "mimia-student-aligner-int8",
        "frame_seconds": FRAME_SECONDS,
        "synchronization_offset_ms": float(calibration_ms),
        "alignment_validation": "forced_path_requires_audio_review",
    }
