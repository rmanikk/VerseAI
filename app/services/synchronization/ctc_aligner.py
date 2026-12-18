"""Local CTC forced alignment for supplied lyrics; never transcribes or rewrites them."""

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from app.core.config import settings


MODEL_PATH = settings.alignment_model_path
TOKENS_PATH = settings.alignment_tokens_path
FRAME_SECONDS = 0.020  # Omnilingual CTC model card: output logits are 50 Hz.
MAX_TARGET_CHARACTERS = 5000
_SESSION = None
_VOCAB = None


class AlignmentModelUnavailable(RuntimeError):
    code = "ALIGNMENT_MODEL_UNAVAILABLE"


class AlignmentModelIncompatible(ValueError):
    code = "ALIGNMENT_MODEL_INCOMPATIBLE"


class AlignmentAudioTooLong(ValueError):
    code = "ALIGNMENT_AUDIO_TOO_LONG"


def _numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise AlignmentModelUnavailable(
            "CTC alignment requires NumPy. Install requirements-alignment.txt."
        ) from exc
    return np


def _load_vocab():
    global _VOCAB
    if _VOCAB is not None:
        return _VOCAB
    if not TOKENS_PATH.is_file():
        raise AlignmentModelUnavailable(
            f"CTC tokenizer is missing at {TOKENS_PATH}. Follow the explicit model setup instructions."
        )

    vocab = {}
    token_ids = set()
    try:
        for line in TOKENS_PATH.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            token, separator, index = line.rpartition(" ")
            if not separator:
                raise ValueError("token row has no integer ID")
            token_id = int(index)
            # Some sherpa-onnx vocab exports encode the literal space token as
            # an empty field before its ID; normalize it to the actual character.
            if token == "":
                token = " "
            if token in vocab or token_id in token_ids:
                raise ValueError("duplicate token or token ID")
            vocab[token] = token_id
            token_ids.add(token_id)
    except (OSError, UnicodeError, ValueError) as exc:
        raise AlignmentModelIncompatible(
            f"Could not parse the CTC token file at {TOKENS_PATH}: {exc}"
        ) from exc

    if (
        vocab.get("<s>") != 0 or vocab.get(" ") != 4
        or len(vocab) != 10288
        or token_ids != set(range(len(vocab)))
    ):
        raise AlignmentModelIncompatible(
            "The installed tokenizer is not the Omnilingual CTC v2 10,288-character vocabulary (blank <s>=0, space=4)."
        )
    _VOCAB = vocab
    return vocab


def _load_session():
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    if not MODEL_PATH.is_file():
        raise AlignmentModelUnavailable(
            f"CTC alignment model is missing at {MODEL_PATH}. Download the documented Mimia student model explicitly."
        )
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise AlignmentModelUnavailable(
            "CTC alignment requires onnxruntime and NumPy. Install requirements-alignment.txt."
        ) from exc

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
    except Exception as exc:
        raise AlignmentModelIncompatible(
            f"Could not load the configured ONNX alignment model at {MODEL_PATH}: {exc}"
        ) from exc
    if not inputs or not outputs or len(inputs[0].shape) != 2:
        raise AlignmentModelIncompatible(
            "The configured ONNX model must accept [batch, 16 kHz samples] and return CTC logits."
        )
    _SESSION = session
    return session


def _read_audio(path):
    """Decode mono 16 kHz float32 audio; the model normalizes the waveform."""
    import subprocess

    np = _numpy()
    command = [
        settings.ffmpeg, "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, timeout=180, check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg was not found for CTC audio decoding.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Could not decode audio for CTC alignment.") from exc
    audio = np.frombuffer(result.stdout, dtype="<f4").copy()
    max_samples = max(1, int(settings.alignment_max_audio_seconds)) * 16000
    if audio.size > max_samples:
        raise AlignmentAudioTooLong(
            f"Audio exceeds the configured CTC alignment limit of {settings.alignment_max_audio_seconds} seconds."
        )
    if audio.size < 1600:
        raise ValueError("Audio is too short for CTC alignment.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid samples.")
    return audio.reshape(1, -1)


def _normalize_word(word):
    value = unicodedata.normalize("NFC", str(word)).casefold()
    # Matras, virama and nukta are part of the acoustic target in Devanagari.
    return "".join(char for char in value if char.isalnum() or unicodedata.category(char).startswith("M") or char == "'")


def _make_target(lyrics, vocab):
    """Encode the supplied source script; words and line boundaries are retained."""
    lines = [line for line in str(lyrics).splitlines() if line.strip()]
    if not lines:
        raise ValueError("Supplied lyrics are empty.")
    chars, word_positions, word_texts, line_word_indices = [], [], [], []
    for line in lines:
        current_line = []
        for word in re.findall(r"\S+", line):
            normalized = _normalize_word(word)
            if not normalized:
                continue
            word_index = len(word_texts)
            positions = []
            if chars:
                chars.append(" ")
            for char in normalized:
                if char not in vocab:
                    raise AlignmentModelIncompatible(
                        f"The installed CTC tokenizer does not support supplied character {char!r}; no alignment was attempted."
                    )
                positions.append(len(chars))
                chars.append(char)
            word_positions.append(positions)
            word_texts.append(word)
            current_line.append(word_index)
        line_word_indices.append(current_line)
    if not chars or len(chars) > MAX_TARGET_CHARACTERS:
        raise ValueError(f"Lyrics are empty or exceed the {MAX_TARGET_CHARACTERS}-character alignment limit.")
    return chars, word_positions, word_texts, lines, line_word_indices


def _ctc_viterbi(logits, target_ids, blank_id=0):
    """Find the highest-scoring monotonic CTC path for the given character sequence."""
    np = _numpy()
    frames, vocabulary_size = logits.shape
    if not target_ids:
        raise ValueError("CTC target contains no characters.")
    if any(token_id < 0 or token_id >= vocabulary_size for token_id in target_ids):
        raise AlignmentModelIncompatible("CTC target contains a token outside the model vocabulary.")
    minimum_frames = len(target_ids) + sum(
        left == right for left, right in zip(target_ids, target_ids[1:])
    )
    if frames < minimum_frames:
        raise ValueError("Audio is too short for the supplied lyric sequence.")

    unique_ids = list(dict.fromkeys([blank_id, *target_ids]))
    id_to_col = {token_id: index for index, token_id in enumerate(unique_ids)}
    emissions = np.empty((frames, len(unique_ids)), dtype=np.float32)
    for start in range(0, frames, 128):
        end = min(frames, start + 128)
        chunk = logits[start:end]
        maximum = np.max(chunk, axis=1, keepdims=True)
        normalizer = maximum + np.log(
            np.exp(chunk - maximum).sum(axis=1, keepdims=True)
        )
        for col, token_id in enumerate(unique_ids):
            emissions[start:end, col] = chunk[:, token_id] - normalizer[:, 0]

    state_ids = [blank_id]
    state_cols = [id_to_col[blank_id]]
    for token_id in target_ids:
        state_ids.extend([token_id, blank_id])
        state_cols.extend([id_to_col[token_id], id_to_col[blank_id]])
    state_ids = np.asarray(state_ids, dtype=np.int32)
    states = len(state_ids)
    can_skip = (
        (state_ids[2:] != blank_id)
        & (state_ids[2:] != state_ids[:-2])
    )
    negative = np.float32(-1e30)
    previous = np.full(states, negative, dtype=np.float32)
    previous[0] = emissions[0, state_cols[0]]
    previous[1] = emissions[0, state_cols[1]]
    back = np.zeros((frames, states), dtype=np.int8)
    for frame in range(1, frames):
        current = previous.copy()
        better = previous[:-1] > current[1:]
        current[1:][better] = previous[:-1][better]
        back[frame, 1:][better] = 1
        skip_better = can_skip & (previous[:-2] > current[2:])
        current[2:][skip_better] = previous[:-2][skip_better]
        back[frame, 2:][skip_better] = 2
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


def _display_lines(original_lines, display_text, language):
    from app.services.lyrics.romanizer import romanize_text

    if display_text is None:
        return [romanize_text(line, language) for line in original_lines]
    display_lines = str(display_text).splitlines()
    if len(display_lines) != len(original_lines):
        raise ValueError("Romanized display lyrics must preserve the supplied lyric line count.")
    for original, display in zip(original_lines, display_lines):
        source_words = [word for word in re.findall(r"\S+", original) if _normalize_word(word)]
        display_words = [word for word in re.findall(r"\S+", display) if _normalize_word(word)]
        if len(source_words) != len(display_words):
            raise ValueError("Romanized display lyrics must preserve the source word count and order.")
        for source_word, display_word in zip(source_words, display_words):
            if any("\u0900" <= char <= "\u097f" for char in display_word):
                raise ValueError("Romanized display lyrics must use Latin/Roman text, not Devanagari.")
            expected = _normalize_word(romanize_text(source_word, language))
            actual = _normalize_word(display_word)
            if expected and actual and SequenceMatcher(None, expected, actual).ratio() < 0.65:
                raise ValueError(
                    "Romanized display lyrics must preserve each source word in the same order; correct the source lyrics too if wording changed."
                )
    return display_lines


def align_audio_reference(
    audio_path, lyrics, offset_seconds=0.0, calibration_ms=0.0,
    language=None, display_text=None,
):
    """Force-align supplied source-script words and retain separate display spelling.

    Posterior thresholds are conservative operational heuristics, not calibrated
    probabilities. Every output remains marked as unverified against singing.
    """
    np = _numpy()
    from app.services.lyrics.romanizer import romanize_word
    vocab = _load_vocab()
    chars, word_positions, word_texts, lines, line_indices = _make_target(lyrics, vocab)
    shown_lines = _display_lines(lines, display_text, language)
    display_words = [
        word for line in shown_lines for word in re.findall(r"\S+", line)
        if _normalize_word(word)
    ]
    if len(display_words) != len(word_texts):
        raise ValueError("Romanized display words do not correspond one-to-one with supplied lyric words.")

    audio = _read_audio(audio_path)
    session = _load_session()
    try:
        logits_result = session.run(
            None, {session.get_inputs()[0].name: audio}
        )[0]
    except Exception as exc:
        raise AlignmentModelIncompatible(f"CTC model inference failed: {exc}") from exc
    if logits_result.ndim != 3 or logits_result.shape[0] != 1 or logits_result.shape[2] != len(vocab):
        raise AlignmentModelIncompatible(
            f"CTC output must have shape [1, frames, {len(vocab)}]; got {logits_result.shape}."
        )
    logits = logits_result[0]
    target_ids = [vocab[char] for char in chars]
    path, emissions, id_to_col = _ctc_viterbi(logits, target_ids)
    blank_col = id_to_col[0]
    min_posterior = max(0.0, min(1.0, float(settings.alignment_min_token_posterior)))
    min_margin = max(-1.0, min(1.0, float(settings.alignment_min_word_margin)))

    words = []
    for word, display_word, positions in zip(word_texts, display_words, word_positions):
        selected_frames, token_scores, margins = [], [], []
        for position in positions:
            state_index = 2 * position + 1
            frames = np.flatnonzero(path == state_index)
            if frames.size:
                selected_frames.extend(frames.tolist())
                token_col = id_to_col[target_ids[position]]
                token_probability = np.exp(emissions[frames, token_col])
                blank_probability = np.exp(emissions[frames, blank_col])
                token_scores.extend(token_probability.tolist())
                margins.extend((token_probability - blank_probability).tolist())

        posterior = float(np.mean(token_scores)) if token_scores else 0.0
        margin = float(np.mean(margins)) if margins else -1.0
        accepted = bool(selected_frames) and posterior >= min_posterior and margin >= min_margin
        if accepted:
            start = max(0.0, min(float(audio.shape[1]) / 16000,
                                 min(selected_frames) * FRAME_SECONDS + calibration_ms / 1000.0))
            end = max(start + 0.001, min(float(audio.shape[1]) / 16000,
                                         (max(selected_frames) + 1) * FRAME_SECONDS + calibration_ms / 1000.0))
            start_value, end_value = round(start, 3), round(end, 3)
            original_start = round(float(offset_seconds) + start, 3)
            original_end = round(float(offset_seconds) + end, 3)
        else:
            start_value = end_value = original_start = original_end = None
        words.append({
            "text": word,
            "original_text": word,
            "display_text": display_word,
            **romanize_word(word, language, display_word),
            "start_seconds": start_value,
            "end_seconds": end_value,
            "original_start_seconds": original_start,
            "original_end_seconds": original_end,
            "confidence": round(posterior, 4) if selected_frames else None,
            "alignment_confidence": round(posterior, 4) if selected_frames else None,
            "ctc_token_posterior_mean": round(posterior, 4) if selected_frames else None,
            "ctc_token_blank_margin_mean": round(margin, 4) if selected_frames else None,
            "uncertain": not accepted,
            "matched": accepted,
            "timestamp_assigned": accepted,
            "timing_warning": None if accepted else "low_ctc_posterior_or_blank_margin",
        })

    segments = []
    word_index = 0
    for line, shown_line, indices in zip(lines, shown_lines, line_indices):
        line_words = words[word_index:word_index + len(indices)]
        word_index += len(indices)
        timed = [word for word in line_words if word["timestamp_assigned"]]
        segments.append({
            "text": line,
            "original_text": line,
            "display_text": shown_line,
            "romanized_text": shown_line,
            "start_seconds": min((word["start_seconds"] for word in timed), default=None),
            "end_seconds": max((word["end_seconds"] for word in timed), default=None),
            "original_start_seconds": min((word["original_start_seconds"] for word in timed), default=None),
            "original_end_seconds": max((word["original_end_seconds"] for word in timed), default=None),
            "confidence": None,
            "alignment_confidence": round(float(np.mean([word["alignment_confidence"] for word in timed])), 4) if timed else None,
            "words": line_words,
        })

    total = len(words)
    aligned = sum(word["timestamp_assigned"] for word in words)
    ratio = aligned / max(1, total)
    confidence_values = [word["alignment_confidence"] for word in words if word["timestamp_assigned"]]
    confidence = round(float(np.mean(confidence_values)), 4) if confidence_values else 0.0
    if aligned == 0:
        status = "low_confidence" if any(word["ctc_token_posterior_mean"] is not None for word in words) else "unmatched"
    elif aligned < total:
        status = "partial_alignment"
    else:
        status = "aligned_unverified"

    return segments, {
        "status": status,
        "validation": "ctc_posterior_heuristic_unverified_for_singing",
        "matched_ratio": round(ratio, 4),
        "matched_words": aligned,
        "reference_words": total,
        "unmatched_reference_words": [word["text"] for word in words if not word["timestamp_assigned"]],
        "timestamped_words": aligned,
        "untimestamped_words": total - aligned,
        "alignment_confidence": confidence,
        "thresholds": {
            "minimum_mean_token_posterior": min_posterior,
            "minimum_mean_token_blank_margin": min_margin,
        },
        "timings_source": "mimia_student_omnilingual_ctc_forced_alignment",
        "model": MODEL_PATH.name,
        "tokenizer": TOKENS_PATH.name,
        "frame_seconds": FRAME_SECONDS,
        "language": language,
        "language_support_basis": "Mimia model card states FLEURS 102-language training; Hindi and Nepali are included in FLEURS.",
        "synchronization_offset_ms": float(calibration_ms),
    }
