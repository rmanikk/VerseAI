"""Local CTC forced alignment for supplied lyrics; never transcribes or rewrites them."""

import hashlib
import re
import logging
import math
import subprocess
import tempfile
import threading
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from app.core.config import settings
from app.services.synchronization import music


MODEL_PATH = settings.alignment_model_path
TOKENS_PATH = settings.alignment_tokens_path
FRAME_SECONDS = 0.020  # Omnilingual CTC model card: output logits are 50 Hz.
MAX_TARGET_CHARACTERS = 5000
_SESSION = None
_SESSION_KEY = None
_VOCAB = None
_SESSION_LOAD_SECONDS = None
_SESSION_LOCK = threading.RLock()
log = logging.getLogger(__name__)
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 320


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


def _missing_asset(label, path):
    return (
        f"CTC {label} is missing at {path}. Expected directory: {path.parent}. "
        "Run python -m scripts.install_alignment from the VerseAI project root (see README.md)."
    )


def check_alignment_assets():
    for path in (music.ROOT / music.MODEL, music.ROOT / "vocab.json", music.OMNI_PATH):
        if not path.is_file():
            log.warning("Missing supplied-lyrics asset %s. See README.md for model setup.", path)
    for label, path in (("tokenizer", TOKENS_PATH), ("alignment model", MODEL_PATH)):
        if not path.is_file():
            log.warning("%s", _missing_asset(label, path))


def _load_vocab():
    global _VOCAB
    if not TOKENS_PATH.is_file():
        raise AlignmentModelUnavailable(
            _missing_asset("tokenizer", TOKENS_PATH)
        )
    if _VOCAB is not None:
        return _VOCAB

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


def _checkpoint(route):
    if route == "music":
        return music.ROOT / music.MODEL, music.REV, music.HASHES[music.MODEL]
    if route == "omni":
        return music.OMNI_PATH, music.OMNI_REV, music.OMNI_HASH
    if route == "legacy":
        return MODEL_PATH, None, None
    raise ValueError(f"Unknown alignment route {route!r}")


def _load_session(route="legacy"):
    with _SESSION_LOCK:
        return _load_session_locked(route)


def _load_session_locked(route):
    global _SESSION, _SESSION_KEY, _SESSION_LOAD_SECONDS
    path, revision, digest = _checkpoint(route)
    key = (route, path, revision)
    if _SESSION is not None and _SESSION_KEY == key:
        return _SESSION
    _SESSION = _SESSION_KEY = None
    if not path.is_file():
        if digest:
            raise AlignmentModelUnavailable(f"Missing {route} checkpoint {path}. See README.md for model setup.")
        raise AlignmentModelUnavailable(_missing_asset("alignment model", path))
    if digest:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise AlignmentModelIncompatible(f"SHA-256 mismatch for {path}")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise AlignmentModelUnavailable(
            "CTC alignment requires onnxruntime and NumPy. Install requirements-alignment.txt."
        ) from exc

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4 if route == "music" else max(1, settings.alignment_cpu_threads)
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    started = time.monotonic()
    try:
        session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
    except Exception as exc:
        raise AlignmentModelIncompatible(
            f"Could not load the configured ONNX alignment model at {path}: {exc}"
        ) from exc
    if route == "music":
        if ([(i.name, i.type) for i in inputs] != [("features", "tensor(float)"), ("attention_mask", "tensor(int64)")]
                or inputs[0].shape[-1] != 160 or not outputs or outputs[0].shape[-1] != 921):
            raise AlignmentModelIncompatible(f"Invalid W2V-BERT graph contract at {path}")
    elif not inputs or not outputs or len(inputs[0].shape) != 2:
        raise AlignmentModelIncompatible(
            "The configured ONNX model must accept [batch, 16 kHz samples] and return CTC logits."
        )
    _SESSION = session
    _SESSION_KEY = key
    _SESSION_LOAD_SECONDS = round(time.monotonic() - started, 3)
    log.info("CTC model %s revision=%s loaded in %.3fs", path, revision, _SESSION_LOAD_SECONDS)
    return session


def unload_alignment_model():
    """Drop the shared session after a job stage on memory-constrained hosts."""
    global _SESSION, _SESSION_KEY
    with _SESSION_LOCK:
        _SESSION = None
        _SESSION_KEY = None


def _iter_audio_chunks(path):
    """Decode to disk, then read overlapping model windows on the 50 Hz grid.

    Only core frames are retained. Overlap supplies acoustic context at seams.
    The decode limit includes one extra second solely to detect and reject
    overlong audio, never to silently truncate an accepted recording.
    """
    np = _numpy()
    limit = max(1, int(settings.alignment_max_audio_seconds))
    if not 1 <= settings.alignment_chunk_seconds <= 30 or not 1 <= settings.alignment_overlap_seconds <= 5:
        raise ValueError("CTC chunk seconds must be 1–30 and overlap seconds must be 1–5.")
    core_samples = max(1, int(settings.alignment_chunk_seconds)) * SAMPLE_RATE
    overlap_samples = max(1, int(settings.alignment_overlap_seconds)) * SAMPLE_RATE
    command = [
        settings.ffmpeg, "-y", "-v", "error", "-threads", "1", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "16000", "-t", str(limit + 1),
        "-f", "f32le",
    ]
    with tempfile.TemporaryDirectory(dir=Path(path).parent) as tmp:
        decoded = Path(tmp) / "ctc.f32"
        try:
            subprocess.run(command + [str(decoded)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, timeout=180, check=True)
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg was not found for CTC audio decoding.") from exc
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("Could not decode audio for CTC alignment.") from exc
        size = decoded.stat().st_size
        if size % 4:
            raise ValueError("Decoded audio has an incomplete sample.")
        samples = size // 4
        if samples > limit * SAMPLE_RATE:
            raise AlignmentAudioTooLong(f"Audio exceeds the configured CTC alignment limit of {limit} seconds.")
        if samples < 1600:
            raise ValueError("Audio is too short for CTC alignment.")
        with decoded.open("rb") as stream:
            for core_start in range(0, samples, core_samples):
                core_end = min(samples, core_start + core_samples)
                left = max(0, core_start - overlap_samples)
                right = min(samples, core_end + overlap_samples)
                stream.seek(left * 4)
                audio = np.fromfile(stream, dtype="<f4", count=right - left)
                if audio.size != right - left or not np.isfinite(audio).all():
                    raise ValueError("Decoded audio contains invalid or missing samples.")
                first = (core_start - left) // SAMPLES_PER_FRAME
                # Include the final partial frame only if the model emits it.
                count = (core_end - core_start) // SAMPLES_PER_FRAME
                yield audio.reshape(1, -1), first, first + count, samples / SAMPLE_RATE


def _project_logits(logits, unique_ids, vocabulary_size):
    """Keep only target/blank log probabilities, using bounded softmax blocks."""
    np = _numpy()
    if logits.ndim != 2 or logits.shape[1] != vocabulary_size:
        raise AlignmentModelIncompatible(
            f"CTC output must have shape [1, frames, {vocabulary_size}]; got {logits.shape}."
        )
    result = np.empty((logits.shape[0], len(unique_ids)), dtype=np.float32)
    for start in range(0, len(logits), 32):
        block = logits[start:start + 32]
        maximum = np.max(block, axis=1, keepdims=True)
        normalizer = maximum + np.log(np.exp(block - maximum).sum(axis=1, keepdims=True))
        result[start:start + len(block)] = block[:, unique_ids] - normalizer
    if not np.isfinite(result).all():
        raise AlignmentModelIncompatible("CTC model returned non-finite scores.")
    return result


def _infer_emissions(path, session, target_ids, vocabulary_size, route="legacy"):
    chunks = _iter_audio_chunks(path)
    try:
        return _collect_emissions(chunks, session, target_ids, vocabulary_size, route)
    finally:
        # A traceback can retain a suspended decoder and its open file on Windows.
        if hasattr(chunks, "close"):
            chunks.close()


def _collect_emissions(chunks, session, target_ids, vocabulary_size, route):
    np = _numpy()
    unique_ids = list(dict.fromkeys([0, *target_ids]))
    if any(i < 0 or i >= vocabulary_size for i in unique_ids):
        raise AlignmentModelIncompatible("CTC target contains a token outside the model vocabulary.")
    store, cursor, duration = None, 0, 0.0
    for audio, first, stop, duration in chunks:
        if store is None:
            capacity = max(1, math.ceil(duration / FRAME_SECONDS))
            needed = capacity * len(unique_ids) * 4
            if needed > max(1, settings.alignment_max_emission_mb) * 1024 * 1024:
                raise ValueError("CTC target scores exceed the configured memory budget; align a shorter passage.")
            store = np.empty((capacity, len(unique_ids)), dtype=np.float32)
        try:
            if route == "music":
                features = music.features(audio)
                feed = {"features": features, "attention_mask": np.ones(features.shape[:2], np.int64)}
            else:
                if route == "omni":
                    audio = (audio - audio.mean()) / max(float(audio.std()), 1e-7)
                feed = {session.get_inputs()[0].name: audio}
            output = session.run(None, feed)[0]
        except Exception as exc:
            raise AlignmentModelIncompatible(f"CTC inference failed for {_checkpoint(route)[0]}: {exc}") from exc
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != vocabulary_size:
            raise AlignmentModelIncompatible(
                f"CTC output must have shape [1, frames, {vocabulary_size}]; got {output.shape}."
            )
        # Convolutional front ends can omit the last one or two grid frames.
        # Never pad or synthesize emissions for those frames.
        if stop is not None and output.shape[1] + 2 < stop:
            raise AlignmentModelIncompatible("CTC model frame rate does not match the configured 50 Hz timebase.")
        if (stop is not None and output.shape[1] < stop
                and cursor + stop - first < int(duration / FRAME_SECONDS + 1e-6)):
            raise AlignmentModelIncompatible("CTC model omitted frames inside an audio window.")
        projected = _project_logits(output[0, first:stop], unique_ids, vocabulary_size)
        if cursor + len(projected) > len(store):
            raise AlignmentModelIncompatible("CTC output exceeds the configured 50 Hz timebase.")
        store[cursor:cursor + len(projected)] = projected
        cursor += len(projected)
        del output, audio, feed, projected
        if route == "music":
            del features
    if store is None or not cursor:
        raise ValueError("Audio contains no CTC frames.")
    return store[:cursor], {v: i for i, v in enumerate(unique_ids)}, duration


def _normalize_word(word):
    value = unicodedata.normalize("NFC", str(word).replace("\u2019", "'").lower())
    # Matras, virama and nukta are part of the acoustic target in Devanagari.
    return "".join(char for char in value if char.isalnum() or unicodedata.category(char).startswith("M") or char == "'")


def _make_target(lyrics, vocab, route="legacy"):
    """Encode the supplied source script; words and line boundaries are retained."""
    lines = [line for line in str(lyrics).splitlines() if line.strip()]
    if not lines:
        raise ValueError("Supplied lyrics are empty.")
    chars, word_positions, word_texts, line_word_indices = [], [], [], []
    for line in lines:
        current_line = []
        for word in re.findall(r"\S+", line):
            normalized = music.normalize(word) if route == "music" else _normalize_word(word)
            if not normalized:
                continue
            word_index = len(word_texts)
            positions = []
            if route == "music":
                chars.append("|")
            elif chars:
                chars.append(" ")
            for char in normalized:
                if char not in vocab:
                    raise AlignmentModelIncompatible(
                        f"The CTC tokenizer does not support supplied character {char!r} (U+{ord(char):04X}, "
                        f"{unicodedata.name(char, 'unknown')}). Check the source script and model coverage."
                    )
                positions.append(len(chars))
                chars.append(char)
            word_positions.append(positions)
            word_texts.append(word)
            current_line.append(word_index)
        line_word_indices.append(current_line)
    if chars and route == "music":
        chars.append("|")
    if not chars or len(chars) > MAX_TARGET_CHARACTERS:
        raise ValueError(f"Lyrics are empty or exceed the {MAX_TARGET_CHARACTERS}-character alignment limit.")
    return chars, word_positions, word_texts, lines, line_word_indices


def _ctc_viterbi(logits, target_ids, blank_id=0):
    """Compatibility helper for callers holding logits."""
    np = _numpy()
    unique_ids = list(dict.fromkeys([blank_id, *target_ids]))
    vocabulary_size = logits.shape[1]
    if any(i < 0 or i >= vocabulary_size for i in unique_ids):
        raise AlignmentModelIncompatible("CTC target contains a token outside the model vocabulary.")
    emissions = _project_logits(logits, unique_ids, vocabulary_size)
    columns = {token_id: index for index, token_id in enumerate(unique_ids)}
    return _ctc_path(emissions, columns, target_ids, blank_id), emissions, columns


def _ctc_path(emissions, id_to_col, target_ids, blank_id=0, trace_dir=None):
    """Find a monotonic path using compact emissions and disk-backed large traces."""
    np = _numpy()
    frames = emissions.shape[0]
    if not target_ids:
        raise ValueError("CTC target contains no characters.")
    if any(token_id not in id_to_col for token_id in [blank_id, *target_ids]):
        raise AlignmentModelIncompatible("CTC target contains a token outside the model vocabulary.")
    minimum_frames = len(target_ids) + sum(
        left == right for left, right in zip(target_ids, target_ids[1:])
    )
    if frames < minimum_frames:
        raise ValueError("Audio is too short for the supplied lyric sequence.")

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
    # Large backtracking tables live on disk. Close the mapping before deleting
    # its directory on Windows. Each row's zero transitions must be initialized.
    with tempfile.TemporaryDirectory(dir=trace_dir) as tmp:
        if frames * states > 32 * 1024 * 1024:
            back = np.memmap(Path(tmp) / "trace.i8", mode="w+", dtype=np.int8, shape=(frames, states))
        else:
            back = np.zeros((frames, states), dtype=np.int8)
        try:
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
            if previous[states - 2] > previous[states - 1]:
                final_state = states - 2
            if previous[final_state] <= negative / 2:
                raise ValueError("No valid CTC alignment path was found.")
            path = np.empty(frames, dtype=np.int32)
            state = final_state
            for frame in range(frames - 1, -1, -1):
                path[frame] = state
                if frame:
                    state -= int(back[frame, state])
            return path
        finally:
            if isinstance(back, np.memmap):
                back._mmap.close()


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
    language=None, display_text=None, supplied=False,
):
    """Force-align supplied source-script words and retain separate display spelling.

    Posterior thresholds are conservative operational heuristics, not calibrated
    probabilities. Every output remains marked as unverified against singing.
    """
    np = _numpy()
    from app.services.lyrics.romanizer import romanize_word
    route, mixed = music.select(lyrics, language) if supplied else ("legacy", False)
    checkpoint, revision, digest = _checkpoint(route)
    tokenizer = music.ROOT / "vocab.json" if route == "music" else TOKENS_PATH
    if route == "music":
        try:
            vocab = music.load_vocab()
        except OSError as exc:
            raise AlignmentModelUnavailable(f"Cannot read W2V-BERT vocabulary at {tokenizer}: {exc}") from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise AlignmentModelIncompatible(f"Invalid W2V-BERT vocabulary at {tokenizer}: {exc}") from exc
    else:
        vocab = _load_vocab()
        if route == "omni":
            data = tokenizer.read_bytes()
            oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if oid != "79e577f84739d13de8d1f128aa2a16d0a842b9c7":
                raise AlignmentModelIncompatible(f"Omnilingual tokenizer mismatch at {tokenizer}")
    chars, word_positions, word_texts, lines, line_indices = _make_target(lyrics, vocab, route)
    shown_lines = _display_lines(lines, display_text, language)
    display_words = [
        word for line in shown_lines for word in re.findall(r"\S+", line)
        if (music.normalize(word) if route == "music" else _normalize_word(word))
    ]
    if len(display_words) != len(word_texts):
        raise ValueError("Romanized display words do not correspond one-to-one with supplied lyric words.")

    session = _load_session(route)
    target_ids = [vocab[char] for char in chars]
    emissions, id_to_col, audio_duration = _infer_emissions(audio_path, session, target_ids, len(vocab), route)
    path = _ctc_path(emissions, id_to_col, target_ids, trace_dir=Path(audio_path).parent)
    blank_col = id_to_col[0]
    min_posterior = max(0.0, min(1.0, float(settings.alignment_min_token_posterior)))
    min_margin = max(-1.0, min(1.0, float(settings.alignment_min_word_margin)))

    words = []
    for word, display_word, positions in zip(word_texts, display_words, word_positions):
        selected_frames, token_scores, margins = [], [], []
        for position in positions:
            state_index = 2 * position + 1
            left = int(np.searchsorted(path, state_index, side="left"))
            right = int(np.searchsorted(path, state_index, side="right"))
            frames = np.arange(left, right)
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
            start = max(0.0, min(audio_duration,
                                 min(selected_frames) * FRAME_SECONDS + calibration_ms / 1000.0))
            end = max(0.0, min(audio_duration,
                               (max(selected_frames) + 1) * FRAME_SECONDS + calibration_ms / 1000.0))
            accepted = round(end, 3) > round(start, 3)
        if accepted:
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
        "timings_source": {
            "music": "w2v_bert_music_ctc_forced_alignment",
            "omni": "omnilingual_300m_ctc_forced_alignment",
            "legacy": "configured_waveform_ctc_forced_alignment",
        }[route],
        "best_word_blank_margin": max(w["ctc_token_blank_margin_mean"] for w in words),
        "median_word_posterior": round(float(np.median([w["ctc_token_posterior_mean"] for w in words])), 4),
        "model": checkpoint.name,
        "model_revision": revision,
        "model_sha256": digest,
        "experimental_fallback": route == "omni",
        "mixed_scripts": mixed,
        "training_coverage": {"music": "music_lyrics_ctc", "omni": "experimental_speech", "legacy": "unverified"}[route],
        "model_last_load_seconds": _SESSION_LOAD_SECONDS,
        "tokenizer": tokenizer.name,
        "frame_seconds": FRAME_SECONDS,
        "language": language,
        "language_support_basis": {
            "music": "W2V-BERT Music Lyrics CTC, English Latin-script lyrics.",
            "omni": "Experimental Omnilingual speech fallback. Singing accuracy is unverified.",
            "legacy": "Configured waveform CTC model for transcription timing.",
        }[route],
        "synchronization_offset_ms": float(calibration_ms),
    }
