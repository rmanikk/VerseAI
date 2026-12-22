# Phase E • Experimental singing offsets

## Decision

Use for human preview only. The result follows more of the three inspected notes, but some releases still sound cut short. No independent, manually annotated onset/offset reference was available. The listening checks used the same track as development, so they cannot establish accuracy or generalization. The algorithm cannot fix a wrong word, early onset or CTC interval that already runs too long.

## Method

The original English CTC JSON fixes the words, ordering, acceptance gates, confidence and onset times. The original VTT must reproduce from that JSON. The Phase D full4 cache supplies competing nonblank, nonseparator token evidence. The model was not rerun. The exact INT8 checkpoint hash was verified. The [export documentation](https://huggingface.co/redbaty/ytm-lyrics-aligner) explains that the pitch and vocal activity outputs were omitted. CTC blanks and separators occur inside sustained vowels in this recording, so neither is treated as a vocal ending.

[Huang et al.](https://arxiv.org/abs/2202.01646) found benefits from pitch and boundary information in lyrics alignment. [Salamon's melody extraction overview](https://www.justinsalamon.com/melody-extraction.html) describes grouping spectral peaks into pitch contours. This experiment uses a simpler hand-designed detector, without training or separating stems.

1. Keep CTC onsets. Pitch attacks and note changes are ambiguous in a full mix, particularly across consonants and melismas. No global shift was supported by the Phase D repeat checks.
2. Decode the original stereo mix at 16 kHz. Compute a Hann-windowed 80 ms spectrum every 20 ms. Subtract scaled side magnitude from mid magnitude to attenuate off-center instruments. This is an activity proxy for this stereo mix. It can track centered instruments and miss off-center or breathy vocals.
3. Use a harmonic sum over pitches spaced a quarter semitone apart, discounting the strongest partial. Also consider a concentrated single tone when overtones fade. Compare channel focus, local harmonic contrast and track-relative level. These are experimental signal gates, independent of CTC acceptance.
4. Anchor the contour in the final 40 ms of an accepted word. Require two continuous frames before bridging a dropout of up to 40 ms. Reject added intervals with less than 75% activity or less than 60 ms of continuation. Stop at a pitch discontinuity, competing character probability of 0.5, next onset minus 80 ms, or four seconds of added duration. Never restart after a break. Keep the prior interval when the next word is rejected. The limits constrain the search and do not assign a duration by themselves.
5. Preserve raw start and end fields and use the refined last accepted word for the line end. Track each occurrence separately. Do not duplicate timings across repeated lines or subdivide a vocal run into invented syllables.

## Results on the retained song

152 of 257 accepted words changed, all offsets. No onsets changed. 16 line endings changed. The three rejected positions remained null. Added duration was 44.30 seconds in total, with a median of 180 ms among changed words and a maximum of 3,120 ms.

| Metric | CTC | Refined |
|---|---:|---:|
| Duration in ms, min / P25 / median / P75 / max | 20 / 60 / 100 / 160 / 3860 | 20 / 100 / 240 / 500 / 4260 |
| Mean duration in ms | 240.1 | 412.5 |
| At most 60 ms | 85 | 36 |
| At least 1500 ms | 6 | 7 |
| Word overlaps | 0 | 0 |
| Cues inside checked instrumental ranges | 0 | 0 |

The gaps at 0–19, 214.1–232 and 276–284 seconds were checked by listening and used only for the audit. There is no exhaustive instrumental ground truth. In particular, the sustained note at 210.30 s ends at 213.76 s before the break. Its release is still faintly audible at the cut. The opening word now ends at 20.62 s instead of 20.00 s, near the consonant transition. The final word ends at 274.60 s instead of 273.62 s, with an audible fading tail. No verified word-level error in milliseconds is claimed.

On repeated chorus lines 10, 24 and 34, the same word began at 80.98, 168.32 and 242.54 s. Its endings changed from 83.38 to 83.92, 170.64 to 171.70 and 244.82 to 245.14 s. Differences in the amount of extension warrant manual review. The accepted run on line 27 ends at 188.90 instead of 188.50 s. The runs at line 13 word 1 and line 37 word 2, and line 32 word 8, retain no timing. Numbers count nonempty lines.

Phase D measured 446.79 s for processing and 1,311.4 MiB peak worker memory. The separate Phase E worker took 3.631 s and peaked at 85.7 MiB. This includes cached evidence, stereo decoding and refinement, excluding checkpoint verification, preview rendering and file export. Peak memory is the Python process working set, excluding FFmpeg. The jobs run sequentially. The combined estimate is 450.42 s, not a new full inference measurement.

## Reproduce

From the project root, run the following with the retained song, Phase D full4 cache and experimental English checkpoint present.

```powershell
.\.venv\Scripts\python.exe -m scripts.phase_e
.\.venv\Scripts\python.exe -m scripts.phase_e_preview
.\.venv\Scripts\python.exe -m pytest -q
```

Artifacts are written under temp/phase-e. The MP4 shows the original highlights above the experimental ones, with dim lyric context for comparison. Only colored highlights represent timed intervals. Both previews use one unshifted audio track. Use words.csv to inspect every occurrence and refined.json for the complete metadata. The original CTC diagnostics remain unchanged.
