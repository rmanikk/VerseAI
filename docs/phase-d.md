# Phase D • English singing alignment

The experiment uses the retained 285.935-second English MP3, the saved music-english JSON and WebVTT, and the local MIT W2V-BERT Music INT8 export. All outputs are experimental. No API, authentication, environment, or production model selection changes are required.

## Full-song result and decision

Keep four CPU threads, ALL graph optimizations, CPU arena and memory patterns enabled, 10-second cores and two seconds of context per side for offline experiments. The selected configuration processed the full 285.935-second song with 442.43 s of inference, 444.10 s including decode, features and cache writes, and 2.69 s for projection and alignment. Total measured processing was 446.79 s (7 min 27 s), plus 1.95 s session load. This excludes interpreter startup, integrity checks and the separate replay process startup. Peak worker working set was 1,311.4 MiB. The previous full run took 1,754.48 s and peaked at 1,073.8 MiB. The observed 3.93× improvement includes differences in available memory and cannot be assigned to thread count alone.

The 29 full-vocabulary emission files occupy 52,670,176 bytes. A temporary single-word substitution re-decoded in 2.38 s without running ONNX. The original input retained 257/260 accepted words and a median posterior of 0.9771, with no interval or acceptance changes. The in-memory WebVTT rendering matched the saved file after newline normalization. There is no reason to replace the preview. The checkpoint passed its pinned SHA-256 check before and after the run. The regression suite passed 83 tests.

The faster path is suitable for offline review. Automatic publishing remains unsafe because word boundaries truncate sustained notes and the confidence gate accepts some incorrect sequences. Obtain independently labeled onsets and offsets for long holds, ad-libs and repeats before changing cue durations or declaring timestamp accuracy.

## Measurements

Windows CPU, ONNX Runtime 1.32.0, sequential graph execution, one inter-op thread. The local providers were CPU and Azure. Only CPU was appropriate for the offline test. No GPU provider was installed. Each row ran in a fresh process. Peak working set includes session initialization and excludes FFmpeg. Wall time includes audio decoding, feature extraction, inference and writing scores, excluding session load and Viterbi replay.

The paired thread test used 20–30, 30–40 and 250–260 seconds, with two seconds of context on each side. The core duration was 30 seconds and total model input was 42 seconds. Graph optimization was ALL. CPU arena and memory pattern reuse were off. These are one-pass measurements. Available RAM varied from 793 to 1,535 MiB before session construction, so differences cannot be attributed solely to thread count.

| Intra-op threads | Load s | Inference s | Wall s | Peak MiB |
|---:|---:|---:|---:|---:|
| 1 | 2.85 | 170.91 | 171.58 | 1072.5 |
| 2 | 2.69 | 115.99 | 116.81 | 1152.3 |
| 4 | 2.81 | 81.05 | 81.72 | 1152.8 |

Four-thread variants below cover only 20–40 seconds. Boundary differences compare the same 24-word excerpt against a one-thread excerpt decode. The 23 accepted words were the same for all settings. Short excerpts have different decoding context from a full track.

| Graph / memory | Core + context each side | Inference s | Peak MiB | Changed boundaries |
|---|---|---:|---:|---:|
| ALL | 10 + 2 s | 51.52 | 1152.8 | 0 |
| EXTENDED | 10 + 2 s | 65.64 | 1031.8 | 0 |
| ALL with arena and memory patterns | 10 + 2 s | 45.60 | 1211.3 | 0 |
| ALL | 20 + 2 s | 47.13 | 1975.1 | 6, up to 20 ms |
| ALL | 10 + 1 s | 33.48 | 1023.4 | 11, up to 20 ms |

The one-second overlap was fastest but changed 11 of 46 accepted boundaries. Use the four-thread arena configuration for further validation with the original context. A larger core substantially increased peak memory. The frontend scratch-buffer variant was bit-identical for all 29 windows. On three windows with six alternating repetitions, its median was 27.4 ms versus 32.7 ms and its peak traced allocations were 12.49 versus 14.02 MiB. The full run used the original feature function.

## Preview audit

All 257 highlighted word occurrences match their original line, position, and millisecond times in the exported JSON. All intervals are positive, ordered, within the audio, and non-overlapping. Lines span their first and last accepted word. Of 39 nonempty lines, 36 have every word timed, two are partial, and one has no time. There are 47 distinct repeated word types and six repeated line groups. The first and last cues span 19.84–20.00 and 273.58–273.62 seconds.

No independently annotated reference file was found. Listening checks were performed on the original mix near 19, 79, 96, 136, 166, 208, 241, 257 and 272 seconds. These checks are qualitative, not millisecond reference labels.

- The opening vocal, middle phrase, and final phrase occur in the expected sections. The same chorus phrase is audible near the predicted starts of lines 10, 24 and 34. No obvious repeat swap was heard in those samples.
- The opening word continues audibly after 20.00 s. The held word on line 32 at 210.30–210.64 s continues for several seconds after that cue ends. The final 40 ms cue ends while the note is still sounding. These accepted intervals truncate sung words and their line endings. Median cue duration was 100 ms, with 85 cues at or below 60 ms, six at or above 1.5 seconds, and a range of 20–3860 ms.
- Audible omissions occur at the vocal run on line 13, word 8 on line 32 (“just”), and the run following the first word on line 37. The two runs failed the blank-margin gate. The short word failed both gates. The repeated run on line 27 was accepted with a comparatively weak margin of 0.159. No confident lexical false positive was established by the spot checks. A previous control still accepted 125/260 words in reverse order.
- For nine pairs of complete repeated lines, the audio check searched ±1 second around the predicted repeat using normalized similarity of log magnitudes in 30 frequency bands on a 20 ms grid. Eight relative line-start offsets were within 40 ms. Lines 9 and 23 differed by 180 ms. Similarity scores were modest (0.244–0.445), and the mix contains instruments. There was no clear progressive drift across the sampled repeats. Absolute onset and end errors remain unknown.

## Reproduction

Use the existing environment from the project root. Run configurations sequentially. Use a new label for changed parameters. The benchmark reads the retained Phase A song locally and checks the saved lyrics. The replay cache is under temp/phase-d and includes the audio SHA-256, model revision, runtime version, per-run configuration and all 921 float32 log probabilities per frame. Keep cached files local. Remove or regenerate the relevant cache if the decoder or audio preprocessing changes.

```powershell
foreach ($n in 1,2,4) { .\.venv\Scripts\python.exe -m scripts.phase_d "cpu$n" $n }
.\.venv\Scripts\python.exe -m scripts.phase_d extended 4 --graph EXTENDED --windows 2 3
.\.venv\Scripts\python.exe -m scripts.phase_d arena 4 --arena --windows 2 3
.\.venv\Scripts\python.exe -m scripts.phase_d wide 4 --core 20 --windows 1
.\.venv\Scripts\python.exe -m scripts.phase_d narrow 4 --overlap 1 --windows 2 3
.\.venv\Scripts\python.exe -m scripts.phase_d_compare
.\.venv\Scripts\python.exe -m scripts.phase_d_validation
.\.venv\Scripts\python.exe -m scripts.phase_d_audio
.\.venv\Scripts\python.exe -m scripts.phase_d_features
.\.venv\Scripts\python.exe -m scripts.phase_d full4 4 --arena --full
.\.venv\Scripts\python.exe -m scripts.phase_d_replay full4
.\.venv\Scripts\python.exe -m scripts.phase_d_replay full4 --lyrics corrected.txt --output temp/review.json
```

The final command is an example for a user-supplied UTF-8 correction. It writes a new JSON file only. Missing windows, invalid shapes and nonfinite scores stop replay. Timing gates remain 0.15 posterior and 0.02 blank margin. No cue extension, interpolation, calibration or replacement VTT was applied.
