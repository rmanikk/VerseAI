# Local singing alignment experiment

Run in the existing alignment environment from the VerseAI root. These commands use one CPU session per invocation. Run them sequentially. No service restart or API configuration is required.

```powershell
.\.venv\Scripts\python.exe -m scripts.music_checkpoint
.\.venv\Scripts\python.exe -m scripts.singing_router --audio song.mp3 --lyrics lyrics.txt --language en --output alignment.json --vtt karaoke.vtt
```

The first command checks the vocabulary and reference features before installing the pinned English weights. Existing files are verified and never overwritten. The second command accepts UTF-8 lyrics and requires fresh output paths. Omit the language for offline text detection. Use explicit en, hi or ne when known. For mixed Hindi and English, keep both scripts in the source and supply hi. The script detects script mixing independently of the hint. Language detection cannot reliably distinguish Romanized Hindi from English.

## Routes

- English Latin lyrics use [redbaty/ytm-lyrics-aligner](https://huggingface.co/redbaty/ytm-lyrics-aligner/tree/5a75dac46091289a9040ac88fca5cf288ea85699), aligner-int8.onnx, MIT. This is the CPU export of [W2V-BERT Music Lyrics CTC](https://huggingface.co/mrfakename/w2v-bert-2.0-music-lyrics-ctc). Keep the applicable MIT notices with redistributed weights. The training corpus is not disclosed. Features are computed per window and validated against frontend-golden.json. The shared 10-second core and two seconds of context per side stay below the 30-second training limit.
- Devanagari, mixed scripts, other or undetermined languages, and explicit --baseline use the existing [Omnilingual 300M INT8](https://huggingface.co/clairemcw/omnilingual-asr-300M-ctc-v2-int8/tree/2f9e1a61183194f4902b340bc70cac619977dea7) Phase A model and vocabulary, Apache 2.0. This is an experimental speech fallback with no established Hindi or Nepali singing accuracy. No transliteration or substitution is attempted. Unsupported characters stop encoding.

## Reading results

JSON preserves the original lyrics, line indices, word text and zero-based half-open source spans within each line. Target spans index normalized CTC characters. Word confidence is the mean token posterior over the Viterbi token frames. Blank margin is the mean difference between token and blank probabilities. These scores are uncalibrated and vary across models. Both existing application gates apply. Rejected words retain diagnostics with null times. Partial line times span only accepted words. Times are seconds relative to the supplied audio, with no synchronization offset applied.

The optional WebVTT file highlights each accepted word on its original line. Gaps are intentional. Inspect against the original audio before use. A valid monotonic path does not establish timing accuracy. The optional --control repeats decoding with reversed word order on the same emissions to check for accidental matches. It does not estimate an independent false-positive rate.

Run --sample song --control --output trial.json to select the first retained failed 260-word job with audio. Only this convenience mode reads the local job database, in read-only mode. Use explicit audio and lyric paths for other recordings. The FastAPI worker shares the language and script selection and W2V-BERT frontend. The CLI controls, benchmark cache and experimental boundary refinement remain separate.
