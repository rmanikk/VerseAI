# Flow and karaoke assets

The worker uses local models only. Install the existing requirements-alignment.txt
for NumPy and ONNX Runtime and requirements-transcription.txt for Faster-Whisper.
Automatic lyrics need the configured converted Whisper model inside
`VERSEAI_MODEL_DIR/<model name>`. No startup or job downloads are performed.

## Install the separator

Use [UMX-HQ vocals v1.0.1](https://zenodo.org/records/3370489)
(`vocals-b62c91ce.pth`) via the [MixDirective ONNX export](https://huggingface.co/MixDirective/open-unmix-umxhq-vocals-onnx).
Both are MIT licensed. Retain the Inria copyright and licence notice when distributing.
Do not substitute the noncommercial UMX-L weights.

From VerseAI in PowerShell, with the default local model directory, run once

```powershell
$base = "https://huggingface.co/MixDirective/open-unmix-umxhq-vocals-onnx/resolve/e06097d3193a4c3168b5ddd2a479a680b1176c16/"
curl.exe -fLsS ($base + "LICENSE") -o models/umxhq-LICENSE
curl.exe -fLsS ($base + "model.onnx") -o models/umxhq-vocals.onnx
Get-FileHash models/umxhq-vocals.onnx
```

The CPU subprocess checks SHA-256
`f27742bb52b24cb039614dc76d0764e279df3eb2a9d6daa82c6daee3369ec747`.
It estimates vocal magnitudes in overlapping eight-second windows, applies
a ratio mask and subtracts the estimated vocals from the selected stereo PCM.
For vocal mask m, residual gain is (1 − m)(1 − m²). The second factor
suppresses vocal-dominant bins without another inference pass.
Backing vocals, reverb and some lead vocals may remain. Instruments can also
be attenuated. Review before publishing.

## Retrieve results

On a completed job, GET `/v1/jobs/{job_id}/result` retains `video` and
`lyrics` and adds `flow_status` and `karaoke`. Follow the returned
`download_url` for each available file using existing service authentication.

| Result field | File | Contents |
| --- | --- | --- |
| video | lyric_reel.mp4 | Original Flow |
| karaoke.lyrics | karaoke.json | Same schema 1.0 object as lyrics |
| karaoke.instrumental | instrumental.m4a | Internal stereo AAC for integration only |
| karaoke.video | karaoke.mp4 | Original video stream and instrumental AAC |

Present only video and karaoke.video as playback or download controls.
The service marks these videos with `user_visible: true` and marks the
instrumental with `user_visible: false`. Its authenticated download URL remains
available for storage and validation. A failed karaoke video has no audio-only fallback.

Retrieve all desired files before acknowledgement or expiry. The existing
attempt cleanup removes them together. Check `karaoke.status` for
`completed` or `failed`. On failure, `failed_stage`, `error_code` and
top-level warnings describe the problem. Earlier completed assets remain available.

For automatic lyrics, `transcription.automatic_lyrics.status` is
`recognized` or `partial`. Counts refer to the final clip. Omitted items
count rejected words or empty segments. Missing probabilities are flagged.
Recognition does not guarantee coverage or accuracy. Review word confidence
in `lyrics.original_transcription` separately from CTC timing quality.
If the job fails with `NO_RELIABLE_LYRICS`, supply the original lyrics.
