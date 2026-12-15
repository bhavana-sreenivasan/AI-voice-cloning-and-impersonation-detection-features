# AI-Powered Voice Clone & Impersonation Detection

A prototype that detects AI-generated (cloned) voices in audio, with a Streamlit dashboard, a live-analysis mode, and speaker verification to check who is speaking.

> **Status:** Research prototype. Offline file analysis, live analysis, and speaker verification are implemented. Thresholds for speaker verification are uncalibrated (see below). Phone-channel robustness is partly evaluated; see Results.

## Features

- **Spoof detection:** pretrained AASIST scores 4-second windows (1-second hop) and reports Real/Fake, confidence, Low/Uncertain/High risk, and a risk-over-time chart.
- **Voice-swap alert:** fires after 3 consecutive windows above threshold.
- **Live mode:** `live.py` and `live_cli.py` analyse audio as it arrives.
- **Speaker verification:** `speaker.py` embeds and compares voices using ECAPA2 (default) or SpeechBrain ECAPA-TDNN.
- **Quality gate:** `quality.py` flags unreliable windows (for example, low-level or narrowband audio) so they don't trigger alerts.
- **Fine-tuning:** `finetune_aasist.py` adapts AASIST to ignore silence, loudness, and channel shortcuts, using ASVspoof 2019 LA plus real CallHome calls as bonafide examples.

## Results

### ASVspoof 2019 LA (pretrained AASIST)

Random 400-file subset (seed 42; 39 bonafide, 361 spoof), CPU.

| Metric | Value |
|---|---|
| Overall EER | 2.39% |

Per-attack EER ranges from 0% to 8.58% (A18). Each attack has about 28 files, so these numbers are noisy. Full output: `results/aasist_results.txt`.

### CallHome false alarms (real phone calls)

5 CallHome calls, every window is real speech. Each call was scored as a mix and as the opponent speaker alone (`callhome_eval.csv`).

| Setting | Share of windows scored fake (>0.5) | Alerts fired (of 10 inputs) |
|---|---|---|
| Raw detector | about 26% | 6 |
| With quality gate | not applicable | 0 |

These are false alarms, since every input is real speech. The sample is small and should be treated as a diagnostic, not a benchmark.

### Limitations

- The ASVspoof subset has few bonafide clips, so EER estimates are rough.
- ASVspoof 2019 uses older spoofing systems. Performance on modern TTS and voice-cloning tools is not measured here.
- CallHome evaluation uses 5 calls. It shows that false alarms on real phone speech are a real problem, but it is not a full benchmark.
- ECAPA2 weights are CC-BY-NC-4.0 (non-commercial). Check the license before any commercial use.

## Project structure

```
app.py              Streamlit dashboard
live.py             live analyser (window scoring, alert logic)
live_cli.py         command-line live analysis
pipeline.py         analyze(): windows, scores, risk level, swap alert
spoof.py            AASIST loading and inference
detectors.py        model wrappers (AASIST, SSL-AASIST)
speaker.py          speaker embeddings and verification (ECAPA2 / ECAPA-TDNN)
quality.py          reliability gate for narrowband or low-level audio
levelnorm.py        loudness normalisation
augment.py          training augmentations
finetune_aasist.py  fine-tune AASIST
eval.py             EER on ASVspoof 2019 LA
eval_callhome.py    false-alarm evaluation on CallHome calls
callhome_extract.py turn CallHome calls into labelled WAV files
make_subset.py      extract a random subset from LA.zip
make_long_demo.py   build a demo clip: real segments, then fake
SSL_AASIST/         SSL-AASIST code (separate environment; see its README)
tests/              unit tests
```

## Setup (Windows / PowerShell)

```powershell
git clone https://github.com/bhavana-sreenivasan/AI-voice-cloning-and-impersonation-detection-features.git
cd AI-voice-cloning-and-impersonation-detection-features
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

The AASIST code and weights are in `aasist/`. ffmpeg must be on PATH for MP3 input.

## Run

```powershell
streamlit run app.py                         # dashboard
python live_cli.py --file path\to\clip.wav   # command-line analysis
python make_long_demo.py                     # builds long_demo.wav for the swap demo
```

## Reproduce

1. Download **ASVspoof 2019 LA** from https://datashare.ed.ac.uk/handle/10283/3336. It is not included in this repository.
2. `python make_subset.py --zip path\to\LA.zip --out data\LA --n 400`
3. `python eval.py --root data\LA --n 400`

CallHome calls are licensed through the Linguistic Data Consortium and are not included. To use them, run `callhome_extract.py` on your licensed copy, then `eval_callhome.py --dir callhome_out`.

## Roadmap

- [ ] Liveness challenge for uncertain cases
- [ ] Explainability (spectrogram / Grad-CAM)
- [ ] Calibrated speaker-verification thresholds on your own data (`calibrate_speaker.py`)
- [ ] Evaluation on modern TTS and voice-cloning systems

## Acknowledgements

- **AASIST** (clovaai/aasist): pretrained model and code. See `aasist/LICENSE`.
- **ASVspoof 2019 LA** (University of Edinburgh): used for evaluation only.
- **ECAPA2** (Thienpondt & Demuynck, ASRU 2023), **SpeechBrain** ECAPA-TDNN.
- **CallHome** (LDC): licensed data, not redistributed.

## References

- J.-w. Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks," ICASSP 2022.
- X. Wang et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech," Computer Speech & Language, 2020.
- J. Thienpont and K. Demuynck, "ECAPA2," ASRU 2023.
