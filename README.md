<div align="center">

# AI Voice Clone & Impersonation Detection

**Detects AI-cloned voices in phone calls, fires a voice-swap alert in live audio, and checks who is speaking.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-AASIST%20%7C%20SSL--AASIST-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20prototype-orange?style=flat-square)
![License](https://img.shields.io/badge/Weights-CC--BY--NC%20(ECAPA2)-lightgrey?style=flat-square)

</div>

> **Status: research prototype.** Offline analysis, live analysis, and speaker verification are implemented. Speaker-verification thresholds are uncalibrated. Phone-channel robustness is only partly evaluated, and the numbers below come from small test sets. Read the [Limitations](#limitations).

---

## Headline results

| Test | Result | Note |
|---|---|---|
| **ASVspoof 2019 LA, SSL-AASIST** | **EER 0.00%** | 400-file subset, 39 bonafide / 361 spoof |
| ASVspoof 2019 LA, pretrained AASIST | EER 2.39% | Same subset |
| **Fine-tuned AASIST, MLAAD fake calls** | **AUC 0.909** (pretrained: 0.592) | G.711 phone-channel test set |
| Fine-tuned AASIST, real CallHome calls | **13.1%** false alarms (pretrained: 49.1%) | Test calls, threshold 0.5 |
| Voice-swap alert, genuine calls | **1 of 26** calls alerted (3.8%, 95% CI 0.7 to 18.9%) | Calibrated alert rule |
| Voice-swap alert, fake calls | **37.2%** of full-fake calls detected (95% CI 27.3 to 48.3%) | Median delay 25 s |

<details>
<summary><b>Click for the full ASVspoof breakdown</b></summary>

Per-attack EER on the 400-file subset (`results/aasist_results.txt`, SSL run from the SSL-AASIST notebook):

| Attack | AASIST | SSL-AASIST |
|---|:---:|:---:|
| Overall | 2.39% | 0.00% |
| A10 | 2.95% | 0.00% |
| A12 | 3.01% | 0.00% |
| A15 | 2.75% | 0.00% |
| A17 | 3.13% | 0.00% |
| A18 | **8.58%** | 0.00% |
| Other attacks (A07, A08, A09, A11, A13, A14, A16, A19) | 0.00% | 0.00% |

Each attack has about 28 files, so these per-attack numbers are noisy. The SSL-AASIST result is one run on 39 bonafide clips.

</details>

---

## How it works

![Pipeline architecture: input, processing, analysis, decision, and output layers](images/pipeline.jpeg)

**Status key (from the architecture figure):**

| Colour / style | Meaning | Components |
|---|---|---|
| Blue fill | Evaluated offline in this work | Channel check, spoof detection (AASIST / SSL-AASIST) |
| Dashed border | Implemented, not (fully) evaluated | Mono opponent isolation, speaker verification, temporal alert rule, risk fusion, output layer |
| Grey fill | Standard processing step | Pre-processing, pause limiter and rolling buffer, stereo routing |
| Dotted orange | Proposed, not yet implemented | Call report |

**Pipeline in brief:**

1. **Input.** Live stream or file, stereo (2 channels) or mono. A voiceprint (10 s clip) is stored for each consented family voice.
2. **Pre-processing.** Resample to 16 kHz and split into mono channels. Stereo input routes straight to the channel check and skips opponent isolation.
3. **Opponent isolation (mono only).** The user's voiceprint is compared with 1 s slices. Slices with similarity at or above θ_iso ≈ 0.34 are blanked, leaving the caller's audio.
4. **Pause limiter and rolling buffer.** Pauses are capped at 0.6 s. Scoring uses 4 s windows with a 1 s hop.
5. **Analysis.** The channel check flags windows with HF/mid energy below −42 dB (median of the last 15 windows). Spoof detection outputs P(AI) per window, with logistic calibration run offline. Speaker verification compares the caller with the claimed family voice's voiceprint against its own threshold θ_id.
6. **Decision.** The temporal alert rule fires on the median of k window scores above τ for n consecutive windows. Risk fusion combines spoof score, speaker match, and reliability flag into High, Uncertain, or Low. A caller who claims no identity is scored on spoof only and shown as "unverified caller."
7. **Output.** High risk triggers an alert and log entry that gives the reason. Uncertain triggers a challenge-response step (proposed; see below). Low shows a safe notice. The call report (proposed) gives the label, confidence, mean and peak scores, reason codes, and a timeline.

**Note:** the live rule is a median over k windows, not the "3 windows in a row" wording in older notes. Keep whichever matches the code.

**Not yet built:** the challenge-response step (random spoken phrase, speech-to-text match, speaker re-check) and the call report. When a challenge reply comes in, the call is re-analysed. The dashboard's reporting link (cybercrime.gov.in, 1930) is also in the design only.

**Not yet evaluated:** speaker verification, the temporal alert rule, risk fusion, and the opponent-isolation step have no results in this README. Add them once they are measured.

## Results in detail

### 1. Pretrained detectors on ASVspoof 2019 LA

Random 400-file subset (seed 42), CPU for AASIST and GPU (Tesla T4) for SSL-AASIST.

| Model | Overall EER | Worst attack |
|---|:---:|:---:|
| AASIST (pretrained) | 2.39% | A18, 8.58% |
| SSL-AASIST | **0.00%** | 0.00% on every attack |

**Caveat:** only 39 bonafide clips are in the subset, so an EER of 0% means "no errors on this sample," not "perfect detection." Full-set evaluation is in the roadmap.

### 2. Fine-tuning on MLAAD fake calls (phone channel)

Fine-tuned AASIST, evaluated on held-out calls that pass through a G.711 phone chain:

| Model | AUC (G.711) | EER (G.711) | False alarms on test calls | Caught at 5% FA (G.711) | AUC (clean) |
|---|:---:|:---:|:---:|:---:|:---:|
| Pretrained AASIST | 0.592 | 40.8% | 49.1% | 4.6% | 0.440 |
| Previous best (RunA_140) | 0.666 | 38.2% | 5.0% | 13.0% | 0.523 |
| **New best (best.pth)** | **0.909** | **14.7%** | **13.1%** | **71.3%** | **0.835** |

<details>
<summary><b>Click for the fake-call window study (per run, 1,643 real and 587 fake windows)</b></summary>

| Run | AUC | EER | False alarms at 0.5 | Fakes caught at 0.5 | Fakes caught at 5% FA |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline | 0.496 | 48.8% | 49.4% | 51.6% | 1.0% |
| RunA_140 | 0.663 | 37.5% | 4.5% | 9.4% | 10.1% |
| RunC | 0.788 | 28.1% | 18.7% | 60.5% | 33.6% |
| RunC (seed 2) | 0.560 | 46.0% | 76.9% | 87.2% | 6.1% |

Seed 2 of RunC shows that results vary a lot between training seeds. Report results across seeds, not from a single run.

**Hardest TTS systems** (lowest AUC, RunA_140): Inworld-TTS-2 (0.446), Fish-S2-Pro (0.514), Chatterbox (0.594). Coverage of modern TTS is still limited.

</details>

### 3. Voice-swap alert on real and fake calls

Calibrated alert rule (`calibrate_alert_rules_colab`):

| Input | Calls | Alerted | Rate | Notes |
|---|:---:|:---:|:---:|---|
| Genuine calls | 26 | 1 | **3.8%** (CI 0.7 to 18.9%) | **3.46 false alerts per hour** of genuine call |
| Full-fake calls | 78 | 29 | **37.2%** (CI 27.3 to 48.3%) | Median detection delay 25 s |
| Swap-mid calls | 78 | 24 | **30.8%** | Fake speech starts partway through |

Window-level AUC is 0.763. After normalising levels to -22 dB it is 0.780, which shows that loudness matters. Call-level scores track the genuine-call baseline closely (Spearman +0.80).

### 4. Real-call false alarms (CallHome)

Five CallHome calls, every window is real speech. Each call was scored as a mix and as the opponent speaker alone.

| Setting | Share of windows scored fake (>0.5) | Alerts (of 10 inputs) |
|---|:---:|:---:|
| Raw detector | about **26%** | 6 |
| With quality gate | not applicable | **0** |

**Level sweep** (`level_sweep.csv`): lowering input level reduces false alarms on real calls but also reduces detection on ASVspoof fakes. At natural level, 96% of ASVspoof fakes are caught with 17.9% mean false alarms on CallHome. At -34 dB, false alarms fall to 3.2%, but only 12% of fakes are caught. The quality gate is there to resolve this trade-off.

---

## Quick start

```powershell
git clone https://github.com/bhavana-sreenivasan/AI-voice-cloning-and-impersonation-detection-features.git
cd AI-voice-cloning-and-impersonation-detection-features
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

`ffmpeg` must be on PATH for MP3 input. The AASIST code and weights are in `aasist/`.

```powershell
streamlit run app.py                         # dashboard
python live_cli.py --file path\to\clip.wav   # command-line analysis
python make_long_demo.py                     # builds long_demo.wav for the swap demo
```

<details>
<summary><b>Reproduce the evaluations</b></summary>

**ASVspoof 2019 LA** (not included; download from [datashare.ed.ac.uk/handle/10283/3336](https://datashare.ed.ac.uk/handle/10283/3336)):

```powershell
python make_subset.py --zip path\to\LA.zip --out data\LA --n 400
python eval.py --root data\LA --n 400                  # AASIST
python eval.py --root data\LA --n 400 --model ssl      # SSL-AASIST (see SSL_AASIST/README.md)
```

**CallHome** (licensed from the Linguistic Data Consortium; not redistributed):

```powershell
python callhome_extract.py ...                         # turn licensed calls into labelled WAVs
python eval_callhome.py --dir callhome_out
```

**Fake-call evaluation (MLAAD)**, with `eval_fake_calls_ssl.py`:

```powershell
python eval_fake_calls_ssl.py --fake-dir D:\AASIST_Project\fake_calls --models ssl aasist \
    --aasist-ckpt RunA_140=D:\AASIST_Project\runA_140calls\best.pth \
    --mlaad-dir D:\AASIST_Project\mlaad_en --out results_fake_calls
```

The script reports AUC, EER, false alarms, and fakes caught, overall and per scenario (full fake, swap mid, real), plus a perfect-separation test.

</details>

---

## Project structure

```
app.py                  Streamlit dashboard
live.py / live_cli.py   live analysis (window scoring, alert logic)
pipeline.py             analyze(): windows, scores, risk, swap alert
spoof.py                AASIST loading and inference
detectors.py            model wrappers (AASIST, SSL-AASIST)
aasist_io.py            checkpoint loading for fine-tuned models
speaker.py              speaker embeddings and verification
quality.py              reliability gate for narrowband or low-level audio
levelnorm.py            loudness normalisation
augment.py              training augmentations
finetune_aasist.py      fine-tune AASIST
eval.py                 EER on ASVspoof 2019 LA
eval_callhome.py        false-alarm evaluation on CallHome
eval_fake_calls_ssl.py  fake-call evaluation (MLAAD)
calibrate_speaker.py    speaker-threshold calibration
results/                saved metrics and logs
SSL_AASIST/             SSL-AASIST code (separate environment)
tests/                  unit tests
```

---

## Limitations

- **Small test sets.** ASVspoof subset: 39 bonafide clips. CallHome: 5 calls for the raw false-alarm test. Genuine-call alert test: 26 calls. Read the CIs, not just the point estimates.
- **Seed variance.** On MLAAD fake calls, the same configuration gave AUC 0.788 in one seed and 0.560 in another. Report results across several seeds.
- **Older attacks.** ASVspoof 2019 uses older spoofing systems. Performance on modern TTS and voice-cloning tools is limited; the hardest systems in our MLAAD run were Inworld-TTS-2 and Fish-S2-Pro.
- **Phone channel.** Fake-call detection depends on the G.711 phone chain used in training. Real carrier and VoIP codecs are not yet tested.
- **Licenses.** ECAPA2 weights are CC-BY-NC-4.0 (non-commercial). Check the license before any commercial use. CallHome is licensed data and is not included.

---

## Roadmap

- [ ] Evaluate on the full ASVspoof 2019 LA evaluation set, not a 400-file subset
- [ ] Multi-seed reporting with confidence intervals for all detectors
- [ ] Evaluation on modern TTS and voice-cloning systems
- [ ] Real carrier and VoIP codec tests
- [ ] Calibrated speaker-verification thresholds on your own data (`calibrate_speaker.py`)
- [ ] Liveness challenge for uncertain cases
- [ ] Explainability (spectrogram / Grad-CAM)

---

## Acknowledgements

- **AASIST** (clovaai/aasist): pretrained model and code. See `aasist/LICENSE`.
- **SSL-AASIST**: see `SSL_AASIST/LICENSE` and `SSL_AASIST/README.md`.
- **ASVspoof 2019 LA** (University of Edinburgh): used for evaluation only.
- **MLAAD**: multilingual deepfake dataset used for fake-call evaluation.
- **ECAPA2** (Thienpondt & Demuynck, ASRU 2023) and **SpeechBrain** ECAPA-TDNN.
- **CallHome** (LDC): licensed data, not redistributed.

---

## References

- J.-w. Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks," *ICASSP 2022*.
- X. Wang et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech," *Computer Speech & Language*, 2020.
- J. Thienpondt and K. Demuynck, "ECAPA2," *ASRU 2023*.

---

<div align="center">

**Built by [Bhavana Sreenivasan](https://github.com/bhavana-sreenivasan)**

</div>
