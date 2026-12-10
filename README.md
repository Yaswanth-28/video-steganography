# Video Steganography Research Studio

**Keyed DCT-QIM video steganography under HEVC recompression**: research code, a desktop GUI, and a double-click launcher for macOS.

A short text message is hidden in the luminance DCT coefficients of a video. The stego video is then pushed through a real HEVC (H.265) encode/decode cycle, which is what video platforms do to uploads. The receiver tries to read the message back, and the project measures how much of it survives.

The code accompanies the paper *"Confidence-Weighted Decoding and Frame-Diverse Interleaving for Keyed DCT-Domain QIM Video Steganography Under HEVC Recompression"* (see [Citation](#citation)). It studies two receiver/channel-design changes on top of a keyed scalar DCT-QIM baseline:

1. **Confidence-weighted decoding** sums signed distances to the two QIM lattices instead of taking a hard majority vote.
2. **Frame-diverse interleaving** puts the five copies of each bit into five different frames.

> **Research prototype.** The message is **not encrypted**, CRC-32 is **not authentication**, no steganalysis was run, and extraction is **not blind** (the receiver needs the key, the message length and the aligned frames). See [Limitations and security notes](#limitations-and-security-notes).

**Contents:** [Quick start (macOS)](#quick-start-macos-one-click) · [Manual install](#manual-install-any-os-or-terminal) · [Using the GUI](#using-the-gui) · [Command line and Python API](#command-line-and-python-api) · [How it works](#how-it-works) · [Included results](#included-results) · [Project layout](#project-layout) · [Tests](#tests) · [Limitations](#limitations-and-security-notes) · [Troubleshooting](#troubleshooting) · [Package notes](#notes-on-this-package) · [Citation](#citation)

---

## Quick start (macOS, one click)

1. Extract the ZIP (double-click it in Finder).
2. Open the folder `Video_Stego_One_Click_Mac`.
3. Double-click **`CLICK_TO_OPEN_GUI.command`**. Terminal opens, checks the setup and starts the GUI. You do not type anything.

**First launch.** macOS may say it cannot verify the launcher because it is unsigned. If you trust it, Control-click the file and choose **Open**, or go to *System Settings → Privacy & Security → Open Anyway*. You approve it once. If macOS says the file cannot be executed, run `chmod +x CLICK_TO_OPEN_GUI.command` once in Terminal.

**What the launcher does.** It reads like a checklist, and each step runs only when needed:

| Step | Detail |
|---|---|
| Checks the OS | Stops with a message if it is not macOS. |
| Finds Python **3.12** | Looks in Homebrew (`python@3.12`), `/opt/homebrew/bin`, `/usr/local/bin`, the python.org framework and `PATH`. It pins 3.12 because newer Python versions can force a `scikit-image` source build. |
| Installs missing system parts | If Python 3.12, Tkinter or FFmpeg/FFprobe is missing, it runs `brew install` for just the missing ones (`python@3.12`, `python-tk@3.12`, `ffmpeg`). **Homebrew must already be installed.** The launcher never installs Homebrew and never changes macOS security settings. |
| Creates a private environment | `.venv_gui_py312/` inside the project folder. It is rebuilt only if it is broken or the wrong Python version. |
| Installs Python packages | `pip install --only-binary=:all: -r requirements_gui.txt` (prebuilt wheels only), and only if `numpy`, `scipy`, `scikit-image` or `tkinter` cannot be imported. |
| Starts the GUI | Runs `video_stego_gui.py`. You can leave the Terminal window open. |

Everything is also written to **`gui_launch.log`** in the project folder. On a failure the launcher shows a dialog and opens that log in TextEdit. Internet access is needed on the first run if anything has to be installed.

> The launcher reads `requirements_gui.txt`. `requirements.txt` lists the same three packages for manual installs.

---

## Manual install (any OS, or Terminal)

You need:

- **Python 3.10 or newer.** The code uses `int.bit_count()`. The launcher uses 3.12, and the tests were run on 3.13.
- **FFmpeg** on your `PATH`, built with `libx265` and `libx264`. Every video read, write and compression goes through the `ffmpeg` command.
- **Tkinter**, only for the GUI.
- The Python packages in `requirements.txt`: `numpy`, `scipy`, `scikit-image`.

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt

# system parts
brew install ffmpeg python-tk@3.12        # macOS
sudo apt install ffmpeg python3-tk        # Debian / Ubuntu

ffmpeg -encoders | grep -E "libx26[45]"   # both encoders should be listed
python3 video_stego_gui.py                # start the GUI
```

The Python code has no macOS-specific parts (the GUI's "Open…" buttons use `open`, `xdg-open` or `os.startfile`), but only the macOS launcher is provided.

---

## Using the GUI

| Embed message | Results explorer |
|---|---|
| ![Embed tab](GUI_Embed_Preview.png) | ![Results tab](GUI_Results_Preview.png) |

The window has five tabs.

### 1. Embed message

1. Choose a **cover video** (MP4, MOV, MKV or AVI), or click **Create demo cover** to generate a procedural panning video (development use only).
2. Type a **short UTF-8 message** and a **passphrase** (at least 4 characters; it is never saved).
3. Pick the settings, or keep the defaults:

   | Setting | Default | Meaning |
   |---|---|---|
   | Frames | 32 | First N frames of the cover are used (16 to 500). |
   | Size | 192 | Frames are scaled to Size×Size (multiple of 16, 64 to 1024). The aspect ratio is **not** preserved. |
   | Physical bpf | 50 | Carrier bits per frame. |
   | QIM step | 256 | Larger means more robust but more visible (PSNR drops about 1.3 dB per +32). |
   | Interleaving | `frame_diverse` | `random` is the original baseline. |
   | Decoder | `confidence` | `majority` is the original baseline. |

4. Optionally tick **Also create a compressed video test** and choose H.265 (`libx265`) or H.264 and a CRF. A higher CRF means stronger compression.
5. Click **Embed message and verify CRC**.

Outputs go to `gui_outputs/` (or the folder you chose):

- `<name>_<UTC timestamp>_stego_ffv1.mkv` is the lossless stego video.
- `<same name>.json` is the **sidecar**. It holds the parameters and message length only. It contains no key and no message.
- With a compressed test: `<name>_<timestamp>_compressed_<codec>_crf<N>.mkv` plus its own `.json`.

The GUI re-extracts the message from the lossless file straight away, and **aborts** if the CRC check fails. For the compressed copy it only reports whether the CRC passed. That copy may legitimately fail.

**Capacity.** The maximum is `floor(frames × bpf / 5) − 32` bits. At the defaults this is 288 bits, which is **36 UTF-8 bytes**. That is bytes, not characters, so non-ASCII text uses more. All 1,600 carriers are always modified (unused ones carry random filler), so distortion does not depend on message length.

### 2. Extract message

Pick the stego or compressed video, its **matching `.json` sidecar** (auto-filled when it sits beside the video) and the **same passphrase**, then click **Extract text and check CRC**. The text is shown **only if the CRC passes**. The sidecar is required because extraction is not blind.

### 3. Compare methods

- **Run Version 5 research benchmark** runs `qim_v5_pilot.py` on your video: baseline mode only, single seed, 32 frames, 192×192, 50 bpf, 288 message bits, H.265. Results go to `gui_outputs/benchmark_<timestamp>/`.
- **Run four-method HEVC comparison** runs `novelty_benchmark.py`, the 2×2 ablation of interleaver (random or frame-diverse) and decoder (majority or confidence). It takes your seeds (default `7 11 23`), QIM step and CRFs (default `25 28`). Tick **Use synthetic demo clip** for a development-only run. Results go to `gui_outputs/four_method_<timestamp>/` and the Results explorer opens by itself.

Both buttons fix the geometry at 32 frames, 192×192, 50 bpf and 288 bits. Progress appears in the activity log.

### 4. Results explorer

Loads a `summary_results.csv` into a table and a bar chart of message BER per CRF. It starts with `results_example/summary_results.csv`, a 3-seed **synthetic development** run. It accepts only four-method summary files (columns `interleaver, decoder, codec, crf, valid_trials, pooled_ber, exact_and_crc_passes, mean_embedding_psnr_db, mean_embedding_ssim`). A low BER does not mean whole messages were recovered, so compare the **Exact + CRC** column too.

### 5. Research paper

Buttons that open the PDF and LaTeX source, the figures, the example CSVs, the provenance notes and the output folder, and a check that FFmpeg is installed. See [Notes on this package](#notes-on-this-package) about which paper this tab opens.

---

## Command line and Python API

Run these from the project root. Every experiment script **refuses to overwrite** an existing results folder, so use a new `--out` each time.

```bash
# Self-test of the coding layer (no video or FFmpeg needed)
python3 qim_v5_pilot.py --self-test

# Four-way ablation on the built-in synthetic panning scene (about a minute)
python3 novelty_benchmark.py --demo-synthetic --out runs/ablation_synthetic

# Same ablation on your own clips (repeat --video and --seed as needed)
python3 novelty_benchmark.py --video akiyo.mkv --video foreman.mkv --video coastguard.mkv \
        --seed 7 --seed 11 --seed 23 --crfs 25 28 --out runs/ablation_natural

# Baseline only (random interleaver + majority vote), repetition-5
python3 qim_v5_pilot.py --video akiyo.mkv --codings rep5 --modes base \
        --step 256 --message-bits 288 --crfs 25 28 --seed 7 --out runs/v5_akiyo
```

The test clips (Akiyo, Foreman, Coastguard) are **not included**. Supply your own. Any format FFmpeg reads works, because only the first N frames are used and scaled to Size×Size. The cover needs at least 16 frames.

Two practical notes on the older scripts. `benchmark.py` with no filters runs 3 scenes × 3 payloads × 3 seeds × 9 methods = 243 embeddings, so narrow it with `--scenes`, `--payloads`, `--seeds` and `--methods`. `compression_robustness.py` must be started from the project root, because it hashes `benchmark.py` from the current directory.

**Earlier experiments and the MC-CAQIM codec** (see [Earlier pilots](#earlier-pilots-and-mc-caqim)):

```bash
python3 benchmark.py --scenes pan --payloads 50 --seeds 7 --out runs/lossless   # lossless-channel benchmark (narrowed; see note)
python3 benchmark.py --video akiyo=akiyo.mkv --methods "MC-CAQIM" "QIM (DCT)" --verify-ffv1 --out runs/lossless_akiyo
python3 compression_robustness.py --video akiyo=akiyo.mkv --crfs 23 28 --out runs/compression   # run from the project root
python3 qim_v4_coding_pilot.py --video akiyo.mkv --out runs/v4a           # repetition and interleaving pilot
python3 qim_v4b_motion_pilot.py --video coastguard.mkv --out runs/v4b     # motion-guided reinforcement pilot
python3 qim_v4d_matched_control.py --video coastguard.mkv --out runs/v4d  # PSNR-matched random control
```

**Python API** (what the GUI calls):

```python
from pathlib import Path
from gui_engine import embed_text, extract_text

r = embed_text("cover.mp4", "Hello, world", "my passphrase", "gui_outputs",
               frames=32, size=192, bpf=50, step=256,
               codec="libx265", crf=25,              # optional compressed test copy
               interleaver="frame_diverse", decoder="confidence")
print(r["embedding_psnr_db"], r["lossless_crc_ok"], r.get("compressed_crc_ok"))

sidecar = Path(r["compressed_video"]).with_suffix(".json")
out = extract_text(r["compressed_video"], str(sidecar), "my passphrase")
print(out["crc_ok"], out["text"])                    # text is empty unless the CRC passed
```

**Output files**

| Script | Writes |
|---|---|
| `novelty_benchmark.py` | `experiment_manifest.json`, `raw_results.csv` (one row per seed × interleaver × decoder × CRF), `summary_results.csv` (pooled BER, exact + CRC passes, mean PSNR and SSIM), `encoded/*.mkv` |
| `qim_v5_pilot.py`, `qim_v4*.py`, `compression_robustness.py` | `raw_results.csv`, `encoded/*.mkv` (plus `metadata.json` for v5 and compression) |
| `benchmark.py` | `metadata.json`, `raw_results.csv`, `raw_results.json`, `summary.csv` |

**Metrics**

- **Message BER** is the fraction of wrong bits among the useful message bits (288 by default). Pooled BER adds errors across trials.
- **Exact recovery** needs every message bit correct **and** the CRC to pass. This is the paper's main criterion, because a BER of a few percent can still mean no complete message.
- **Embedding PSNR / SSIM** compare cover and stego luminance **before** compression. **Attack PSNR** compares stego with the decoded compressed video.
- `bpf` means *physical carrier bits per frame* in the QIM scripts and the GUI. In `benchmark.py` (MC-CAQIM), `--payloads` is the *nominal payload per frame* and the message length is `frames × bpf − 32` header bits.

---

## How it works

```
message ─► + CRC-32 ─► repeat each bit ×5 ─► + random filler ─► keyed interleaver ─► carrier sites
                                                                                         │
                                                      scalar QIM on DCT coefficient (1,2)◄┘
                                                                  │
                                    stego video ─► HEVC encode / decode (x265, CRF 25 or 28)
                                                                  │
message ◄─ CRC-32 check ◄─ vote over 5 copies ◄─ de-interleave ◄─ read lattice distances
              (majority or confidence)
```

**Embedding.** The first `frames` frames are scaled to `size`×`size` and only the Y (luma) plane is used. Each frame has `(size/8)²` blocks of 8×8 pixels (576 at 192×192). A random generator seeded from the key picks `bpf` distinct blocks per frame, and one bit goes into the DCT coefficient at position (1, 2) of each chosen block. The positions depend only on the key, the frame index and the frame size, so the receiver needs no copy of the cover and no motion analysis.

**QIM.** With step Δ, bit *b* snaps the coefficient to its own lattice: `Q_b(x) = Δ·round((x − bΔ/2)/Δ) + bΔ/2`. The two lattices are offset by Δ/2, and the receiver decides by the nearer one. After the change the block is inverse-transformed, rounded and clipped to 8 bits.

**Packet.** `message + CRC-32` (the CRC covers the 32-bit length plus the packed bytes), then each bit is repeated 5 times. Any carriers left over carry deterministic random filler. At the defaults: 288 message bits + 32 CRC bits = 320 × 5 = **1,600 coded bits = 32 frames × 50 carriers**.

**Interleaver** (which carrier receives which coded bit):

- `random` is a keyed random permutation of all carriers, so several copies of one bit can share a frame.
- `frame_diverse` makes copy *j* of bit *g* go to frame `π((5g + j) mod T)`, where π is a key-derived shuffle of the frame order. With T ≥ 5 the five copies always sit in five different frames, and the block inside each frame comes from a second keyed permutation.

**Decoder** (how the five received copies are combined):

- `majority` takes a hard nearest-lattice decision for each copy, then a 3-of-5 vote.
- `confidence` computes a signed margin `s = (d0 − d1) / (d0 + d1 + ε)` in [−1, 1] for each copy and sums the five. A positive sum means 1, and a tie decodes as 0. This is a heuristic, not a calibrated likelihood.

The interleaver changes the stego video. The decoder is receiver-only: in the ablation, both decoders read the **same** compressed file.

**Key.** The GUI derives its 256-bit key as `SHA-256("dctqim-gui-v1\0" + passphrase)`. The key only selects carrier positions and permutations.

---

## Included results

These are labelled by where they come from.

**Synthetic four-way ablation** (`results_example/`, one generated panning scene, seeds 7/11/23, libx265, Δ = 256, 288 message bits per trial, 864 bits per row). Development data, **not** held-out video:

| | Interleaver / decoder | CRF 25 errors, exact+CRC | CRF 28 errors | CRF 28 BER | CRF 28 exact+CRC |
|---|---|---|---|---|---|
| A | random / majority | 0, 3/3 | 29 | 3.356 % | 0/3 |
| B | frame-diverse / majority | 1, 2/3 | 36 | 4.167 % | 0/3 |
| C | random / confidence | 0, 3/3 | 21 | 2.431 % | 0/3 |
| D | frame-diverse / confidence | 0, 3/3 | 23 | 2.662 % | 0/3 |

Mean embedding PSNR is 38.60 dB and SSIM about 0.9888 for both interleavers.

The manifest records the SHA-256 of `mccaqim/core.py` and `novel_qim.py`. Both match the files in this folder, so these CSVs were made by this exact code. Re-running seed 7 reproduces its eight rows exactly (checked with FFmpeg's libx265). Other x265 builds may differ slightly.

**Natural-video baseline** (Akiyo, Foreman, Coastguard × 3 seeds; **taken from the paper, not re-run in this package**):

| | CRF 25 | CRF 28 |
|---|---|---|
| Pooled message BER | 0.077 % | 3.009 % |
| Exact + CRC recovery | 7 / 9 | 0 / 9 |

Mean embedding PSNR is 38.41 dB.

**What the paper concludes** (see the paper for the full analysis):

- Confidence decoding lowered errors at CRF 28 by 28 % and 36 % for the two interleavers in the ablation. In an independent reimplementation on five more sequences it gave fewer errors in 54 of 60 paired trials. That reimplementation is **not** part of this package.
- Frame-diverse interleaving alone gave no consistent gain. Carrier errors concentrate in P and B frames, which neither interleaver uses.
- No configuration recovered whole messages reliably at CRF 28, so exact recovery, not average BER, should judge robustness.

**Step size trade-off** (paper Table III, development data, seed 7): Δ = 192 / 224 / 256 gave CRF 28 BER 14.120 % / 6.829 % / 2.662 % at embedding PSNR 40.89 / 39.51 / 38.28 dB. Δ = 256 was chosen on development data and is not a proven optimum.

---

## Project layout

```
Video_Stego_One_Click_Mac/
├── CLICK_TO_OPEN_GUI.command      # one-click macOS launcher
├── DOUBLE_CLICK_INSTRUCTIONS.txt  # three-line launcher instructions
├── README_START_HERE.md           # original package guide (partly outdated, see Package notes)
├── ONE_CLICK_VERSION.txt          # note: launcher edition, algorithms and results unchanged
├── requirements_gui.txt           # packages the launcher installs
├── requirements.txt               # same packages, for manual installs
├── GUI_Embed_Preview.png          # screenshots used in this README
├── GUI_Results_Preview.png
│
├── video_stego_gui.py             # Tkinter GUI (5 tabs)
├── gui_engine.py                  # embed_text() / extract_text(): the engine behind the GUI
├── novel_qim.py                   # the paper's two changes: frame-diverse interleaver, confidence decoder
├── novelty_benchmark.py           # four-way HEVC ablation (A, B, C, D)
├── qim_v5_pilot.py                # packet format (CRC-32, rep-5, optional conv. code), baseline experiment, --self-test
├── compression_robustness.py      # encode_attack(): FFmpeg x264/x265 round trip; attack benchmark for MC-CAQIM
├── benchmark.py                   # lossless-channel benchmark; synthetic_scene() and decode_video_y() live here
├── qim_v4_coding_pilot.py         # pilot: repetition factor and shuffling
├── qim_v4b_motion_pilot.py        # pilot: motion-guided carrier reinforcement vs random control
├── qim_v4d_matched_control.py     # pilot: random control matched on changed count and distortion
│
├── mccaqim/
│   ├── core.py                    # scalar QIM (qim_embed / qim_extract) + MC-CAQIM codec
│   ├── metrics.py                 # PSNR, SSIM, flicker, VMAF, BER, NC
│   ├── videoio.py                 # raw YUV and lossless FFV1 read/write through FFmpeg
│   └── __init__.py                # empty
├── tests/
│   ├── test_novel_qim.py          # 8 algorithm tests
│   └── test_gui_integration.py    # 2 end-to-end tests (need FFmpeg + x265)
├── paper/
│   ├── IEEE_Six_Page_Extended_Research_Paper.pdf / .tex   # earlier six-page draft (see Package notes)
│   ├── RESEARCH_PROVENANCE.md     # what is measured vs. what is not
│   └── assets/                    # figures: v5_ber_by_video.pdf, v5_step_tradeoff.pdf, synthetic_ablation.pdf/.png
├── results_example/               # shipped synthetic-development run: raw_results.csv, summary_results.csv, experiment_manifest.json
│
├── gui_outputs/                   # created when the GUI runs
├── .venv_gui_py312/               # created by the launcher
└── gui_launch.log                 # created by the launcher
```

### Earlier pilots and MC-CAQIM

The `qim_v4*.py` and `qim_v5_pilot.py` scripts are kept as the experimental record behind design decisions. They tested repetition against a rate-½ convolutional code (K = 7, generators 171/133 octal, hard-decision Viterbi) and motion-guided reinforcement against a matched random control. Their default step is Δ = 192, not the paper's 256.

**MC-CAQIM** (`mccaqim/core.py`, "Motion-Coupled Chaotic Angle QIM") is a separate, earlier scheme for a **lossless** channel. It encrypts the message with a logistic-map keystream, hides it in the *angle* of DCT coefficient pairs with a motion-adaptive step, and supports blind extraction through an encrypted length header. The `MC_ROBUST_*` configurations are marked in the source as experimental, with robustness not demonstrated, and `compression_robustness.py` is the script that measures MC-CAQIM under H.264/H.265. **The GUI and the paper use only the scalar QIM functions** (`qim_embed` / `qim_extract`), not MC-CAQIM. In `benchmark.py` the plain "QIM (DCT)" variant uses a fixed step of 8, not the paper's 256.

---

## Tests

```bash
python3 -m unittest discover -s tests -v
```

There are 10 tests. The 8 in `test_novel_qim.py` check that the frame-diverse permutation is valid, keyed and deterministic and always puts five copies in five frames. They also check that the baseline encode/decode is unchanged, that all four modes recover a noiseless message and survive one flipped copy, that the confidence decoder can overrule a wrong majority, that its hard decisions equal `core.qim_extract`, and that old sidecars without interleaver or decoder fields still load. The 2 in `test_gui_integration.py` need FFmpeg with x265 and run embed → extract through FFV1, once with a legacy sidecar and once with an HEVC copy. The HEVC test only checks that a CRC result is reported, not that it passes.

All 10 pass with Python 3.13, numpy 2.5.3, scipy 1.18.1 and scikit-image 0.26.0 on Linux. The GUI itself and the macOS launcher need a desktop and macOS, so the tests do not cover them. `python3 qim_v5_pilot.py --self-test` checks the coding layer on its own.

---

## Limitations and security notes

- **No encryption, no authentication.** In the GUI and paper path the message is embedded in the clear. The key only chooses carrier positions. CRC-32 detects accidental errors but anyone can recompute it. The key is a single unsalted SHA-256 of a fixed prefix plus the passphrase, with no key stretching, so use a long passphrase.
- **No steganalysis was run.** PSNR and SSIM measure fidelity, not undetectability. The paper claims *compression resilience* under a defined channel, not covert security.
- **Not blind.** The receiver needs the key, the message length, the frame alignment and the parameters. The GUI keeps the non-secret parameters in the `.json` sidecar, so keep it with the video.
- **Embedding happens before encoding**, on decoded luma. It is not native HEVC bitstream embedding.
- **Output is 192×192 grayscale by default.** Input frames are scaled to a square, only luma is used, and the output has neutral chroma. It is not a pixel-faithful full-colour copy of your video.
- **Small scale.** 32 frames, 192×192, a few seeds. Cropping, frame loss, repeated transcoding and codecs other than H.264/H.265 were not tested. Δ = 256 was tuned partly on the evaluation clips.
- **Low capacity.** About 9 useful bits per frame at the defaults.
- **MC-CAQIM's "encryption"** is a logistic-map keystream, not a vetted cipher.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| macOS "cannot verify the developer" | Control-click `CLICK_TO_OPEN_GUI.command` → **Open**, or *System Settings → Privacy & Security → Open Anyway*. |
| Double-click does nothing or says it cannot be executed | Run `chmod +x CLICK_TO_OPEN_GUI.command` once in Terminal. |
| "Python 3.12 with Tkinter or FFmpeg is missing, and Homebrew is not installed" | Install Homebrew (https://brew.sh), then double-click the launcher again. |
| "Homebrew could not install a required component" / "Python library installation failed" | Check your internet connection and read `gui_launch.log`. Pip runs with prebuilt wheels only. |
| "The GUI exited unexpectedly" | See the end of `gui_launch.log`. Delete `.venv_gui_py312/` to force a clean rebuild. |
| `No module named '_tkinter'` / `tkinter` | Install Tkinter for your Python (`brew install python-tk@3.12`, or `sudo apt install python3-tk`). |
| `FileNotFoundError: ffmpeg` or `CalledProcessError` | Install FFmpeg, make sure it is on `PATH`, and check `libx265` is listed by `ffmpeg -encoders`. |
| `Enter a passphrase of at least 4 characters` | The GUI requires 4 or more characters. |
| `Message is N UTF-8 bytes, but this clip can carry at most …` | Shorten the message (bytes, not characters), or raise `bpf` or the number of frames. |
| `Lossless FFV1 check failed. Try a larger QIM step …` | The embedded message did not survive even a lossless save. Raise the QIM step or use a different cover. |
| `CRC-32 FAILED … Message is not displayed` | Wrong passphrase or sidecar, or the video was compressed too hard. CRF 28 is expected to fail often. |
| `video … has fewer than 16 decoded frames` | The cover is too short. Use at least 16 frames. |
| `… already exists; choose a NEW --out` / `Output directory not empty` | By design. Give each run a fresh output folder. |
| `--size must be multiple of 16` | Use 128, 192, 256 and so on. |
| `FileNotFoundError: 'benchmark.py'` from `compression_robustness.py` | Start it from the project root folder. |
| `AttributeError: … 'bit_count'` | Python older than 3.10. |

---

## Notes on this package

- **The `paper/` folder holds an earlier six-page draft**, titled *"Keyed DCT–QIM Video Steganography Under HEVC: A Reproducible Pilot Study of Frame-Diverse Interleaving and Confidence Decoding"*. Its author block is a placeholder. The GUI's **Research paper** tab opens that draft, not the paper cited below. To show the final paper there, replace `paper/IEEE_Six_Page_Extended_Research_Paper.pdf` or edit the paths in `video_stego_gui.py`.
- **Some package documents describe an older layout.** `paper/RESEARCH_PROVENANCE.md` refers to `code/`, `results/` and `plot_ablation.py`. In this package those are the top-level scripts and `results_example/`, and `plot_ablation.py` is not included. The last section of `README_START_HERE.md` mentions `start_gui_mac.command`, `RUN_FROM_TERMINAL.sh` and `.venv_gui`. Those files do not exist here. The launcher is `CLICK_TO_OPEN_GUI.command` and the environment is `.venv_gui_py312`.
- **Not included:** the Akiyo, Foreman and Coastguard clips, the independent reimplementation and the five-sequence cross-check described in the paper, and the plotting script for the paper figures.
- **No license file** is included. Add one before publishing the code.
- **If you put the folder in git**, ignore `.venv_gui_py312/`, `gui_outputs/`, `gui_launch.log` and `__pycache__/`.

---

## Citation

Dara Yaswanth, Manish Gond, Priyanka Biswas and Nirmalya Kar, "Confidence-Weighted Decoding and Frame-Diverse Interleaving for Keyed DCT-Domain QIM Video Steganography Under HEVC Recompression," Dept. of CSE, NIT Agartala, Tripura, India. *(Add venue and year when published.)*
