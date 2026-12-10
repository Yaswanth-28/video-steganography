# IEEE Video Steganography Research Studio — GUI

A Mac-friendly Tkinter GUI for the existing **six-page IEEE-style DCT–QIM research project**. The project, Python engine, experiments, figures, original measured files, and LaTeX manuscript are bundled together.

## Quick start on a MacBook

1. Extract the ZIP, keeping the folder contents together.
2. Make sure [Python 3](https://www.python.org/downloads/) (with Tkinter) and [FFmpeg](https://ffmpeg.org/) are installed. If using Homebrew, run `brew install ffmpeg`.
3. Double-click **`START_GUI_MAC.command`**. On first launch, a virtual environment is created and required Python packages are installed. If macOS blocks the script, right-click the file and choose **Open**, or use the terminal command below.
4. Choose one of five tabs: Embed message, Extract message, Compare methods, Results explorer, Research paper.

**Terminal alternative** (inside the extracted folder):

```bash
chmod +x START_GUI_MAC.command
./START_GUI_MAC.command
```

If your Homebrew Python lacks Tkinter, install the matching version, e.g. `brew install python-tk@3.12` for Python 3.12; or use Python.org's Python with Tk.

## How to use the GUI

### Embed message

1. Choose a cover video (MP4/MOV/MKV/AVI), or click **Create demo cover**.
2. Enter a **short** UTF-8 message and a passphrase (minimum 4 characters).
3. Choose **frame_diverse** interleaving and **confidence** decoding for the experimental combined method. For the historical baseline choose `random` + `majority`.
4. Optionally check “Also create a compressed video test” to produce an H.264/H.265 recompressed copy.
5. Click **Embed message and verify CRC**. The GUI saves a lossless FFV1 `.mkv` and matching `.json` sidecar in `gui_outputs/`.

**Important:** With default 32 frames × 50 physical bits/frame, repetition-5 and CRC-32 leave space for **36 UTF-8 bytes**. This is bytes, not necessarily 36 characters. FFV1 round-trip recovery is verified; H.264/H.265 may corrupt a message.

### Extract message

Select the corresponding stego video, its matching `.json` file, and the same passphrase; press **Extract text and check CRC**. Text is displayed only if CRC-32 passes. The receiver depends on the sidecar for message length/parameters and on matching frame alignment. This is not a blind, self-synchronizing stegosystem.

### Compare methods

Select a real cover video and run the **four-method HEVC comparison**, using seeds `7 11 23` (configurable) and CRFs `25 28`. Or select **Use synthetic demo clip** for a development-only demonstration. The four methods are:

- random interleaving + majority vote (baseline)
- frame-diverse interleaving + majority vote
- random interleaving + confidence-weighted vote
- frame-diverse interleaving + confidence-weighted vote

All four are matched in payload size, number of carriers, QIM strength and coding redundancy. Each run writes `raw_results.csv`, `summary_results.csv`, and `experiment_manifest.json` to a new subfolder of `gui_outputs/`.

The **Version 5 benchmark** button separately runs the original baseline experiment on the chosen video; it uses the single seed in the Seed field.

### Results explorer

It initially loads `results_example/summary_results.csv` (a 3-seed **synthetic development** comparison). Select a `summary_results.csv` from a new four-way run to see the BER and exact-recovery table and bar plot. A smaller message BER does not imply that an entire message was recovered.

### Research paper

Use this tab to open the **six-page IEEE PDF**, its `.tex` source, paper figures, and provenance notes. Results from the original natural-video study are *not* results from a new natural-video four-way benchmark.

## Research integrity and limitations

- Included **original natural-video baseline** measurements (Akiyo, Foreman, Coastguard): 0.077% pooled recovered-message BER at HEVC CRF 25, 3.009% at CRF 28, 38.41 dB average embedding PSNR. These values come from the original draft and were not freshly remeasured by this packaging step.
- Included **new four-method measurements**: one synthetic development scene, seeds 7/11/23, H.265 CRFs 25/28; neither strong-compression packet recovery nor held-out video superiority is demonstrated.
- Frame-diverse interleaving and confidence voting are research adaptations of existing ideas. The software does **not** establish independent algorithmic novelty, security against detection, encryption, authenticated messages or arbitrary-compression robustness.
- CRC-32 is an error-detection check, *not* cryptographic authentication.
- An input video is decoded and resized to luminance only; output videos use neutral chroma. This is a research prototype, not a pixel-faithful full-color video steganography application.

## Tests

From the extracted folder:

```bash
python3 -m pip install -r requirements_gui.txt
python3 -m unittest discover -s tests -v
```

Requires FFmpeg for the end-to-end video tests. At packaging time, all 10 tests passed. The graphical interface was also initialized on a virtual display and the eight example comparison rows were loaded.

## Contents

- `video_stego_gui.py`: full GUI
- `gui_engine.py`, `novel_qim.py`: actual embedding/extraction implementation
- `novelty_benchmark.py`: four-way HEVC benchmark
- `qim_v5_pilot.py`, `mccaqim/`, `benchmark.py`: baseline research code
- `paper/IEEE_Six_Page_Extended_Research_Paper.pdf` and `.tex`: manuscript
- `paper/assets/`: original study figures and synthetic pilot plot
- `results_example/`: labeled development CSVs and experimental manifest
- `gui_outputs/`: created when the GUI runs; contains your outputs

For IEEE submission, conduct additional **held-out real-video evaluations**, report failures, and check related work before writing a strong novelty claim.
