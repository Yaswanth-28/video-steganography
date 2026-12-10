# Six-Page IEEE-Style Video Steganography Research Draft

## Deliverables
- `IEEE_Six_Page_Extended_Research_Paper.pdf`: the final six-page, IEEE two-column research draft.
- `IEEE_Six_Page_Extended_Research_Paper.tex`: editable LaTeX source; compile twice with `pdflatex` from this folder.
- `assets/`: the original baseline result plots and a newly generated, synthetic-only four-method comparison plot.
- `results/summary_results.csv`, `results/raw_results.csv`, `results/experiment_manifest.json`: synthetic-development experiment evidence.
- `code/`: existing baseline and implemented new-method Python code, benchmark, GUI, and tests.
- `plot_ablation.py`: generates the development ablation plot from the summary CSV.

## What was added to the original three-page paper
A literature review including the 2026 critical survey, a research-gap and threat-model statement, full capacity/codec specification, formal frame-diverse interleaving and signed nearest-lattice decoder equations, an independent four-way comparison design, a new three-seed procedural-video development ablation, error-correlation and packet-reliability analysis, computational complexity considerations, reproducibility controls, limitations, and a rigorous held-out evaluation plan.

## Evidence provenance (very important)
- The **natural-video** figures and results (Akiyo, Foreman, Coastguard) come from the *original uploaded three-page research draft* and were **not re-run here**. Those measured baseline figures are retained unchanged.
- The **new-method** outcomes are from **one synthetic development scene with seeds 7, 11, 23**, `libx265`, CRFs 25 and 28, and 288 useful message bits per trial. They do not justify claims of improvement on unseen real videos.
- None of the four synthetic configurations achieves a complete, CRC-valid packet at CRF 28. The manuscript explicitly states that robust recovery, generalizable superiority, or independent algorithmic novelty has **not** been established.
- The package is a research draft, **not a publication-ready IEEE submission**. Add real author information, run held-out natural-video benchmarks for the new method, assess security/steganalysis if claimed, and follow your conference's author rules before submission.

## Build the paper
Run in this folder with a TeX Live installation that includes `IEEEtran`:

```bash
pdflatex -interaction=nonstopmode -halt-on-error IEEE_Six_Page_Extended_Research_Paper.tex
pdflatex -interaction=nonstopmode -halt-on-error IEEE_Six_Page_Extended_Research_Paper.tex
```

## Test the code
Install Python package requirements and FFmpeg as described in `code/README_START_HERE.md`, then from `code/` run:

```bash
python3 -m pytest -q tests/test_novel_qim.py tests/test_gui_integration.py
```

Verified during manuscript preparation: **10 tests passed**.

## Repeat the synthetic development ablation (not a publication benchmark)

```bash
cd code
python3 novelty_benchmark.py --demo-synthetic --seed 7 --seed 11 --seed 23 --codec libx265 --crfs 25 28 --out ../new_synthetic_run
```

For meaningful research validation, run the same benchmark on multiple independent real videos using repeated `--video /path/to/video.mp4` flags and an untouched validation/test split.

## Bibliographic care
The manuscript uses traceable DOI references. The recent 2026 survey informs the evaluation discussion. Some older techniques (QIM, interleaving, soft decoding, repetition) predate this work; the paper deliberately claims only a controlled pilot and experimental implementation at present.
