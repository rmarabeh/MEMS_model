# MEMS microbeam — consolidated computational supplement

**Closed-Form Solutions of a Nonlinear Cubic Model for Electrostatically Actuated Microbeams Using λ-Symmetry Linearization Criteria**

Raed Ali Mara'Beh and Mohammad Mara'beh

This package consolidates the previously separate notebooks into two files, aligned with the latest manuscript and subsequent revisions discussed in this project. It retains all six original figure filenames, and includes a supplementary signed-difference figure. No experimental measurements are used.

## 1. Start here

Open the package folder in a terminal or JupyterLab. Install the dependencies in a Python environment:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

- `01_symbolic_derivations.ipynb`: Sections 2–6 and Appendices A–B. Taylor expansion; Lie–Tressé and λ-symmetry criteria; compatibility; auxiliary equations; point transformations; Abel identity; direct recovery of the quotient; arbitrary initial data; all three constant-stiffness damping regimes; ideal feedback and time-dependent stiffness; nondimensionalization, force approximation, perturbation expansion, modal integrals and energy identity.
- `02_numerical_simulations.ipynb`: Sections 6.1–6.6, Appendix B and the schematic. Calculates the coefficients from the geometry, obtains explicit expressions for q and y, runs all numerical comparisons, exports CSV data, and creates the publication figures. Includes a separately labelled illustrative numerical check of the variable-stiffness extension in Section 5.

Select **Restart Kernel and Run All Cells** in each notebook. Each contains explanatory Markdown and `#` comments. Notebook 1 is independent of Notebook 2. Notebook 2 imports the supplied `replot_figures.py` for figure generation; keep this file alongside it. The supplied Python scripts contain the same cells and can also be run:

```bash
python 01_symbolic_derivations.py
python 02_numerical_simulations.py
```

The included results have already been computed. The notebooks do not depend on those existing results to perform their calculations. The numerical notebook regenerates them.

## 2. Change figures without rerunning the simulations

The standalone plotting script reads only CSV files in `data/` and writes figures to `figures/`:

```bash
python replot_figures.py
```

Optional 1000 dpi lossless TIFF line-art output:

```bash
python replot_figures.py --tiff
```

Vector PDF is the recommended submission format for these plots. Each figure is also supplied as a 300 dpi PNG preview. PDF filenames match the manuscript's `\includegraphics` commands. Copy the six named manuscript PDFs into the manuscript's figure directory; `dc_model_differences.pdf` is supplementary and need not be included in the main paper.

The figure dimensions, labels, styles and font sizes are defined in `replot_figures.py`. Figure sizes are in millimetres; `MM` converts them to inches. Adjust `STYLES` to customize curves. Each plotting function can also be called independently, e.g. `from replot_figures import set_style, dc_cases; set_style(); dc_cases()`. Curves remain close where their differences are small; the supplementary plot displays the signed differences on separate scales rather than exaggerating the trajectories. No numerical results are altered by plot styling.

The PDF files use embedded TrueType fonts, consistent lettering, vector paths, distinct colors and line styles, shared legends, and panel labels. The final target journal's artwork specifications still need to be checked, particularly print width and font sizes after scaling. The general Elsevier artwork guidance consulted is:
- https://www.elsevier.com/about/policies-and-standards/author/artwork-and-media-instructions/artwork-types
- https://www.elsevier.com/en-gb/about/policies-and-standards/author/artwork-and-media-instructions/artwork-sizing
- https://www.elsevier.com/subject/next/guide-for-authors

## 3. Figure data map

| Manuscript figure | Vector PDF | CSV source |
|---|---|---|
| Figure 1 — Microbeam schematic | `schematic.pdf` | `schematic_coordinates.csv` (illustrative geometry; mechanical symbols and annotations are defined in the plotting code) |
| Figure 2 — Three initial conditions | `dc_cases.pdf` | `dc_cases_curves.csv` |
| Figure 3 — Force truncation error | `force_error.pdf` | `force_error.csv` |
| Figure 4 — Amplitude sweep | `amplitude_error.pdf` | `amplitude.csv` |
| Figure 5 — Larger amplitudes and perturbations | `large_amplitude.pdf` | `large_amplitude_curves.csv` |
| Figure 6 — Designed damping | `damping.pdf` | `damping.csv`, `parameters.csv` |
| Supplementary — Linear/full model signed differences | `dc_model_differences.pdf` | `dc_cases_curves.csv` |

Other data files: `parameters.csv` (physical and effective coefficients); `normalized_coefficients.csv`; `explicit_case_coefficients.csv`; `case1_analytical.csv` through `case3_analytical.csv`; `table3.csv` (three-case comparison table, including the linear-model difference; legacy filename); `table4.csv` (larger-amplitude table; legacy filename); `amplitude_sweep_curves.csv` (all sampled trajectories of the 17-amplitude sweep); `perturbation_coefficients.csv` (U, V, P, R and u1–u3); `supplementary_variable_stiffness.csv` (new illustrative variable-stiffness validation, not a manuscript result).

## 4. Units and numerical conventions

- `s` is dimensionless time, `time_s`/`t_seconds` are physical time in seconds, `time_us` is physical time in microseconds.
- `x` is dimensionless displacement q/gs; `q_nm` is the displacement relative to DC equilibrium; `y_nm` is displacement from the undeflected position, both in nanometres.
- Signed difference columns are **comparison minus exact cubic**. The error tables report maximum absolute sampled differences in nm. H is dimensionless.
- The original DC parameters, 17-amplitude sweep, three initial conditions, and 3501 evaluation points on 0 ≤ s ≤ 65 are preserved. DOP853 uses rtol=2e-12, atol=2e-14, max_step=0.15. The same designed damping law is retained in the full and cubic models, including negative damping where applicable.
- Data are exported with full floating-point precision as comma-separated UTF-8 text. No spreadsheet or plotting software is needed to read them.

## 5. Validation and scope

See `VALIDATION.md` for the checks. The cubic formula is exact for the compatible cubic model, not the original rational electrostatic equation. Minimum sampled H values do not prove global nonvanishing. The larger-amplitude calculations assume ideal feedback; they are not experimental validation. The two additional Section 5 modulation parameters are illustrative and were not used in the manuscript's original DC figures.
