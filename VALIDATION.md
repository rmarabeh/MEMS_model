# Validation report

The source was consolidated from the latest `MEMS_updated_code` package and checked against `mems_lambda_symmetry_paper(2).tex` and the subsequent Section 6 revisions. The two exported Python scripts (the same code cells as the notebooks) ran successfully end-to-end in Python 3.13.5. A Jupyter kernel/interactive output-capture issue in this environment prevented reliably saving executed notebook outputs, so the notebooks are delivered as clean, runnable source; numerical data, figures and script logs are included separately. The independent CSV-only plotting script was executed successfully after the final styling changes.

## Mathematical checks

- Cubic Taylor expansion and equilibrium cancellation.
- General Lie–Tressé conditions and corrected canonical λ determining equation.
- Compatibility conditions, all four auxiliary equations, transformation PDEs, Jacobian and Abel's identity.
- Direct free-particle solution in both local charts, quotient identity and initial values.
- Explicit constant-stiffness formulas in all three damping regimes.
- Ideal feedback algebra, arbitrary smooth K(t), dimensionless Mathieu equation.
- Dimensionless cubic model, electrostatic force-error polynomial, perturbation expansion and energy identity.
- First-mode clamped–clamped modal integrals independently computed: beta1=4.730040744863, J1=4.877716644162, J2=0.396477920161. These round to the manuscript constants. The numerical benchmark keeps the rounded constants used in the original calculations.

## Numerical checks

The three linear-model maximum sampled differences (nm) are 0.40967983248, 0.38681844431 and 0.61585513586, matching the updated Section 6 table. Cubic numerical differences remain of order 1e-11 nm for these initial conditions. At e=0.3, the full-model, linear, second-order and third-order differences are 1.561486328, 61.956084670, 11.904372297 and 2.444434194 nm respectively. These round to the manuscript values. The illustrative variable-stiffness check (eta=0.1, frequency ratio=1.5) yields a maximum sampled quotient/direct difference of approximately 1.348e-11 nm. All original numerical parameter settings are preserved. The figure data and numerical tables are included as CSV files.

## Figure checks

Seven vector PDFs and seven PNG previews were generated, including the six original manuscript figures and one supplementary difference plot. The plotted data are read from the CSV files, with schematic symbols/annotations drawn programmatically. PDF fonts are embedded; all original manuscript figure filenames are retained. Optional 1000 dpi TIFF export is provided by the plotting script; TIFF files are not included by default. No target-journal-specific compliance certification is claimed.

`symbolic_validation.log` and `numerical_validation.log` contain the successful Python script outputs.
