# WEAVE Spectral Pipeline

Python pipeline for extracting source spectra from a WEAVE data cube, merging the blue and red arms, estimating redshifts using cross-correlation, and confirming redshift candidates through spectral line fitting.

## Requirements

Python and the dependencies listed in `requirements.txt` are required. From the repository root, run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Large data files are not included in the repository. The pipeline expects the following files:

- `ls_photoz_sources_rad100as.csv`
- `supercubefits/supercube_3120820.fit` and `supercubefits/supercube_3120819.fit`
- `supercubefits/supercube_npy/supercube_blue.npy` and `supercubefits/supercube_npy/supercube_red.npy`
- `eMILES/Ekb1.30Zm0.96T08.0000_iTp0.00_baseFe.fits`

The two `.npy` files are used for spectral extraction. Their generation from the FITS files is not handled by `main.py`.

## Usage

Process a single source using its row index in the catalogue (zero-based indexing):

```bash
python main.py --sources 74
```

Process multiple sources in parallel:

```bash
python main.py --sources 10 20 74 --workers 4
```

Process the entire catalogue:

```bash
python main.py --workers 4
```

Force a redshift prior for a single source:

```bash
python main.py --sources 74 --prior 0.375
```

Also generate stack and raw spectral arm plots:

```bash
python main.py --sources 74 --plots
```

Generate the notebook-style redshift diagnostic plots in addition to the numerical outputs:

```bash
python main.py --sources 74 --redshift-plots
```

Display all available options:

```bash
python main.py --help
```

The default value of `--workers` is `1`. Increasing this value enables parallel processing of independent sources. Start with a modest number of workers if memory availability is limited.

## Pipeline Workflow

1. `main.py` loads the catalogue and cube metadata, then computes the wavelength grids and aperture radii.
2. `utils.processing.process_cube` extracts the spectra and generates the blue and red stacks once.
3. `utils.pipeline` processes each source individually, performing offset correction, arm merging, detrending, instrumental region masking, cross-correlation (CCF), spectral line fitting, and final redshift selection.
4. Spectral products and individual results are saved for each source. The parent process appends the results to the two summary CSV files after the workers have completed processing.
5. When `--redshift-plots` is enabled, `utils.redshift_visualisation` saves diagnostic plots of the spectrum/template comparison, CCF, and spectral line fits. A DESI spectrum is overlaid if available at `WEAVE_extractions/{source_id}_desi_spectrum.dat`.

Full cube extraction remains sequential
