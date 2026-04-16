
"""WEAVE IFU cube analysis utilities"""

# import warnings
# warnings.filterwarnings("ignore")

# # Core scientific libraries
# import numpy as np
# import pandas as pd
# import glob
# import os

# # Astropy
# from astropy.io import fits
# from astropy.wcs import WCS
# from astropy.nddata import Cutout2D
# from astropy import units as u
# from astropy.coordinates import SkyCoord
# from astropy.convolution import convolve, Gaussian1DKernel
# from astropy.modeling.models import Gaussian2D

# # Photometry
# from photutils.aperture import aperture_photometry, CircularAperture

# # Plotting
# import matplotlib.pyplot as plt
# from matplotlib import gridspec

# Import functions from submodules
from .io import load_fits_cube, load_catalog
from .processing import process_cube, compute_wavelength_array, compute_aperture_radius_px, normalize_spectra_matrix, detrend_spectrum
from .extraction import save_spectra_dat, validate_spectra_dat, save_detrended_to_dat
from .visualisation import plot_spectra, plot_stacks, plot_merged_simple
from .merging import robust_median, merge_spectra

__all__ = [
    'load_fits_cube',
    'load_catalog',
    'process_cube',
    'compute_wavelength_array',
    'compute_aperture_radius_px',
    'save_spectra_dat',
    'validate_spectra_dat',
    'plot_spectra',
    'plot_merged_simple',
    'plot_stacks',
    'robust_median', 
    'merge_spectra', 
    'normalize_spectra_matrix',
    'detrend_spectrum',
    'save_detrended_to_dat'
]
