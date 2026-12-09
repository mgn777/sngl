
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
from .io import load_fits_cube, load_catalog, load_detrended_spectrum, load_template
from .processing import process_cube, compute_wavelength_array, compute_aperture_radius_px, offset_arm_correction, detrend_spectrum
from .extraction import save_spectra_dat, validate_spectra_dat, save_detrended_to_dat, save_spectrum, append_summary_results_long, append_summary_results_short, save_source_results_txt
from .visualisation import plot_spectra, plot_stacks, plot_merged_simple
from .merging import merge_spectra, merge_spectra_simple
from .analysis import measure_redshift_cross_correlation, measure_redshift_from_lines, compute_weights
from .pipeline import line_type, final_redshift_estimation

__all__ = [
    'load_fits_cube',
    'load_catalog',
    'load_detrended_spectrum',
    'load_template',
    
    'process_cube',
    'compute_wavelength_array',
    'compute_aperture_radius_px',
    'offset_arm_correction', 
    'detrend_spectrum', 
    
    'save_spectrum',
    'save_spectra_dat',
    'save_detrended_to_dat', 
    'validate_spectra_dat',
    'append_summary_results_long', 
    'append_summary_results_short', 
    'save_source_results_txt', 

    
    'plot_spectra',
    'plot_merged_simple',
    'plot_stacks',
    
    'merge_spectra',
    'merge_spectra_simple',

    'measure_redshift_cross_correlation',
    'measure_redshift_from_lines',
    'compute_weights', 
    
    'line_type',
    'final_redshift_estimation'
]
