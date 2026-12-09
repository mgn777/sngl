"""Input/Output utilities for WEAVE IFU cube processing"""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from astropy.io import fits
from astropy.wcs import WCS
from astropy.convolution import convolve, Gaussian1DKernel

from scipy.ndimage import gaussian_filter1d



def load_fits_cube(filepath, ext_image=1, ext_sensfunc=5):
    """Load FITS cube data with WCS and sensitivity calibration

    Parameters
    ----------
    filepath : str
        Path to the FITS cube file
    ext_image : int, default=1
        Extension number containing the 3D image data
    ext_sensfunc : int, default=5
        Extension number containing the sensitivity function (1D array)

    Returns
    -------
    im : ndarray
        3D image data (wavelength, y, x)
    wcs : WCS
        2D WCS object (wavelength axis dropped for spatial operations)
    sensfunc : ndarray
        1D sensitivity function for flux calibration
    header : astropy.io.fits.Header
        FITS header from the image extension
    """
    with fits.open(filepath) as hdul:
        im = hdul[ext_image].data
        w = WCS(hdul[ext_image].header)
        sensfunc = hdul[ext_sensfunc].data
        header = hdul[ext_image].header

    wcs = w.dropaxis(2)  # Drop the wavelength axis for spatial operations

    return im, wcs, sensfunc, header


def load_catalog(filepath):
    """Load source catalog from CSV file

    Parameters
    ----------
    filepath : str
        Path to the CSV catalog file containing source positions and properties

    Returns
    -------
    catalog : pandas.DataFrame
        DataFrame with source data (columns: ra, dec, z_phot_mean, dered_mag_r, type, etc.)
    """

    return pd.read_csv(filepath)

def load_detrended_spectrum(filename):
    """
    Charge un spectre détendu depuis un fichier .dat
    Format attendu: colonne1 = wavelength, colonne2 = flux_detrended
    """
    data = np.loadtxt(filename)
    wavelength = data[:, 0]
    flux = data[:, 1]

    # Nettoyer les valeurs aberrantes
    valid = np.isfinite(flux) & (flux != 0)
    wavelength = wavelength[valid]
    flux = flux[valid]

    return wavelength, flux


# fits file type of template
def load_template(template_file, wavelength_range=(1680, 9505),
                  sigma_hp=100, sigma_smooth=9/2.355):
    with fits.open(template_file) as hdul:
        flux_raw = hdul[0].data.astype(np.float64)
        h        = hdul[0].header
        wave_raw = h['CRVAL1'] + h['CDELT1'] * (np.arange(len(flux_raw)) + 1 - h.get('CRPIX1', 1.0))

    wavelength_mask = (wave_raw >= wavelength_range[0]) & (wave_raw <= wavelength_range[1])
    template_wave = wave_raw[wavelength_mask]
    template_flux_raw = flux_raw[wavelength_mask]
    template_continuum = gaussian_filter1d(template_flux_raw, sigma=sigma_hp)
    template_flux_conv = convolve(template_flux_raw, Gaussian1DKernel(sigma_smooth))


    # Version for CCF — high-pass filtered to match spectrum processing
    template_flux_detrended = template_flux_raw /template_continuum

    template_flux_conv_detrended = template_flux_conv /template_continuum

    # Version for display — keep continuum, just normalize
    template_flux_display = template_flux_conv_detrended.copy()

    return template_wave, template_flux_detrended, template_flux_display