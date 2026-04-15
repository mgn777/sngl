"""Input/Output utilities for WEAVE IFU cube processing"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np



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

# def fits_to_npy(fits_path, npy_path=None):
#     """Convert FITS cube to NPY format"""
#     if npy_path is None:
#         npy_path = fits_path.replace('.fits', '.npy').replace('.fit', '.npy')
    
#     print(f"Converting {fits_path} to {npy_path}...")
    
#     # Lire le FITS
#     hdul = fits.open(fits_path)
#     data = hdul[0].data  # Shape: (wavelength, y, x)
#     hdul.close()
    
#     # Sauvegarder en NPY
#     np.save(npy_path, data)
    
#     print(f"Original size: {data.nbytes / 1e9:.2f} GB")
#     print(f"NPY file size: {np.load(npy_path).nbytes / 1e9:.2f} GB")
    
#     return npy_path

