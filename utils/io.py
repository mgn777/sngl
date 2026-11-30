"""Input/Output utilities for WEAVE IFU cube processing"""
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from astropy.io import fits
from astropy.wcs import WCS
import ppxf.ppxf_util as util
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

import numpy as np
from ppxf import ppxf
import ppxf.ppxf_util as util
from astropy.io import fits
import glob

def load_miles_templates_fits(template_dir, velscale=150.0, lam_range=[3700, 7300]):
    """
    Charge les templates MILES depuis les fichiers FITS
    
    Parameters
    ----------
    template_dir : str
        Dossier contenant les fichiers .fits (s0001.fits, s0002.fits, ...)
    velscale : float
        Échelle de vitesse en km/s (150 est une bonne valeur pour WEAVE)
    lam_range : list
        Plage spectrale [min, max] en Angströms
    
    Returns
    -------
    templates : ndarray
        Templates rebinées (n_pixels, n_templates)
    ln_lam_temp : ndarray
        Log des longueurs d'onde des templates
    """
    # Récupérer tous les fichiers FITS
    template_files = sorted(glob.glob(f"{template_dir}/s*.fits"))
    print(f"Found {len(template_files)} MILES templates")
    
    # Prendre un sous-ensemble (50-100 suffisent)
    # Les fichiers sont triés par température, on prend un échantillon
    step = max(1, len(template_files) // 50)
    template_files = template_files[::step][:50]
    print(f"Using {len(template_files)} templates")
    
    templates_list = []
    ln_lam_temp = None
    
    for tfile in template_files:
        # Lire le FITS
        hdul = fits.open(tfile)
        flux = hdul[0].data.astype(np.float32)
        
        # Longueurs d'onde depuis l'en-tête
        header = hdul[0].header
        crval1 = header.get('CRVAL1', 3500.0)
        cdelt1 = header.get('CDELT1', 1.0)
        naxis1 = header.get('NAXIS1', len(flux))
        wave = crval1 + cdelt1 * np.arange(naxis1)
        hdul.close()
        
        # Sélectionner la plage spectrale
        mask = (wave >= lam_range[0]) & (wave <= lam_range[1])
        wave_sel = wave[mask]
        flux_sel = flux[mask]
        
        if len(wave_sel) < 10:
            continue
        
        # Rebinage logarithmique
        flux_log, ln_lam, _ = util.log_rebin(
            [wave_sel[0], wave_sel[-1]], flux_sel, velscale=velscale
        )
        
        if ln_lam_temp is None:
            ln_lam_temp = ln_lam
        
        templates_list.append(flux_log)
    
    # Transposer pour avoir (n_pixels, n_templates)
    templates = np.array(templates_list).T
    
    print(f"Templates shape: {templates.shape}")
    
    return templates, ln_lam_temp


