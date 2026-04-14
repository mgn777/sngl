"""Core processing utilities for WEAVE IFU cube stacking and extraction"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np

from astropy.nddata import Cutout2D
from astropy import units as u
from astropy.coordinates import SkyCoord

# Photometry
from photutils.aperture import aperture_photometry, CircularAperture






def compute_wavelength_array(header):
    """Compute wavelength array from FITS header WCS info
    
    Uses standard WCS formula: λ = (pixel + CRPIX3 - 1) * CD3_3 + CRVAL3
    
    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header containing NAXIS3, CRPIX3, CD3_3, CRVAL3
    
    Returns
    -------
    wavelength : ndarray
        1D wavelength array
    """
    wavelength = (np.arange(header['NAXIS3']) + header['CRPIX3'] - 1) * header['CD3_3'] + header['CRVAL3']
    return wavelength


def compute_aperture_radius_px(aperture_radius_as, wcs):
    """Convert aperture radius from arcsec to pixels
    
    Parameters
    ----------
    aperture_radius_as : float
        Aperture radius in arcseconds
    wcs : WCS
        2D WCS object
    
    Returns
    -------
    aperture_radius_px : float
        Aperture radius in pixels
    """
    as_per_px = 3600.0 * wcs.proj_plane_pixel_scales()[0].value
    aperture_radius_px = aperture_radius_as / as_per_px
    return aperture_radius_px


def process_cube(im, sensfunc, position, size, wcs, catalog, aprad_px, 
                 lam=None, source_indices=None, wavelength_indices=None):
    """Process IFU cube: simultaneously stack and extract spectra
    
    Single pass through wavelengths to create stacked image AND extract spectra
    for all sources. Much more efficient than separate functions.
    
    Parameters
    ----------
    im : ndarray
        3D image data (wavelength, y, x)
    sensfunc : ndarray
        1D sensitivity function (one value per wavelength channel)
    position : SkyCoord
        Center position for spatial cutout
    size : Quantity
        Size of spatial cutout (e.g., 80*u.arcsec)
    wcs : WCS
        2D WCS object (wavelength axis already dropped)
    catalog : pandas.DataFrame
        Source catalog with 'ra' and 'dec' columns
    aprad_px : float
        Aperture radius in pixels
    lam : ndarray, optional
        1D wavelength array. If provided, will be trimmed to wavelength_indices
    source_indices : list, optional
        List of source indices to extract. If None, extracts all sources
    wavelength_indices : tuple, optional
        (min_idx, max_idx) wavelength range. Default: all wavelengths
    
    Returns
    -------
    im_stack : ndarray
        2D stacked image
    cutout_wcs : WCS
        WCS of the spatial cutout
    spectra : ndarray
        2D array (wavelength, source_index) with extracted flux
    lam_trimmed : ndarray, optional
        Trimmed wavelength array (only returned if lam is provided)
    """
    if wavelength_indices is None:
        lind_min, lind_max = 0, im.shape[0]
    else:
        lind_min, lind_max = wavelength_indices
    
    n_wavelengths = lind_max - lind_min
    n_sources = len(catalog)
    
    # Trim wavelength array if provided
    if lam is not None:
        lam_trimmed = lam[lind_min:lind_max]
    
    # Initialize
    first_cutout = Cutout2D(im[lind_min, :, :], position=position, size=size, wcs=wcs)
    height, width = first_cutout.data.shape
    im_stack = np.zeros((height, width))
    cutout_wcs = first_cutout.wcs
    spectra = np.zeros((n_wavelengths, n_sources))
    
    # Determine which sources to extract
    if source_indices is None:
        sources_to_extract = range(n_sources)
    elif isinstance(source_indices, (list, tuple)) and len(source_indices) == 2:
        # Handle range like [0, 153] or (0, 153)
        sources_to_extract = range(source_indices[0], source_indices[1] + 1)
    else:
        sources_to_extract = source_indices
    
    # Single loop over wavelengths
    idx = 0
    for l in range(lind_min, lind_max):
        # Create cutout once per wavelength
        img_cutout = Cutout2D(im[l, :, :], position=position, size=size, wcs=wcs)
        im_l = img_cutout.data * sensfunc[l]
        
        # Stack
        im_stack += im_l
        
        # Extract spectra for selected sources
        for i in sources_to_extract:
            if i < n_sources:  # Safety check
                ra, dec = catalog['ra'].iloc[i], catalog['dec'].iloc[i]
                src_pos = SkyCoord(ra, dec, unit='deg', frame='icrs')
                pos_px = img_cutout.wcs.world_to_pixel(src_pos)
                
                source_aperture = CircularAperture(pos_px, r=aprad_px)
                source_phot_table = aperture_photometry(im_l, source_aperture, method='exact')
                spectra[idx, i] = source_phot_table['aperture_sum'][0]
        
        idx += 1
    
    if lam is not None:
        return im_stack, cutout_wcs, spectra, lam_trimmed
    else:
        return im_stack, cutout_wcs, spectra


def normalize_spectra_matrix(spectra, method='median', sigma=3.0, inplace=True):
    """
    Normalise une matrice de spectres (wavelength, source_index)
    
    Parameters:
    -----------
    spectra : ndarray
        Matrice (n_wavelengths, n_sources)
    method : str
        'median', 'max', 'robust'
    sigma : float
        Seuil de rejet pour la méthode robuste (défaut: 3.0)
    inplace : bool
        Si True, modifie la matrice originale
    
    Returns:
    --------
    spectra_norm : ndarray
        Spectres normalisés
    norm_factors : ndarray
        Facteurs de normalisation pour chaque source
    """
    from scipy.stats import median_abs_deviation
    
    n_sources = spectra.shape[1]
    norm_factors = np.zeros(n_sources)
    
    if not inplace:
        spectra_norm = spectra.copy()
    else:
        spectra_norm = spectra
    
    for i in range(n_sources):
        spec = spectra_norm[:, i]
        
        # Ne garder que les valeurs finies et positives
        valid = spec[np.isfinite(spec) & (spec > 0)]
        
        if len(valid) == 0:
            # print(f"⚠️ Source {i}: aucune valeur valide trouvée, facteur = 1")
            norm_factor = 1.0
        else:
            if method == 'median':
                # Médiane simple
                norm_factor = np.median(valid)
                
            elif method == 'max':
                # Maximum
                norm_factor = np.max(valid)
                
            elif method == 'robust':
                # Méthode robuste avec MAD (Median Absolute Deviation)
                # Étape 1: Médiane
                median = np.median(valid)
                
                # Étape 2: MAD (écart absolu médian)
                mad = np.median(np.abs(valid - median))
                
                # Étape 3: Conversion en sigma robuste
                sigma_robust = mad * 1.4826
                
                # Étape 4: Masque des inliers (points dans ± sigma)
                mask = np.abs(valid - median) < sigma * sigma_robust
                
                # Étape 5: Médiane des inliers
                if np.any(mask):
                    norm_factor = np.median(valid[mask])
                else:
                    norm_factor = median
                    
                print(f"   Source {i}: robuste: median={median:.3e}, MAD={mad:.3e}, "
                      f"rejetés={len(valid)-np.sum(mask)}/{len(valid)}")
            
            else:
                raise ValueError(f"Method '{method}' not recognized. Use 'median', 'max', or 'robust'")
        
        # Application de la normalisation
        if norm_factor > 0 and np.isfinite(norm_factor):
            spectra_norm[:, i] = spec / norm_factor
            norm_factors[i] = norm_factor
        else:
            print(f"⚠️ Source {i}: facteur invalide ({norm_factor}), pas de normalisation")
            spectra_norm[:, i] = spec
            norm_factors[i] = 1.0
    
    return spectra_norm, norm_factors