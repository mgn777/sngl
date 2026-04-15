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


def process_cube(im_path, sensfunc, position, size, wcs, catalog, aprad_px, 
                 lam=None, source_indices=None, wavelength_indices=None, 
                 batch_size=500):
    """
    Process IFU cube: simultaneously stack and extract spectra
    
    Fixed to handle 3D cubes correctly with Cutout2D
    """
    # import mmap
    
    # Memory-map the cube
    im = np.load(im_path, mmap_mode='r')
    
    # Setup wavelength range
    if wavelength_indices is None:
        lind_min, lind_max = 0, im.shape[0]
    else:
        lind_min, lind_max = wavelength_indices
    
    n_wavelengths = lind_max - lind_min
    n_sources = len(catalog)
    
    # Determine sources to extract
    if source_indices is None:
        sources_to_extract = np.arange(n_sources)
    elif isinstance(source_indices, (list, tuple)) and len(source_indices) == 2:
        sources_to_extract = np.arange(source_indices[0], min(source_indices[1] + 1, n_sources))
    else:
        sources_to_extract = np.array(source_indices)
    
    n_extract = len(sources_to_extract)
    
    # Step 1: Get a single cutout to determine shape and WCS
    print("Initializing cutout...")
    temp_cutout = Cutout2D(im[lind_min, :, :], position=position, size=size, wcs=wcs)
    height, width = temp_cutout.data.shape
    cutout_wcs = temp_cutout.wcs
    
    # Pre-compute source pixel coordinates (using the WCS from cutout)
    print(f"Pre-computing coordinates for {n_extract} sources...")
    src_coords_px = _compute_coordinates_vectorized(catalog, sources_to_extract, cutout_wcs)
    
    # Initialize outputs
    im_stack = np.zeros((height, width), dtype=np.float32)
    spectra = np.zeros((n_wavelengths, n_extract), dtype=np.float32)
    
    # Process wavelengths in batches (chunks)
    print(f"Processing {n_wavelengths} wavelengths...")
    
    # Use chunked processing to balance memory and speed
    chunk_size = min(batch_size, n_wavelengths)
    
    global_idx = 0
    
    for chunk_start in range(0, n_wavelengths, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_wavelengths)
        wl_indices = range(lind_min + chunk_start, lind_min + chunk_end)
        
        print(f"  Processing wavelengths {chunk_start}-{chunk_end}...")
        
        # Process each wavelength in this chunk
        for local_idx, wl_idx in enumerate(wl_indices):
            # Create cutout for this wavelength
            img_cutout = Cutout2D(im[wl_idx, :, :], position=position, size=size, wcs=wcs)
            im_l = img_cutout.data * sensfunc[wl_idx]
            
            # Add to stack
            im_stack += im_l
            
            # Extract spectra for all sources at this wavelength
            # Use batch processing for sources if many
            for batch_start in range(0, n_extract, batch_size):
                batch_end = min(batch_start + batch_size, n_extract)
                batch_coords = src_coords_px[batch_start:batch_end]
                
                # ✅ CORRECTION ICI - Ne pas créer une liste d'apertures
                # Créer un SEUL objet CircularAperture avec TOUTES les positions
                apertures = CircularAperture(batch_coords, r=aprad_px)
                
                # Aperture photometry (maintenant ça fonctionne!)
                phot_table = aperture_photometry(im_l, apertures, method='exact')
                
                # Store results
                global_idx = chunk_start + local_idx
                spectra[global_idx, batch_start:batch_end] = phot_table['aperture_sum'].value
    
    # Return results
    if lam is not None:
        lam_trimmed = lam[lind_min:lind_max]
        return im_stack, cutout_wcs, spectra, lam_trimmed
    else:
        return im_stack, cutout_wcs, spectra




def _compute_coordinates_vectorized(catalog, source_indices, wcs_obj):
    """Vectorized coordinate computation - much faster than loop"""
    # Extract RA/Dec for selected sources
    ra_vals = catalog['ra'].iloc[source_indices].values
    dec_vals = catalog['dec'].iloc[source_indices].values
    
    # Create SkyCoord array
    src_coords = SkyCoord(ra_vals, dec_vals, unit='deg', frame='icrs')
    
    # Vectorized world_to_pixel (if supported by your WCS)
    # Fallback to list comprehension if not vectorized
    try:
        x, y = wcs_obj.world_to_pixel(src_coords)
        return np.column_stack([x, y])
    except (TypeError, NotImplementedError):
        # Fallback for non-vectorized WCS
        coords = []
        for coord in src_coords:
            x, y = wcs_obj.world_to_pixel(coord)
            coords.append((x, y))
        return np.array(coords)


def _extract_spectra_batched(im_calibrated, src_coords_px, aprad_px, batch_size):
    """
    Extract spectra in batches to balance memory and speed
    For many sources, creating all apertures at once is memory-intensive
    """
    n_wavelengths, height, width = im_calibrated.shape
    n_sources = len(src_coords_px)
    
    # Initialize output
    spectra = np.zeros((n_wavelengths, n_sources), dtype=np.float32)
    
    # Process sources in batches
    for batch_start in range(0, n_sources, batch_size):
        batch_end = min(batch_start + batch_size, n_sources)
        batch_coords = src_coords_px[batch_start:batch_end]
        batch_n = len(batch_coords)
        
        print(f"  Processing sources {batch_start}-{batch_end}...")
        
        # Create apertures for this batch
        apertures = [CircularAperture(coord, r=aprad_px) for coord in batch_coords]
        
        # Extract for all wavelengths at once for this batch
        batch_spectra = np.zeros((n_wavelengths, batch_n), dtype=np.float32)
        
        # Loop over wavelengths (still needed, but fewer apertures per iteration)
        for i in range(n_wavelengths):
            phot_table = aperture_photometry(im_calibrated[i], apertures, method='exact')
            batch_spectra[i, :] = phot_table['aperture_sum'].values
        
        # Store results
        spectra[:, batch_start:batch_end] = batch_spectra
    
    return spectra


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