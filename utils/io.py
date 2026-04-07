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
    header : Header
        FITS header from the image extension
    """
    with fits.open(filepath) as hdul:
        im = hdul[ext_image].data
        w = WCS(hdul[ext_image].header)
        sensfunc = hdul[ext_sensfunc].data
        header = hdul[ext_image].header
    
    wcs = w.dropaxis(2)  # Drop the wavelength axis for spatial operations
    
    return im, w,wcs, sensfunc, header


def load_catalog(filepath):
    """Load source catalog from CSV file
    
    Parameters
    ----------
    filepath : str
        Path to the CSV catalog file containing source positions and properties
    
    Returns
    -------
    catalog : astropy.table.Table
        Table with source data (columns: ra, dec, z_phot_mean, dered_mag_r, type, etc.)
    """
    catalog = ascii.read(filepath)
    return catalog