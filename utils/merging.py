import numpy as np


def sigma_clip_mad(data, sigma=3.0):
    """
    Perform sigma clipping using the Median Absolute Deviation (MAD) method.
    
    Parameters:
    data (array-like): Input data to be sigma clipped.
    sigma (float): The number of MADs to use as the clipping threshold.
    
    Returns:
    array-like: A boolean mask indicating which data points are not clipped.
    """
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    
    if mad == 0:
        return np.ones_like(data, dtype=bool)  # No variation, keep all data
    
    threshold = sigma * mad
    return np.abs(data - median) < threshold


def robust_median(data, sigma=3.0):
    """
    Compute a robust median of the data using sigma clipping.
    
    Parameters:
    data (array-like): Input data to compute the robust median from.
    sigma (float): The number of MADs to use as the clipping threshold.
    
    Returns:
    float: The robust median of the input data.
    """
    mask = sigma_clip_mad(data, sigma=sigma)
    return np.median(data[mask])

# def merge_spectra_robust(spectra_list, sigma=3.0):

def cross_correlation_shift(flux1, flux2):
    """
    finds the optimal pixel shift to align two spectra using cross-correlation.
    
    Parameters:
    -----------
    flux1, flux2 : array
        Two spectra to be aligned (1D arrays of flux values).
    
    Returns:
    --------
    shift : int
        shift in pixels to apply to flux2 to best align it with flux1.
    """
    from scipy.signal import correlate
    
    # Normalisation (pour que la corrélation soit équitable)
    f1 = (flux1 - np.mean(flux1)) / np.std(flux1)
    f2 = (flux2 - np.mean(flux2)) / np.std(flux2)
    
    # Corrélation croisée
    corr = correlate(f1, f2, mode='same')
    
    # Position du maximum
    shift = np.argmax(corr) - len(f1)//2
    
    return shift
    


def fit_polynomial_scale(wavelength, ratio, degree=1):
    """
    adjust the red spectrum to match the blue spectrum by fitting a polynomial to the flux ratio as a function of wavelength.
    
    Parameters:
    -----------
    wavelength : array
        Wavelength
    ratio : array
        Ratio of fluxes (blue/red) as a function of wavelength
    degree : int
        polynomial degree to fit (default=1 for linear)
    
    Returns:
    --------
    scale_function : function
        Function that gives the scale factor at any wavelength
    """
    # exclude NaN values from the fit
    mask = np.isfinite(ratio)
    wl_clean = wavelength[mask]
    ratio_clean = ratio[mask]
    
    if len(wl_clean) < 5:
        return lambda x: np.median(ratio_clean)
    
    # polynomial fit
    coeffs = np.polyfit(wl_clean, ratio_clean, deg=degree)
    
    # scale function to apply to the red spectrum
    def scale_function(wl):
        return np.polyval(coeffs, wl)
    
    return scale_function
