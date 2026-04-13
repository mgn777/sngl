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
    



