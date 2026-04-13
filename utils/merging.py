import numpy as np
from scipy.signal import correlate

"module to merge blue and red spectra"


def robust_median(data, sigma=3.0):
    """Median that ignores outliers using MAD"""
    data = np.array(data)
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    sigma_robust = mad * 1.4826
    mask = np.abs(data - median) < sigma * sigma_robust
    return np.median(data[mask]), mad


def merge_spectra(wl_b, flux_b, wl_r, flux_r, 
                  norm_reg=(5700,6000), trans=5900, width=100):
    """
    Merge blue and red spectra.
    
    Steps:
    1. Scale red to match blue in norm_reg
    2. Blend in transition zone (trans ± width)
    3. Concatenate
    """
    # Clean NaNs
    flux_b = np.where(np.isfinite(flux_b), flux_b, np.nan)
    flux_r = np.where(np.isfinite(flux_r), flux_r, np.nan)
    
    # Step 1: Normalize (scale red to blue)
    b_mask = (wl_b >= norm_reg[0]) & (wl_b <= norm_reg[1])
    r_mask = (wl_r >= norm_reg[0]) & (wl_r <= norm_reg[1])
    
    b_med, _ = robust_median(flux_b[b_mask])
    r_med, _ = robust_median(flux_r[r_mask])
    scale = b_med / r_med
    flux_r = flux_r * scale
    
    # Step 2: Merge with smooth transition
    trans_mask = (wl_b > trans - width) & (wl_b <= trans)
    
    if trans_mask.any():
        # Interpolate red onto blue wavelengths
        flux_r_interp = np.interp(wl_b[trans_mask], wl_r, flux_r)
        
        # Sigmoid weights
        x = (wl_b[trans_mask] - trans) / (width / 3.0)
        w = 0.5 * (1 - np.tanh(x))
        
        # Blend
        flux_blend = flux_b[trans_mask] * w + flux_r_interp * (1 - w)
        
        # Assemble
        wl = np.concatenate([wl_b[wl_b <= trans - width],
                             wl_b[trans_mask],
                             wl_r[wl_r >= trans + width]])
        flux = np.concatenate([flux_b[wl_b <= trans - width],
                               flux_blend,
                               flux_r[wl_r >= trans + width]])
    else:
        # Simple cut
        wl = np.concatenate([wl_b[wl_b <= trans], wl_r[wl_r >= trans]])
        flux = np.concatenate([flux_b[wl_b <= trans], flux_r[wl_r >= trans]])
    
    return wl, flux, scale

# def merge_spectra_robust(spectra_list, sigma=3.0):

# def cross_correlation_shift(flux1, flux2):
#     """
#     finds the optimal pixel shift to align two spectra using cross-correlation.
    
#     Parameters:
#     -----------
#     flux1, flux2 : array
#         Two spectra to be aligned (1D arrays of flux values).
    
#     Returns:
#     --------
#     shift : int
#         shift in pixels to apply to flux2 to best align it with flux1.
#     """
#     from scipy.signal import correlate
    
#     # Normalisation (pour que la corrélation soit équitable)
#     f1 = (flux1 - np.mean(flux1)) / np.std(flux1)
#     f2 = (flux2 - np.mean(flux2)) / np.std(flux2)
    
#     # Corrélation croisée
#     corr = correlate(f1, f2, mode='same')
    
#     # Position du maximum
#     shift = np.argmax(corr) - len(f1)//2
    
#     return shift
    


# def fit_polynomial_scale(wavelength, ratio, degree=1):
#     """
#     adjusts the red spectrum to match the blue spectrum by fitting a polynomial to the flux ratio as a function of wavelength.
    
#     Parameters:
#     -----------
#     wavelength : array
#         Wavelength
#     ratio : array
#         Ratio of fluxes (blue/red) as a function of wavelength
#     degree : int
#         polynomial degree to fit (default=1 for linear)
    
#     Returns:
#     --------
#     scale_function : function
#         Function that gives the scale factor at any wavelength
#     """
#     # exclude NaN values from the fit
#     mask = np.isfinite(ratio)
#     wl_clean = wavelength[mask]
#     ratio_clean = ratio[mask]
    
#     if len(wl_clean) < 5:
#         return lambda x: np.median(ratio_clean)
    
#     # polynomial fit
#     coeffs = np.polyfit(wl_clean, ratio_clean, deg=degree)
    
#     # scale function to apply to the red spectrum
#     def scale_function(wl):
#         return np.polyval(coeffs, wl)
    
#     return scale_function


