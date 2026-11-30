import numpy as np
from scipy.signal import correlate

"module to merge blue and red spectra"


# def robust_median(data, sigma=3.0):
#     """Median that ignores outliers using MAD"""
#     data = np.array(data)
#     median = np.median(data)
#     mad = np.median(np.abs(data - median))
#     sigma_robust = mad * 1.4826
#     mask = np.abs(data - median) < sigma * sigma_robust
#     return np.median(data[mask]), mad


def fill_nans(flux):
    """Fill NaNs with median value"""
    flux = flux.copy()
    nan_mask = np.isnan(flux)
    if np.any(nan_mask):
        flux[nan_mask] = np.nanmedian(flux)
    return flux

def mad_scale(flux, sigma=3):
    """MAD scaling - returns flux with outliers clipped"""
    median = np.nanmedian(flux)
    mad = np.nanmedian(np.abs(flux - median)) * 1.4826
    
    # Create mask for inliers
    mask = np.abs(flux - median) < sigma * mad
    
    # Scale factor from inliers only
    scale_factor = np.nanmedian(flux[mask])
    
    return flux / scale_factor, scale_factor





def merge_spectra(wl_b, flux_b, wl_r, flux_r,
                  norm_reg_b=(5200, 5480),
                  norm_reg_r=(6100, 6400),
                  trans=5900, width=100):

    # Work on copies to avoid modifying originals
    flux_b = flux_b.copy().astype(float)
    flux_r = flux_r.copy().astype(float)

    # Clip cosmic rays in each arm independently
    for flux in [flux_b, flux_r]:
        mad = np.nanmedian(np.abs(flux - np.nanmedian(flux))) * 1.4826
        if mad > 0:
            flux[np.abs(flux - np.nanmedian(flux)) > 10 * mad] = np.nan

    # Scale using MAD of |flux| in clean non-overlapping regions
    b_mask = (wl_b >= norm_reg_b[0]) & (wl_b <= norm_reg_b[1])
    r_mask = (wl_r >= norm_reg_r[0]) & (wl_r <= norm_reg_r[1])

    b_amp = np.nanmedian(np.abs(flux_b[b_mask]))
    r_amp = np.nanmedian(np.abs(flux_r[r_mask]))

    if r_amp == 0 or not np.isfinite(r_amp) or not np.isfinite(b_amp) or b_amp == 0:
        print("  Warning: scale invalid, using 1.0")
        scale = 1.0
    else:
        scale = b_amp / r_amp

    print(f"  Scale: {scale:.4f}  (b_amp={b_amp:.4e}, r_amp={r_amp:.4e})")
    flux_r_scaled = flux_r * scale

    # Sigmoid blend in transition zone
    mask_blue_only = wl_b < (trans - width/2)
    mask_red_only  = wl_r > (trans + width/2)
    mask_blend_b   = (wl_b >= trans - width/2) & (wl_b <= trans + width/2)

    if mask_blend_b.any():
        wl_blend     = wl_b[mask_blend_b]
        flux_b_blend = flux_b[mask_blend_b]
        flux_r_blend = np.interp(wl_blend, wl_r, flux_r_scaled)

        x      = (wl_blend - trans) / (width / 6.0)
        w_blue = 0.5 * (1 - np.tanh(x))
        w_red  = 1 - w_blue

        # Handle NaNs in blend zone
        nan_b = ~np.isfinite(flux_b_blend)
        nan_r = ~np.isfinite(flux_r_blend)
        flux_b_blend = np.where(nan_b, 0.0, flux_b_blend)
        flux_r_blend = np.where(nan_r, 0.0, flux_r_blend)
        # If one side is NaN, use 100% of the other
        w_blue = np.where(nan_b, 0.0, w_blue)
        w_red  = np.where(nan_r, 0.0, w_red)
        # Renormalize weights
        w_total = w_blue + w_red
        w_total = np.where(w_total == 0, 1.0, w_total)
        w_blue /= w_total
        w_red  /= w_total

        flux_blend = flux_b_blend * w_blue + flux_r_blend * w_red

        wl   = np.concatenate([wl_b[mask_blue_only],
                                wl_blend,
                                wl_r[mask_red_only]])
        flux = np.concatenate([flux_b[mask_blue_only],
                                flux_blend,
                                flux_r_scaled[mask_red_only]])
    else:
        wl   = np.concatenate([wl_b[wl_b <= trans], wl_r[wl_r > trans]])
        flux = np.concatenate([flux_b[wl_b <= trans], flux_r_scaled[wl_r > trans]])

    if not np.all(np.diff(wl) > 0):
        print("  Warning: wavelength not monotonic after merge!")

    return wl, flux, scale



def merge_spectra_simple(wl_b, flux_b, wl_r, flux_r):
    """
    Merge two spectra (blue and red) by matching median flux in overlapping region.
    
    Parameters:
    -----------
    wl_b, flux_b : array-like
        Blue spectrum wavelengths and fluxes
    wl_r, flux_r : array-like
        Red spectrum wavelengths and fluxes
    
    Returns:
    --------
    wl, flux : array-like
        Merged spectrum
    """
    
    # Find overlapping wavelength range
    overlap_mask = (wl_b >= wl_r.min()) & (wl_b <= wl_r.max())
    
    if not np.any(overlap_mask):
        # No overlap, just concatenate
        wl = np.concatenate([wl_b, wl_r])
        flux = np.concatenate([flux_b, flux_r])
    else:
        # Calculate offset to match spectra in overlap region
        flux_b_overlap = flux_b[overlap_mask]
        flux_r_interp = np.interp(wl_b[overlap_mask], wl_r, flux_r)
        
        # Use median difference to offset the blue spectrum
        offset = np.nanmedian(flux_r_interp - flux_b_overlap)
        flux_b_corrected = flux_b + offset
        
        # Concatenate and sort
        wl = np.concatenate([wl_b, wl_r])
        flux = np.concatenate([flux_b_corrected, flux_r])
        
    # Sort by wavelength
    sort_idx = np.argsort(wl)
    wl = wl[sort_idx]
    flux = flux[sort_idx]
    
    return wl, flux



