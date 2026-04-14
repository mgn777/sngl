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
    
    # Step 1: Normalize (scale red to blue)
    b_mask = (wl_b >= norm_reg[0]) & (wl_b <= norm_reg[1])
    r_mask = (wl_r >= norm_reg[0]) & (wl_r <= norm_reg[1])
    
    # print(f"\n=== DEBUG MERGE_SPECTRA ===")
    # print(f"b_mask sum: {np.sum(b_mask)}, r_mask sum: {np.sum(r_mask)}")
    # print(f"flux_b[b_mask] sample: {flux_b[b_mask][:5]}")
    # print(f"flux_r[r_mask] sample: {flux_r[r_mask][:5]}")
    
    b_med, b_mad = robust_median(flux_b[b_mask])
    r_med, r_mad = robust_median(flux_r[r_mask])
    
    print(f"b_med: {b_med:.6e}, r_med: {r_med:.6e}")
    
    if r_med == 0 or not np.isfinite(r_med):
        print("Scale factor impossible")
        # Fallback: utilise la médiane simple sans robust_median
        r_med = np.median(flux_r[r_mask][np.isfinite(flux_r[r_mask])])
        print(f"  Fallback r_med: {r_med:.6e}")
    
    scale = b_med / r_med
    print(f"scale: {scale:.6e}")
    
    if not np.isfinite(scale):
        print("not finite scale, returning blue spectrum only")
        return wl_b, np.zeros_like(wl_b), 1.0
    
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



