from scipy.optimize import curve_fit
import numpy as np



def compute_weights(wavelength, flux, bad_regions=()):
    """
    Build weight array combining:
    - Static bad regions (instrument artifacts, always same wavelengths)
    - Cosmic rays / extreme outliers
    - NaNs
    """
    mad = np.median(np.abs(flux - np.median(flux))) * 1.4826
    mad = max(mad, 1e-10)

    weights = np.ones(len(flux))

    # Static bad regions
    for wl_min, wl_max in bad_regions:
        weights[(wavelength >= wl_min) & (wavelength <= wl_max)] = 0.0

    # Cosmic rays / extreme outliers
    # weights[np.abs(flux) > 10 * mad] = 0.0

    # NaNs
    weights[~np.isfinite(flux)] = 0.0

    n_masked = np.sum(weights == 0)
    print(f"  Masking: {n_masked} / {len(weights)} pixels "
          f"({100*n_masked/len(weights):.1f}%)")
    return weights



# ============ WEIGHTED CCF ============
def measure_redshift_cross_correlation(wavelength, flux, template_wave, template_flux,
                                      weights, redshift_guess=0.0, 
                                      z_width=0.2, n_z=500, extra_zs=None):
    # ALLOW SLIGHT NEGATIVE REDSHIFTS FOR FOREGROUND STARS / LOW-Z GALAXIES
    z_floor = -0.05 

    if extra_zs:
        all_z = [redshift_guess] + list(extra_zs)
        z_min = max(z_floor, min(z - z_width for z in all_z))
        z_max = max(z + z_width for z in all_z)
    else:
        z_min = max(z_floor, redshift_guess - z_width)
        z_max = redshift_guess + z_width
        
    z_grid = np.linspace(z_min, z_max, n_z)
    correlation = np.zeros(n_z)
    print(f"  Searching z in [{z_min:.4f}, {z_max:.4f}]...")

    good = weights > 0
    flux_good = flux[good]
    flux_std  = np.std(flux_good)

    if flux_std == 0:
        raise ValueError("Flux std = 0")
    
    flux_norm = np.zeros_like(flux)
    flux_norm[good] = (flux_good - np.mean(flux_good)) / flux_std
    
    for i, z in enumerate(z_grid):
        temp = np.interp(wavelength, template_wave * (1 + z),
                         template_flux, left=np.nan, right=np.nan)
        temp_good = temp[good]
        temp_std  = np.std(temp_good)

        if temp_std == 0:
            continue

        temp_norm = np.zeros_like(temp)
        temp_norm[good] = (temp_good - np.mean(temp_good)) / temp_std

        correlation[i] = np.sum(weights * flux_norm * temp_norm)
        
    from scipy.signal import find_peaks

    # Prominence thresholding for peak hunting
    peak_idx, props = find_peaks(
        correlation,
        prominence=1.0 * np.std(correlation),
        distance=10
    )
    
    
    if len(peak_idx) == 0:
        print("  No peaks found with prominence filter — falling back to global maxima")
        # Prendre les 10 plus hauts points de la corrélation espacés d'au moins 10 points
        from scipy.signal import argrelmax
        peak_idx = argrelmax(correlation, order=10)[0]
        if len(peak_idx) == 0:
            peak_idx = np.array([np.argmax(correlation)])
        
    refined_peaks = []
    for idx in peak_idx:
        left  = max(0, idx - 5)
        right = min(len(correlation), idx + 6)
        local_max = left + np.argmax(correlation[left:right])
        refined_peaks.append(local_max)

    peak_idx = np.unique(refined_peaks)
    indexing_map = np.clip(np.round(peak_idx).astype(int), 0, len(correlation) - 1)
    sort_order = np.argsort(correlation[indexing_map])[::-1]
    peak_idx = peak_idx[sort_order]

    top_peaks = peak_idx[:10].astype(int)
    
    print("\nTop CCF candidates:")
    for idx in top_peaks:
        print(f"z={z_grid[int(idx)]:.5f} CCF={correlation[int(idx)]:.2f}")
        
    best_idx = np.argmax(correlation)
    return z_grid[best_idx], best_idx, z_grid, correlation, top_peaks


# ============ GAUSSIAN FIT TO CCF PEAK ============

def fit_ccf_peak(z_grid, correlation, best_idx, half_width=15):
    # 1. Add a baseline offset parameter to handle non-zero CCF floors
    def gaussian_with_baseline(x, amp, mean, sigma, offset):
        return amp * np.exp(-(x - mean)**2 / (2 * sigma**2)) + offset

    left  = max(0, best_idx - half_width)
    right = min(len(z_grid), best_idx + half_width)
    z_reg = z_grid[left:right]
    c_reg = correlation[left:right]
    
    best_z = z_grid[best_idx]
    
    # Calculate your actual grid pixel spacing (dz)
    dz = np.median(np.diff(z_grid)) if len(z_grid) > 1 else 0.0001

    # 2. Establish smart, physics-based initial guesses (p0)
    c_min, c_max = np.min(c_reg), np.max(c_reg)
    p0 = [
        c_max - c_min,  # amp: peak height above baseline
        best_z,         # mean: start exactly at the discrete maximum
        dz * 2.0,       # sigma: a sensible starting width (a couple of pixels)
        c_min           # offset: the baseline floor
    ]

    # 3. SET STRICT BOUNDS: Do not let the mean drift more than 2.5 pixels away!
    # Sub-pixel fitting should only fine-tune the center, never relocate it.
    max_drift = 2.5 * dz
    bounds = (
        [0.0,      best_z - max_drift,  dz * 0.5,  -np.inf], # Lower bounds
        [np.inf,   best_z + max_drift,  dz * 10.0,  np.inf]  # Upper bounds
    )

    try:
        popt, pcov = curve_fit(gaussian_with_baseline, z_reg, c_reg, 
                               p0=p0, bounds=bounds, maxfev=5000)
        
        # Calculate formal uncertainty from the covariance matrix diagonal
        perr = np.sqrt(np.diag(pcov)) if pcov is not None else [0.0, dz, 0.0, 0.0]
        z_unc = perr[1]
        
        # Return a lambda compatible with your original code's signature if it plots later
        fit_func = lambda x, a, m, s: gaussian_with_baseline(x, a, m, s, popt[3])
        
        return popt[1], z_unc, fit_func, z_reg, popt
        
    except Exception as e:
        print(f"Gaussian fit failed: {e}. Falling back to discrete grid peak.")
        # Safe fallback: return the discrete peak with a 1-pixel uncertainty
        return best_z, dz, None, z_reg, None





#To fit each line 
def fit_line_redshift_simple(
    wl,
    flux,
    line_rest,
    line_name, 
    z_guess,
    window_ang=50,
    line_type='emission', 
    sigma_inst_kms=51.0,
    sigma_smooth_pix=0.0, 
    weights=None, 
    bad_regions=()
):
    c_kms = 299792.458
    
    # ─── 1. DYNAMIC WINDOWING FOR DOUBLETS ───
    # # Shrink the window for Ca II lines so they don't ingest each other's absorption dips
    # if "Ca" in str(line_name) or line_rest in [3933.66, 3968.47]:
    #     window_ang = 15.0  # Narrower window isolates the individual line components

    obs_expected = line_rest * (1 + z_guess)
    if bad_regions: 
        for wl_bad_min, wl_bad_max in bad_regions:
            if (obs_expected - window_ang < wl_bad_max and 
                obs_expected + window_ang > wl_bad_min):
                overlap = min(obs_expected + window_ang, wl_bad_max) - \
                        max(obs_expected - window_ang, wl_bad_min)
                if overlap > 0.5 * window_ang:   
                    print(f"    {line_rest:.0f}Å: window overlaps bad region, skipped")
                    return None

    mask = (wl > obs_expected - window_ang) & (wl < obs_expected + window_ang)

    if np.sum(mask) < 10:
        print("not enough pixels in the window")
        return None

    wl_win = wl[mask]
    fl_win = flux[mask]
    w_win  = weights[mask] if weights is not None else np.ones(len(wl_win))
    
    # Local continuum subtraction
    edge = (wl_win < obs_expected - window_ang*0.4) | (wl_win > obs_expected + window_ang*0.4)
    edge_clean = edge & (w_win > 0)

    if np.sum(edge_clean) > 5:
        coeff = np.polyfit(wl_win[edge_clean], fl_win[edge_clean], 1)
        continuum = np.polyval(coeff, wl_win)
        fl_win = fl_win - continuum
    
    def gaussian(x, amp, center, sigma):
        return amp * np.exp(-(x-center)**2 / (2*sigma**2))

    valid_pix = w_win > 0
    if np.sum(valid_pix) < 5:
        print("Not enough valid pixels (<5)")
        return None

    noise_scale = np.std(fl_win[edge_clean]) if np.sum(edge_clean) > 5 else np.std(fl_win[valid_pix])
    if noise_scale == 0:
        print("unresolved noise scale: set to 1.0")
        noise_scale = 1.0
    
    # Absorption lines in passive galaxies are kinematically broadened 
    # by stellar velocity dispersion (typically 150-300 km/s).
    # Initialize a slightly wider guess (~4.5Å) for absorption features.
    sigma_guess = 4.5 if line_type == 'absorption' else 3.0
    sigma_max_kms = 400.0  
    sigma_max_ang = (sigma_max_kms / c_kms) * obs_expected  
    sigma_min_ang = (51.0 / c_kms) * obs_expected  

    if line_type == 'emission':
        amp_guess = np.percentile(fl_win[valid_pix], 95)
        fl_scale  = abs(amp_guess) if abs(amp_guess) > 2 * noise_scale else 3 * noise_scale
        p0_amp    = amp_guess / fl_scale  
        bounds    = ([0, obs_expected - 15, sigma_min_ang],
                     [np.inf, obs_expected + 15, sigma_max_ang])
    else:
        amp_guess = np.percentile(fl_win[valid_pix], 5)   
        fl_scale  = abs(amp_guess) if abs(amp_guess) > 2 * noise_scale else 3 * noise_scale
        p0_amp    = amp_guess / fl_scale  
        bounds    = ([-np.inf, obs_expected - 15, sigma_min_ang],
                     [0, obs_expected + 15, sigma_max_ang])

    try:
        popt, pcov = curve_fit(
            gaussian,
            wl_win[valid_pix],
            fl_win[valid_pix] / fl_scale,  
            p0=[p0_amp, obs_expected, sigma_guess],
            bounds=bounds,
            maxfev=5000
        )
        
        # ─── 2. GRACEFUL COVARIANCE OVERFLOW HANDLING ───
        # Extract individual diagonals instead of evaluating np.any() on the entire array
        diag_pcov = np.diag(pcov)
        
        # We only throw out the fit if the line CENTER (index 1) is completely unconstrained
        if not np.isfinite(diag_pcov[1]) or diag_pcov[1] > 1e10:
            print(f"    {line_rest:.0f}Å: center unconstrained, fit rejected")
            return None
            
        # Safely assign errors, substituting 0.0 if a parameter hit a hard wall limit
        amp_err = np.sqrt(diag_pcov[0]) * fl_scale if np.isfinite(diag_pcov[0]) else 0.0
        center_err = np.sqrt(diag_pcov[1])
        sigma_fit_err = np.sqrt(diag_pcov[2]) if np.isfinite(diag_pcov[2]) else 0.0

        amp = popt[0] * fl_scale          
        center, sigma_fit = popt[1], popt[2]

        noise = np.std(fl_win[edge_clean]) if np.sum(edge_clean) > 5 else np.std(fl_win[valid_pix])       
        snr = abs(amp) / noise if noise > 0 else 0.0
        
        lambda_obs = center
        sigma_obs_kms = c_kms * sigma_fit / lambda_obs
        
        # # Post-fit physical quality filters
        # if line_type == 'emission':
        #     if snr < 2.0: 
        #         return None
        #     # if sigma_fit <= (sigma_min_ang + 1e-2):
        #     #     return None
        # else:
        #     if snr < 1.2: 
        #         return None
        #     # if sigma_obs_kms < 50.0: 
        #     #     return None

        if abs(center - obs_expected) > 14.0:
            return None

        ang_per_pix      = 0.5 #0.30 if lambda_obs < 6000 else 0.48
        sigma_smooth_ang = sigma_smooth_pix * ang_per_pix                                        
        sigma_smooth_kms = c_kms * sigma_smooth_ang / lambda_obs
        sigma_inst_ang   = (sigma_inst_kms / c_kms) * lambda_obs

        sigma_int_kms_sq = sigma_obs_kms**2 - sigma_inst_kms**2 - sigma_smooth_kms**2
        if sigma_int_kms_sq > 0:
            sigma_int_kms = np.sqrt(sigma_int_kms_sq)
            resolved      = True
        else:
            sigma_int_kms = 0.0
            resolved      = False

        sigma_int_ang_sq = sigma_fit**2 - sigma_inst_ang**2 - sigma_smooth_ang**2
        sigma_int_ang    = np.sqrt(sigma_int_ang_sq) if sigma_int_ang_sq > 0 else 0.0

        if resolved and sigma_int_ang > 0 and sigma_fit_err > 0:
            sigma_int_err_ang = (sigma_fit / sigma_int_ang) * sigma_fit_err
            sigma_int_err_kms = (c_kms / lambda_obs) * sigma_int_err_ang
        else:
            sigma_int_err_kms = np.nan
        
        z_err = center_err / line_rest
        if z_err > 0.01:   
            print(f"    {line_rest:.0f}Å: z_err too large ({z_err:.5f}), fit rejected")
            return None
        
        if sigma_fit > 15.0:
            print(f"    {line_rest:.0f}Å: sigma too large ({sigma_fit:.1f}Å), fit rejected")
            return None
        
        return {
            'rest_wave':          line_rest,
            'obs_wave':           center,
            'obs_wave_err':       center_err,
            'z':                  center / line_rest - 1,
            'z_err':              z_err,
            'snr':                snr,
            'amp':                amp,
            'fwhm':               2.355 * sigma_fit,
            'line_type':          line_type,
            'resolved':           resolved,
            'popt':               popt,
            'wl_win':             wl_win,
            'fl_win':             fl_win / fl_scale,   
            'fl_win_phys':        fl_win,
            'sigma_obs_kms':      sigma_obs_kms,
            'sigma_obs_ang':      sigma_fit,
            'sigma_inst_ang':     sigma_inst_ang,
            'sigma_int_ang':      sigma_int_ang,
            'sigma_int_kms':      sigma_int_kms,
            'sigma_int_err_kms':  sigma_int_err_kms,
            'sigma_z_kms':        c_kms * center_err / lambda_obs,
        }

    except Exception as e:
        print(f"    fit failed {line_rest:.0f}Å: {e}")
        return None
    


def measure_redshift_from_lines(wl, flux, weights, z_guess, z_width, 
                                lines_db, min_lines=2, sigma_clip=2.5, sigma_smooth_pix=0.0, bad_regions= ()):
    
    
    results = []
    for line in lines_db['emission_lines']:
        window_ang = max(50, line['wavelength'] * z_width )
        r = fit_line_redshift_simple(wl, flux, line['wavelength'], line["name"], z_guess,
                                window_ang=window_ang, line_type='emission', sigma_smooth_pix=sigma_smooth_pix,
                                weights=weights, bad_regions= bad_regions)
        if r is not None:
            r['name'] = line['name']
            results.append(r)

    for line in lines_db['absorption_lines']:
        window_ang = max(50, line['wavelength'] * z_width )
        r = fit_line_redshift_simple(wl, flux, line['wavelength'], line["name"], z_guess,
                                window_ang=window_ang, line_type='absorption', sigma_smooth_pix=sigma_smooth_pix,
                                weights=weights, bad_regions= bad_regions)
        if r is not None:
            r['name'] = line['name']
            results.append(r)

    if len(results) < min_lines:
        print(f"  Only {len(results)} lines detected")
        return  None, None, results, None, None

    z_vals   = np.array([r['z']     for r in results])
    z_errs   = np.array([r['z_err'] for r in results])
    z_median = np.median(z_vals)
    z_mad    = np.median(np.abs(z_vals - z_median)) * 1.4826
    keep     = np.abs(z_vals - z_median) < sigma_clip * max(z_mad, 1e-4)

    for i, r in enumerate(results):

        r['used'] = bool(keep[i])

    print(f"  Sigma clipping: kept {np.sum(keep)}, rejected {np.sum(~keep)}")
    if np.sum(keep) < min_lines:
        return None, None, results, None, None

    w         = 1.0 / z_errs[keep]**2
    z_mean    = np.sum(w * z_vals[keep]) / np.sum(w)
    z_err_stat   = np.sqrt(1.0 / np.sum(w))
    z_scat    = np.std(z_vals[keep])
    
    # Quadrature combination (recommended)
    z_err_final = np.sqrt(z_err_stat**2 + z_scat**2)

    # Velocity
    c_kms = 299792.458
    v_mean_kms = z_mean * c_kms
    v_err_kms = z_err_final * c_kms  # Use quadrature error here too

    return z_mean, max(z_err_stat, z_scat), results, v_mean_kms, v_err_kms

