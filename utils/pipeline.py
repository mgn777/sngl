"""Per-source WEAVE analysis and sequential or multiprocess orchestration.

Cube stacking and spectrum extraction are performed once by ``main.py``.
This module handles independent source-level merging, detrending, redshift
estimation, and per-source output. Summary tables are updated by the parent
process after workers finish.
"""

import numpy as np
from .analysis import fit_ccf_peak, measure_redshift_from_lines
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .analysis import compute_weights, measure_redshift_cross_correlation
from .extraction import (
    append_summary_results_long,
    append_summary_results_short,
    save_source_results_txt,
    save_spectrum,
)
from .merging import merge_spectra
from .processing import detrend_spectrum, offset_arm_correction


_WORKER_CONTEXT = None






def line_type(source_type,   g, r, z, active_lines, passive_lines):
    """Select an emission/absorption line list from morphology and colors."""

    # ========= COLOR GUESS (optional, depends on the structure of your file) ============

    g_r = g - r
    r_z = r - z

    # Color criteria for passive galaxy
    # g-r > 0.6 ET r-z > 0.4 → rouge, probably passive
    color_passive = (g_r > 0.6) and (r_z > 0.4)
    type_passive  = source_type == 'DEV'

    is_passive = type_passive or color_passive

    lines_db = passive_lines if is_passive else active_lines

    print(f"Source type={source_type}  g-r={g_r:.2f}  r-z={r_z:.2f}  "
        f"→ {'PASSIVE' if is_passive else 'ACTIVE'} line list")

    return lines_db



def final_redshift_estimation(
    catalog,
    src_id,
    lines_db,
    top_peaks,
    correlation,
    weights,
    z_grid,
    z_width,
    wavelength,
    detrended_flux,
    *,
    use_prior=True,
    prior_tol=0.005,
    manual_prior_override=None,
    line_search_width=0.01,
    bad_regions=(),
    return_details=False,
):
    """Rank CCF candidates, validate them with line fits, and combine redshifts.

    By default, return the historical six-value tuple. Set ``return_details``
    to receive per-line and candidate diagnostics for saving and plotting.
    """

    if manual_prior_override is not None:
        z_prior = manual_prior_override
        print(f"Using MANUAL prior override: z = {z_prior}")
    else:
        z_prior = catalog.iloc[src_id]["z_phot_mean"]
        print(f"Using CATALOG photo-z prior: z = {z_prior}")
    # ======================================================
    # ======================================================


    # ============ SCORE CANDIDATES VIA STATISTICAL CONSISTENCY ============
    candidate_results = []

    best_idx_global = int(np.argmax(correlation))
    if best_idx_global not in top_peaks.tolist():
        top_peaks = np.append(top_peaks, best_idx_global).astype(int)

    peak_heights = correlation[top_peaks]
    if len(peak_heights) > 1:
        other_peaks = peak_heights[peak_heights != np.max(peak_heights)]
        top_peak_z_score = (np.max(peak_heights) - np.mean(other_peaks)) / (np.std(other_peaks) + 1e-10)
    else:
        top_peak_z_score = 99.0

    for idx in top_peaks:
        z_cand = z_grid[int(idx)]
        z_fit_c, z_unc_c, _, _, _ = fit_ccf_peak(z_grid, correlation, int(idx))

        z_lines_c, z_lines_err_c, line_results_c, _, _ = measure_redshift_from_lines(
            wavelength, detrended_flux, weights,
            z_fit_c, line_search_width, lines_db,
            min_lines=1, sigma_smooth_pix=(9/2.355),
            bad_regions=bad_regions,
        )

        ccf_contrast = (correlation[idx] - np.median(correlation)) / (np.std(correlation) + 1e-10)
        n_lines = sum(r.get('used', False) for r in line_results_c)
        snr_sum = sum(r['snr'] for r in line_results_c if r.get('used', False))

        if z_lines_c is not None and z_unc_c > 0 and z_lines_err_c > 0:
            pull = np.abs(z_fit_c - z_lines_c) / np.sqrt(z_unc_c**2 + z_lines_err_c**2)
            lines_match_ccf = (pull <= 2.0)
        else:
            pull = np.inf
            lines_match_ccf = False

        # Check if this specific candidate matches our prior knowledge
        matches_prior = True
        if use_prior and z_prior is not None:
            matches_prior = (np.abs(z_fit_c - z_prior) <= prior_tol)

        candidate_results.append({
            'z_ccf':           z_fit_c,
            'z_unc':           z_unc_c,
            'ccf_contrast':    ccf_contrast,
            'z_lines':         z_lines_c,
            'z_lines_err':     z_lines_err_c,
            'n_lines':         n_lines,
            'snr_sum':         snr_sum,
            'pull':            pull,
            'lines_match_ccf': lines_match_ccf,
            'matches_prior':   matches_prior,
            'line_results':    line_results_c,
        })

    candidate_results = [c for c in candidate_results if -0.005 <= c['z_ccf'] < 2.0]
    candidates_sorted = sorted(candidate_results, key=lambda c: c['ccf_contrast'], reverse=True)

    # ============ PRIOR-AWARE DECISION TREE ============
    best_candidate = None

    if not candidates_sorted:
        print("⚠️ WARNING: No valid redshift candidates passed the CCF peak finder.")
    else:
        top_candidate = candidates_sorted[0]

        # Separate candidates based on whether they respect the prior
        prior_consistent_candidates = [c for c in candidates_sorted if c['matches_prior']]
        validated_candidates = [c for c in candidates_sorted if c['lines_match_ccf']]
        validated_with_prior = [c for c in validated_candidates if c['matches_prior']]

        # --- PATHWAY 1: PRIOR IS ENABLED ---
        if use_prior and z_prior is not None:
            print(f"Information: Prior guidance active. Searching window: {z_prior:.3f} ± {prior_tol}")

            # Scenario A: We have a peak that matches the prior AND has consistent line confirmation
            if validated_with_prior:
                best_candidate = max(validated_with_prior, key=lambda c: (c['n_lines'], c['snr_sum']))
                print(f"Decision: Selected peak matching prior with consistent line confirmation (Pull={best_candidate['pull']:.2f}).")

            # Scenario B: The top global CCF peak is an unassailable standout (>4 sigma above others)
            # Even if it disagrees with the prior, the data is too strong to ignore (catastrophic prior failure)
            elif top_peak_z_score >= 4.0:
                best_candidate = top_candidate
                print(f"Decision: Top CCF peak completely overrides the prior! Massive global outlier (Z-Score={top_peak_z_score:.2f}σ).")

            # Scenario C: No lines found, but we have peaks inside our prior window. Take the strongest one.
            elif prior_consistent_candidates:
                best_candidate = prior_consistent_candidates[0]
                print("Decision: No matching lines found; selected the strongest CCF peak inside the prior window.")

            # Scenario D: Absolute fallback. Nothing matches the prior window, and no clean lines anywhere else.
            else:
                best_candidate = top_candidate
                print("Decision: Prior window is completely empty of features. Falling back to global highest CCF peak.")

        # --- PATHWAY 2: BLIND BLIND SEARCH (PRIOR DISABLED) ---
        else:
            if top_peak_z_score >= 4.0:
                best_candidate = top_candidate
                print(f"Decision: Blind search selected dominant global outlier peak (Z-Score={top_peak_z_score:.2f}σ).")
            elif validated_candidates:
                best_candidate = max(validated_candidates, key=lambda c: (c['n_lines'], c['snr_sum']))
                print(f"Decision: Blind search selected peak verified by consistent lines (Pull={best_candidate['pull']:.2f}).")
            else:
                best_candidate = top_candidate
                print("Decision: Blind search found no line consistency; falling back to highest global CCF peak.")

    # ============  Guard the extraction block ============
    if best_candidate is not None:
        # Safe to extract because we found a candidate
        z_fit        = best_candidate.get('z_ccf', None)
        z_unc        = best_candidate.get('z_unc', None)
        z_lines      = best_candidate.get('z_lines', None)
        z_lines_err  = best_candidate.get('z_lines_err', None)
        # Extract the line results dictionary for the winning peak
        line_results = best_candidate.get('line_results', [])
    else:
        # Fallback values for a failed spectrum so your pipeline can keep moving
        print("⚠️ Skipping parameter extraction: No valid candidate exists for this source.")
        z_fit        = None
        z_unc        = None
        z_lines      = None
        z_lines_err  = None
        line_results = [] # Fallback empty list so loop lines down below don't crash

    print("\nAll candidates:")
    for c in candidate_results:
        marker = ' <-- selected' if c is best_candidate else ''
        print(f"  z={c['z_ccf']:.5f}  contrast={c['ccf_contrast']:.1f}σ  "
            f"Nlines={c['n_lines']}  SNR={c['snr_sum']:.1f}  "
            f"agree={c['lines_match_ccf']}{marker}") # <-- Fixed key name here

    # ============ FINAL REDSHIFT ============
    n_used = sum(r.get('used', False) for r in line_results)

    if z_lines is not None and n_used >= 2 and z_unc is not None:
        w_lines     = 1.0 / (z_lines_err**2 + 1e-10)
        w_ccf       = 1.0 / (z_unc**2 + 1e-10)
        z_final     = (w_lines * z_lines + w_ccf * z_fit) / (w_lines + w_ccf)
        z_final_err = np.sqrt(1.0 / (w_lines + w_ccf))
        method_used = 'ccf+lines'
    elif z_lines is not None and n_used >= 2:
        z_final, z_final_err, method_used = z_lines, z_lines_err, 'lines'
    else:
        z_final     = z_fit
        z_final_err = z_unc if z_unc else 0.005
        method_used = 'ccf'


    z_fit       = z_fit if z_fit is not None else float('nan')
    z_unc       = z_unc if z_unc is not None else float('nan')
    z_lines     = z_lines if z_lines is not None else float('nan')
    z_lines_err = z_lines_err if z_lines_err is not None else float('nan')
    z_final     = z_final if z_final is not None else float('nan')
    z_final_err = z_final_err if z_final_err is not None else float('nan')

    print(f'method ={method_used}')

    if return_details:
        return {
            'z_ccf': z_fit,
            'z_ccf_err': z_unc,
            'z_lines': z_lines,
            'z_lines_err': z_lines_err,
            'z_final': z_final,
            'z_final_err': z_final_err,
            'method': method_used,
            'line_results': line_results,
            'candidates': candidate_results,
        }

    return z_fit, z_unc, z_lines, z_lines_err, z_final, z_final_err


def _process_source(source_idx, context):
    """Run merge, detrending, CCF, line validation, and outputs for one catalog row.

    ``source_idx`` is the positional row index in the full catalog. ``context``
    contains extracted spectra, wavelength grids, analysis settings, templates,
    line lists, and output paths.
    """
    catalog = context['catalog']
    row = catalog.iloc[source_idx]
    output_dirs = context['output_dirs']

    spectrum_index = context.get('spectrum_index_by_source', {}).get(source_idx, source_idx)
    flux_blue, flux_red = offset_arm_correction(
        spectrum_index, context['blue_spectra'], context['red_spectra']
    )
    wavelength, flux, scale = merge_spectra(
        context['wavelength_blue'], flux_blue,
        context['wavelength_red'], flux_red,
    )

    valid = np.isfinite(flux)
    if not valid.any() or np.all(flux[valid] == 0):
        return {'src_id': source_idx, 'status': 'skipped', 'reason': 'empty spectrum'}
    if np.count_nonzero(~valid) > 0.5 * len(flux):
        return {
            'src_id': source_idx,
            'status': 'skipped',
            'reason': 'more than half the flux is invalid',
        }

    flux_detrended, continuum = detrend_spectrum(
        wavelength,
        flux,
        sigma_hp=context['sigma_hp'],
        bad_regions=context['bad_regions'],
        outlier_sigma=context['outlier_sigma'],
    )
    weights = compute_weights(wavelength, flux_detrended, context['bad_regions'])

    z_phot = row.get('z_phot_mean', np.nan)
    z_guess = float(z_phot) if np.isfinite(z_phot) else 0.0
    if context['manual_prior_override'] is not None:
        z_guess = float(context['manual_prior_override'])

    _, _, z_grid, correlation, top_peaks = measure_redshift_cross_correlation(
        wavelength,
        flux_detrended,
        context['template_wave'],
        context['template_flux'],
        redshift_guess=z_guess,
        z_width=context['z_width'],
        n_z=context['n_z'],
        weights=weights,
        extra_zs=[z_guess],
    )

    lines_db = line_type(
        row['type'],
        row['dered_mag_g'],
        row['dered_mag_r'],
        row['dered_mag_z'],
        context['active_lines'],
        context['passive_lines'],
    )
    redshift = final_redshift_estimation(
        catalog,
        source_idx,
        lines_db,
        top_peaks,
        correlation,
        weights,
        z_grid,
        context['z_width'],
        wavelength,
        flux_detrended,
        use_prior=context['use_prior'],
        prior_tol=context['prior_tol'],
        manual_prior_override=context['manual_prior_override'],
        line_search_width=context['line_search_width'],
        bad_regions=context['bad_regions'],
        return_details=True,
    )

    if context.get('redshift_plots', False):
        from astropy.convolution import Gaussian1DKernel, convolve

        from .redshift_visualisation import (
            plot_redshift_ccf,
            plot_redshift_line_fits,
            plot_redshift_spectrum,
        )

        plot_dir = Path(output_dirs['plots']) / 'redshift_plots_v2'
        flux_detrended_convolved = convolve(
            flux_detrended, Gaussian1DKernel(9 / 2.355)
        )
        plot_redshift_spectrum(
            source_id=source_idx,
            catalog_row=row,
            wavelength=wavelength,
            merged_flux=flux,
            blue_wavelength=context['wavelength_blue'],
            blue_flux=flux_blue,
            red_wavelength=context['wavelength_red'],
            red_flux=flux_red,
            detrended_flux=flux_detrended,
            detrended_convolved=flux_detrended_convolved,
            continuum=continuum,
            weights=weights,
            template_wavelength=context['template_wave'],
            template_flux=context['template_display'],
            redshift=redshift['z_final'],
            lines_db=lines_db,
            output_path=plot_dir / f'source_{source_idx}_spectra.png',
            desi_dir=context['desi_dir'],
        )
        plot_redshift_ccf(
            source_id=source_idx,
            z_grid=z_grid,
            correlation=correlation,
            redshift=redshift['z_ccf'],
            photo_z=z_phot,
            output_path=plot_dir / f'source_{source_idx}_ccf.png',
        )
        plot_redshift_line_fits(
            source_id=source_idx,
            line_results=redshift['line_results'],
            redshift=redshift['z_ccf'],
            output_path=plot_dir / f'source_{source_idx}_line_fits.png',
        )

    header = (
        f"WEAVE obj={source_idx} "
        f"ra={row['ra']:.5f} dec={row['dec']:.5f} "
        f"rmag={row['dered_mag_r']:.2f} photoz={z_phot:.3f} "
        f"scale={scale:.4f}"
    )
    save_spectrum(
        np.column_stack([wavelength, flux]),
        Path(output_dirs['merged']) / f'spectra_source_{source_idx}.dat',
        header,
    )
    save_spectrum(
        np.column_stack([wavelength, flux_detrended]),
        Path(output_dirs['detrended']) / f'spectra_detrended_source_{source_idx}.dat',
        header,
    )
    save_spectrum(
        np.column_stack([wavelength, continuum]),
        Path(output_dirs['continuum']) / f'continuum_source_{source_idx}.dat',
        f'WEAVE obj={source_idx} continuum',
    )
    save_source_results_txt(
        src_id=source_idx,
        z_ccf=redshift['z_ccf'],
        z_ccf_err=redshift['z_ccf_err'],
        z_lines=redshift['z_lines'],
        z_lines_err=redshift['z_lines_err'],
        z_final=redshift['z_final'],
        z_final_err=redshift['z_final_err'],
        method_used=redshift['method'],
        line_results=redshift['line_results'],
        output_dir=output_dirs['redshift'],
    )

    return {
        'src_id': source_idx,
        'status': 'ok',
        'r_mag': row['dered_mag_r'],
        'z_phot': z_phot,
        **{key: redshift[key] for key in (
            'z_ccf', 'z_ccf_err', 'z_lines', 'z_lines_err',
            'z_final', 'z_final_err', 'method',
        )},
    }


def _initialize_source_worker(context):
    """Install read-only shared worker inputs once per process."""
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def _process_source_worker(source_idx):
    """Process one source and convert failures into per-source status records."""
    try:
        return _process_source(source_idx, _WORKER_CONTEXT)
    except Exception as exc:
        return {
            'src_id': source_idx,
            'status': 'failed',
            'reason': f'{type(exc).__name__}: {exc}',
        }


def run_sources(source_indices, context, workers=1):
    """Process selected catalog rows and update summaries in one parent process.

    ``workers=1`` runs sequentially. Larger values use a process pool for the
    independent source analyses. Results are returned in input order.
    """
    source_indices = list(source_indices)
    if not source_indices:
        return []
    if workers < 1:
        raise ValueError('workers must be at least 1')

    if workers == 1:
        _initialize_source_worker(context)
        results = [_process_source_worker(source_idx) for source_idx in source_indices]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(source_indices)),
            initializer=_initialize_source_worker,
            initargs=(context,),
        ) as executor:
            results = list(executor.map(_process_source_worker, source_indices))

    for result in results:
        if result['status'] != 'ok':
            print(f"Source {result['src_id']} {result['status']}: {result['reason']}")
            continue

        append_summary_results_long(
            src_id=result['src_id'],
            r_mag=result['r_mag'],
            z_phot=result['z_phot'],
            z_ccf=result['z_ccf'],
            z_ccf_err=result['z_ccf_err'],
            z_lines=result['z_lines'],
            z_lines_err=result['z_lines_err'],
            z_final=result['z_final'],
            z_final_err=result['z_final_err'],
            method_used=result['method'],
            summary_file=context['output_dirs']['summary_long'],
        )
        append_summary_results_short(
            src_id=result['src_id'],
            r_mag=result['r_mag'],
            z_phot=result['z_phot'],
            z_final=result['z_final'],
            z_final_err=result['z_final_err'],
            method_used=result['method'],
            summary_file=context['output_dirs']['summary_short'],
        )

    return results
