#tab = ascii.read('ls_photoz_sources_rad100as.csv')

import argparse
from pathlib import Path
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits

from utils.io import load_catalog, load_fits_cube, load_template
from utils.pipeline import run_sources
from utils.processing import (
    compute_aperture_radius_px,
    compute_wavelength_array,
    process_cube,
)
from utils.visualisation import plot_spectra, plot_stacks


GALAXY_SPECTRAL_LINES = {
    "emission_lines": [
        {"name": "Hα", "wavelength": 6563},
        {"name": "Hβ", "wavelength": 4861},
        {"name": "[O II]", "wavelength": 3727},
        {"name": "[O III]", "wavelength": 5007},
        {"name": "[N II]", "wavelength": 6584},
        {"name": "[S II]", "wavelength": 6716},
        {"name": "[S II]", "wavelength": 6731},
        {"name": "Lyα", "wavelength": 1216},
    ],
    "absorption_lines": [
        {"name": "Ca II K", "wavelength": 3934},
        {"name": "Ca II H", "wavelength": 3969},
        {"name": "G-band", "wavelength": 4304},
        {"name": "Mg b", "wavelength": 5175},
        {"name": "Na D", "wavelength": 5892},
        {"name": "Hδ", "wavelength": 4102},
    ],
}

GALAXY_SPECTRAL_LINES_PASSIVE = {
    "emission_lines": [
        {"name": "[O II]", "wavelength": 3727},
        {"name": "[O III]", "wavelength": 5007},
        {"name": "[N II]", "wavelength": 6584},
        {"name": "[S II]", "wavelength": 6716},
        {"name": "[S II]", "wavelength": 6731},
        {"name": "Lyα", "wavelength": 1216},
    ],
    "absorption_lines": [
        {"name": "Ca II K", "wavelength": 3934},
        {"name": "Ca II H", "wavelength": 3969},
        {"name": "G-band", "wavelength": 4304},
        {"name": "Mg b", "wavelength": 5175},
        {"name": "Na D", "wavelength": 5892},
        {"name": "Hδ", "wavelength": 4102},
        {"name": "Hα", "wavelength": 6563},
        {"name": "Hβ", "wavelength": 4861},
    ],
}

STATIC_BAD_REGIONS = [
    (5800, 6000),
    (5480, 5570),
    (7585, 7700),
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract WEAVE spectra and estimate redshifts.")
    parser.add_argument(
        "--sources",
        nargs="+",
        type=int,
        metavar="ID",
        help="Catalog row indices to process. Omit to process the full catalog.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of source-processing processes (default: 1).",
    )
    parser.add_argument(
        "--z-width",
        type=float,
        default=0.2,
        help="Half-width of the CCF redshift search around the catalog photo-z.",
    )
    parser.add_argument(
        "--prior",
        type=float,
        default=None,
        help="Manual redshift prior. Only valid when processing one source.",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Write the stack plot and plots for explicitly selected sources.",
    )
    parser.add_argument(
        "--redshift-plots",
        action="store_true",
        help="Write the merged-spectrum, CCF, and line-fit diagnostics for each source.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    project_dir = Path(__file__).resolve().parent
    cube_dir = project_dir / "supercubefits"
    extraction_dir = project_dir / "WEAVE_extractions"
    stack_dir = project_dir / "WEAVE_stacks"
    plot_dir = project_dir / "WEAVE_plots"
    results_dir = project_dir / "WEAVE_redshift_results"
    for directory in (extraction_dir, stack_dir, plot_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    center = SkyCoord(109.1437778, 38.3519358, unit="deg", frame="icrs")
    cutout_size = u.Quantity((80.0, 80.0), u.arcsec)
    aperture_radius_arcsec = 1.5

    _, wcs_blue, sensfunc_blue, header_blue = load_fits_cube(
        cube_dir / "supercube_3120820.fit"
    )
    _, wcs_red, sensfunc_red, header_red = load_fits_cube(
        cube_dir / "supercube_3120819.fit"
    )
    catalog = load_catalog(project_dir / "ls_photoz_sources_rad100as.csv")

    source_indices = list(dict.fromkeys(args.sources or range(len(catalog))))
    invalid_sources = [idx for idx in source_indices if idx < 0 or idx >= len(catalog)]
    if invalid_sources:
        raise ValueError(f"Source indices outside catalog bounds: {invalid_sources}")
    if args.prior is not None and len(source_indices) != 1:
        raise ValueError("--prior can only be used when selecting exactly one source")

    wavelength_blue = compute_wavelength_array(header_blue)
    wavelength_red = compute_wavelength_array(header_red)
    aperture_blue = compute_aperture_radius_px(aperture_radius_arcsec, wcs_blue)
    aperture_red = compute_aperture_radius_px(aperture_radius_arcsec, wcs_red)

    extracted_source_indices = None if args.sources is None or args.plots else source_indices
    process_source_indices = (
        None
        if extracted_source_indices is None
        else np.asarray(extracted_source_indices, dtype=int)
    )
    stack_blue, cutout_wcs_blue, spectra_blue = process_cube(
        cube_dir / "supercube_npy/supercube_blue.npy",
        sensfunc_blue,
        center,
        cutout_size,
        wcs_blue,
        catalog,
        aperture_blue,
        source_indices=process_source_indices,
        wavelength_indices=(0, len(wavelength_blue)),
    )
    stack_red, cutout_wcs_red, spectra_red = process_cube(
        cube_dir / "supercube_npy/supercube_red.npy",
        sensfunc_red,
        center,
        cutout_size,
        wcs_red,
        catalog,
        aperture_red,
        source_indices=process_source_indices,
        wavelength_indices=(0, len(wavelength_red)),
    )

    fits.PrimaryHDU(stack_blue, header=cutout_wcs_blue.to_header()).writeto(
        stack_dir / "WEAVE_stack_blue.fits", overwrite=True
    )
    fits.PrimaryHDU(stack_red, header=cutout_wcs_red.to_header()).writeto(
        stack_dir / "WEAVE_stack_red.fits", overwrite=True
    )

    if args.plots:
        plot_stacks(
            stack_blue,
            stack_red,
            cutout_wcs_blue,
            cutout_wcs_red,
            catalog,
            aperture_blue,
            output_path=plot_dir / "WEAVE_blue_red_stacks.pdf",
        )
        if args.sources:
            plot_spectra(
                wavelength_blue,
                spectra_blue,
                wavelength_red,
                spectra_red,
                catalog,
                source_indices=args.sources,
                output_dir=extraction_dir,
            )

    template_wave, template_flux, template_display = load_template(
        project_dir / "eMILES/Ekb1.30Zm0.96T08.0000_iTp0.00_baseFe.fits"
    )
    context = {
        "blue_spectra": spectra_blue,
        "red_spectra": spectra_red,
        "wavelength_blue": wavelength_blue,
        "wavelength_red": wavelength_red,
        "catalog": catalog,
        "spectrum_index_by_source": (
            {idx: idx for idx in range(len(catalog))}
            if extracted_source_indices is None
            else {source_idx: column for column, source_idx in enumerate(extracted_source_indices)}
        ),
        "template_wave": template_wave,
        "template_flux": template_flux,
        "template_display": template_display,
        "active_lines": GALAXY_SPECTRAL_LINES,
        "passive_lines": GALAXY_SPECTRAL_LINES_PASSIVE,
        "bad_regions": STATIC_BAD_REGIONS,
        "sigma_hp": 200,
        "outlier_sigma": 3,
        "z_width": args.z_width,
        "line_search_width": 0.01,
        "n_z": 500,
        "use_prior": True,
        "prior_tol": 0.005,
        "manual_prior_override": args.prior,
        "redshift_plots": args.redshift_plots,
        "desi_dir": extraction_dir,
        "output_dirs": {
            "merged": extraction_dir / "mer",
            "detrended": extraction_dir / "spdet",
            "continuum": extraction_dir / "conts",
            "redshift": results_dir,
            "plots": plot_dir,
            "summary_long": results_dir / "all_redshifts_summary.csv",
            "summary_short": results_dir / "all_redshifts_summary_v2.csv",
        },
    }
    results = run_sources(source_indices, context, workers=args.workers)

    completed = sum(result["status"] == "ok" for result in results)
    print(f"Processed {completed}/{len(source_indices)} sources successfully.")
    return results


if __name__ == "__main__":
    main()
# from multiprocessing import Pool
# import numpy as np
# from functools import partial

# def process_source(args):
#     """Traite une seule source"""
#     i, wl_blue, blue_spectra_norm, wl_red, red_spectra_norm, catalog, spdet, conts, plotpath = args
    
#     wl_m1, flux_m1, scale1 = merge_spectra(
#         wl_blue, blue_spectra_norm[:, i],
#         wl_red, red_spectra_norm[:, i]
#     )
    
#     # Check if spectrum is valid
#     if np.all(~np.isfinite(flux_m1)) or np.all(flux_m1 == 0):
#         print(f"Skipping source {i}: bad spectrum (all NaN or zeros)")
#         return None
    
#     if np.sum(~np.isfinite(flux_m1)) > len(flux_m1) * 0.5:
#         print(f"Skipping source {i}: too many NaNs")
#         return None
    
#     # Detrend
#     try:
#         flux_detrended, continuum_fit, mask = detrend_spectrum(
#             wl_m1, flux_m1, method='iterative', degree=2, return_continuum=True
#         )
        
#         # Sauvegarder
#         output_file = f'{spdet}spectra_detrended_source_{i}.dat'
#         save_detrended_to_dat(wl_m1, flux_detrended, output_file, source_ids=[i])
        
#         continuum_file = f'{conts}continuum_source_{i}.dat'
#         save_detrended_to_dat(wl_m1, continuum_fit, continuum_file, source_ids=[i])
        
#         # Plot
#         plot_merged_simple(wl_m1, flux_detrended, catalog, source_idx=i, 
#                           output_dir=plotpath+'merged_plots/')
        
#     except ValueError as e:
#         print(f"Skipping source {i}: detrending failed - {e}")
#         return None
    
#             # Analyze spectral lines
#     results_df = analyze_all_spectral_lines(wl_m1, flux_detrended, GALAXY_SPECTRAL_LINES, 
#                                             z_guess=0.375, min_snr=2.0, max_reduced_chi2=3.0)
    
#     if results_df is not None and not results_df.empty:
#         best_line, best_line_by_snr, weighted_mean, weighted_std = get_best_line_statistics(results_df)
#         create_analysis_plots(results_df, best_line, 0.373, wl_m1, flux_detrended, i)
#         print_final_recommendation(best_line, best_line_by_snr, weighted_mean, weighted_std, 
#                                     0.373, len(results_df))
#         return {'source': i, 'success': True, 'results': results_df}
#     else:
#         print(f"Source {i}: No reliable spectral lines found")
#         return {'source': i, 'success': False}

# # Utilisation
# if __name__ == '__main__':
#     # Nombre de processus (ajuster selon votre CPU)
#     n_processes = 4  # ou multiprocessing.cpu_count()
    
#     # Préparer les arguments pour chaque source
#     args_list = [(i, wl_blue, blue_spectra_norm, wl_red, red_spectra_norm, 
#                   catalog, spdet, conts, plotpath) 
#                  for i in range(catalog.shape[0])]
    
#     # Pool de processus
#     with Pool(processes=n_processes) as pool:
#         results = pool.map(process_source, args_list)




# # Call the main function
# best_line_result = run_line_analysis(
#     wavelength=wl,