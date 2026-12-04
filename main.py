#tab = ascii.read('ls_photoz_sources_rad100as.csv')

from utils import *
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io import fits
from pathlib import Path

import os
import numpy as np
import matplotlib.pyplot as plt



pathstack = os.path.join('WEAVE_stacks/')
os.makedirs(pathstack, exist_ok=True)
plotpath = os.path.join('WEAVE_plots/')
os.makedirs(plotpath, exist_ok=True)
extractpath = os.path.join('WEAVE_extractions/')
os.makedirs(extractpath, exist_ok=True)
spdet = os.path.join(extractpath, 'spdet/')
os.makedirs(extractpath+'spdet/', exist_ok=True)
conts = os.path.join(extractpath, 'conts/')
os.makedirs(extractpath+'conts/', exist_ok=True)
mer = os.path.join(extractpath, 'mer/')
os.makedirs(extractpath+'mer/', exist_ok=True)

# ============ SPECTRAL LINES ============
GALAXY_SPECTRAL_LINES = {
    "emission_lines": [
        {"name": "Hα",     "wavelength": 6563},
        {"name": "Hβ",     "wavelength": 4861},
        {"name": "[O II]", "wavelength": 3727},
        {"name": "[O III]","wavelength": 5007},
        {"name": "[N II]", "wavelength": 6584},
        {"name": "[S II]", "wavelength": 6716},
        {"name": "[S II]", "wavelength": 6731},
        {"name": "Lyα",    "wavelength": 1216},
    ],
    "absorption_lines": [
        {"name": "Ca II K","wavelength": 3934},
        {"name": "Ca II H","wavelength": 3969},
        {"name": "G-band", "wavelength": 4304},
        {"name": "Mg b",   "wavelength": 5175},
        {"name": "Na D",   "wavelength": 5892},
        {"name": "Hδ",     "wavelength": 4102},
    ]
}


GALAXY_SPECTRAL_LINES_PASSIVE = {
    "emission_lines": [
        {"name": "[O II]", "wavelength": 3727},
        {"name": "[O III]","wavelength": 5007},
        {"name": "[N II]", "wavelength": 6584},
        {"name": "[S II]", "wavelength": 6716},
        {"name": "[S II]", "wavelength": 6731},
        {"name": "Lyα",    "wavelength": 1216},
    ],
    "absorption_lines": [
        {"name": "Ca II K","wavelength": 3934},
        {"name": "Ca II H","wavelength": 3969},
        {"name": "G-band", "wavelength": 4304},
        {"name": "Mg b",   "wavelength": 5175},
        {"name": "Na D",   "wavelength": 5892},
        {"name": "Hδ",     "wavelength": 4102},
        {"name": "Hα",     "wavelength": 6563},
        {"name": "Hβ",     "wavelength": 4861},
    ]
}

# We get the coordinates of the center image to target the objects from the supercube
center_position = SkyCoord(109.1437778,38.3519358, unit='deg',frame='icrs') #center 

# #size = u.Quantity((40., 40.), u.arcsec)
size = u.Quantity((80., 80.), u.arcsec) # Image window size
position = center_position # Image center
aprad_as = 1.5 # Aperture size


# Images, WCS, sensibility functions and headers are retrieved from the cubes
im_blue, wcs_blue, sensfunc_blue, header_blue  = load_fits_cube('supercubefits/supercube_3120820.fit')
im_red, wcs_red, sensfunc_red, header_red   = load_fits_cube('supercubefits/supercube_3120819.fit')

# Loading all targets
catalog = load_catalog('ls_photoz_sources_rad100as.csv')

# Wavelegth calibration according to the fits files 
wl_blue = compute_wavelength_array(header_blue)
wl_red = compute_wavelength_array(header_red)

# Aperture size conversion in pixels 
aprad_px_blue = compute_aperture_radius_px(aprad_as, wcs_blue)
aprad_px_red = compute_aperture_radius_px(aprad_as, wcs_red)

# np.save('supercubefits/supercube_npy/supercube_blue.npy', fits.getdata('supercubefits/supercube_3120820.fit'))
# np.save('supercubefits/supercube_npy/supercube_red.npy', fits.getdata('supercubefits/supercube_3120819.fit'))

# im, sensfunc, position, size, wcs, catalog, aprad_px, wavelength_indices=None)

# Retrieval of stacks, cutouts and spectra
stack_blue, cutout_wcs_blue, blue_spectra = process_cube('supercubefits/supercube_npy/supercube_blue.npy', sensfunc_blue, position, size, wcs_blue, catalog, aprad_px_blue, source_indices=None, wavelength_indices=(0, len(wl_blue)))
stack_red, cutout_wcs_red, red_spectra = process_cube('supercubefits/supercube_npy/supercube_red.npy', sensfunc_red, position, size, wcs_red, catalog, aprad_px_red, source_indices=None, wavelength_indices=(0, len(wl_red)))


# save stacks as fits files with WCS info in header for display in ds9, etc.
newheader = cutout_wcs_blue.to_header()
newhdu = fits.PrimaryHDU(stack_blue, header=newheader)
newhdu.writeto(pathstack +'WEAVE_stack_blue.fits', overwrite=True)

newheader = cutout_wcs_red.to_header()
newhdu = fits.PrimaryHDU(stack_red, header=newheader)
newhdu.writeto(pathstack +'WEAVE_stack_red.fits', overwrite=True)

# Image plot
plot_stacks(stack_blue, stack_red, cutout_wcs_blue, cutout_wcs_red, catalog, aprad_px_blue,
            output_path=plotpath +'WEAVE_blue_red_stacks.pdf')


# Spectra plots (not normalized nor detrended)
plot_spectra(wl_blue, blue_spectra, wl_red, red_spectra, catalog,
             source_indices=[75,77], output_dir=extractpath)



# flux_b = blue_spectra[:, source_idx].copy().astype(float)
# flux_r = red_spectra[:, source_idx].copy().astype(float)



# # Get robust centroids
# center_b = mad_scale(flux_b)[1]  # MAD-scaled median
# center_r = mad_scale(flux_r)[1]  # MAD-scaled median
# flux_offset = center_r - center_b



# flux_b += flux_offset


# wl_m, flux_m, scale = merge_spectra(
#     wl_blue, flux_b, wl_red, flux_r
# )

#////////////////
# # 3. High-pass filter
# flux_interp = flux_m.copy()
    
#         # Fill NaNs
# flux_interp = fill_nans(flux_interp)


# # Mask static bad regions before continuum estimation
# for wl_min, wl_max in STATIC_BAD_REGIONS:
#     bad = (wl_m >= wl_min) & (wl_m <= wl_max)
#     flux_interp[bad] = np.nanmedian(flux_interp)


# sigma_hp   = 200
# continuum_fit  = gaussian_filter1d(flux_interp, sigma=sigma_hp) 
# median_itp, std_itp = np.median(flux_interp), np.std(flux_interp)

# # for ccf and line detection, use same detrending but keep original resolution
# flux_d = np.linspace(0, 1, len(flux_interp))
# for i in range (len(flux_interp)):
#     if np.abs((flux_interp[i]/continuum_fit[i]) - 1) > 3*(std_itp + 1) :
#       
#         flux_d[i] = 1.0  # replace outliers with continuum level
#     else:
#         
#         flux_d[i]=  flux_interp[i]/ continuum_fit[i]
#////////////////

#apply the function above to the blue and red arm for plotting purposes 

# row = catalog.iloc[src_id]
# header = (
#     f'WEAVE obj={src_id} '
#     f'ra={row["ra"]:.5f} dec={row["dec"]:.5f} '
#     f'rmag={row["dered_mag_r"]:.2f} photoz={z_rough:.3f} '
#     f'scale={scale:.4f}'
# )

# save_spectrum(
#     np.column_stack([wl, fl]),
#     Path(mer) / f"spectra_source_{src_id}.dat",
#     header,
# )
# save_spectrum(
#     np.column_stack([wl, fl_d]),
#     Path(spdet) / f"spectra_detrended_source_{src_id}.dat",
#     header,
# )
# save_spectrum(
#     np.column_stack([wl, cont]),
#     Path(conts) / f"continuum_source_{src_id}.dat",
#     f"WEAVE obj={src_id} continuum",
# )

# ##################
# data = np.loadtxt(f'{mer}spectra_source_{src_id}.dat', comments='#')
# data_d = np.loadtxt(f'{spdet}spectra_detrended_source_{src_id}.dat', comments='#')
# data_c = np.loadtxt(f'{conts}continuum_source_{src_id}.dat', comments='#')
# wl_out, flux_out = data[:,0], data[:,1]
# cont_out = data_c[:,1] 

# wl_out_d, flux_out_d = data_d[:,0], data_d[:,1]

# plot_merged_simple(wl_out, flux_out,   catalog, source_idx=src_id, output_dir=plotpath+'merged_plots/merged/')
# plot_merged_simple(wl_out_d, flux_out_d,   catalog, source_idx=src_id, output_dir=plotpath+'merged_plots/detrended/')
# plot_merged_simple(wl_out, cont_out,   catalog, source_idx=src_id, output_dir=plotpath+'merged_plots/continuums/')
# #######################








# # ============ CCF ============
# max_peak_z, highest_idx, z_grid, correlation, top_peaks = \
#     measure_redshift_cross_correlation(
#         wl, flux_detrended, template_wave, template_flux_detrended,
#         redshift_guess=z_guess, z_width=z_width, n_z=500,
#         weights=weights, extra_zs=[z_guess]
#     )


#//////////////////////// to check 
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
#     flux=flux_conv,
#     spectral_lines=GALAXY_SPECTRAL_LINES,
#     z_guess=0.375,  # True redshift if known, otherwise use best_z
#     cc_redshift=best_z,  # Cross-correlation result
#     src_id=src_id,
#     min_snr=2.0,
#     max_reduced_chi2=3.0
# )

# Access the best line information if needed
# if best_line_result:
#     print(f"\nBest line: {best_line_result['line_name']}")
#     print(f"Best redshift: {best_line_result['z']:.6f} ± {best_line_result['z_err']:.6f}")