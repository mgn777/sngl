#tab = ascii.read('ls_photoz_sources_rad100as.csv')

from utils import *
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io import fits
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




center_position = SkyCoord(109.1437778,38.3519358, unit='deg',frame='icrs') #center 

# #size = u.Quantity((40., 40.), u.arcsec)
size = u.Quantity((80., 80.), u.arcsec)
position = center_position
aprad_as = 1.5



im_blue, wcs_blue, sensfunc_blue, header_blue  = load_fits_cube('supercubefits/supercube_3120820.fit')
im_red, wcs_red, sensfunc_red, header_red   = load_fits_cube('supercubefits/supercube_3120819.fit')

catalog = load_catalog('ls_photoz_sources_rad100as.csv')


wl_blue = compute_wavelength_array(header_blue)
wl_red = compute_wavelength_array(header_red)

aprad_px_blue = compute_aperture_radius_px(aprad_as, wcs_blue)
aprad_px_red = compute_aperture_radius_px(aprad_as, wcs_red)

# np.save('supercubefits/supercube_npy/supercube_blue.npy', fits.getdata('supercubefits/supercube_3120820.fit'))
# np.save('supercubefits/supercube_npy/supercube_red.npy', fits.getdata('supercubefits/supercube_3120819.fit'))

# im, sensfunc, position, size, wcs, catalog, aprad_px, wavelength_indices=None)
stack_blue, cutout_wcs_blue, blue_spectra = process_cube('supercubefits/supercube_npy/supercube_blue.npy', sensfunc_blue, position, size, wcs_blue, catalog, aprad_px_blue, source_indices=None, wavelength_indices=(0, len(wl_blue)))
stack_red, cutout_wcs_red, red_spectra = process_cube('supercubefits/supercube_npy/supercube_red.npy', sensfunc_red, position, size, wcs_red, catalog, aprad_px_red, source_indices=None, wavelength_indices=(0, len(wl_red)))


# save stacks as fits files with WCS info in header for display in ds9, etc.
newheader = cutout_wcs_blue.to_header()
newhdu = fits.PrimaryHDU(stack_blue, header=newheader)
newhdu.writeto(pathstack +'WEAVE_stack_blue.fits', overwrite=True)

newheader = cutout_wcs_red.to_header()
newhdu = fits.PrimaryHDU(stack_red, header=newheader)
newhdu.writeto(pathstack +'WEAVE_stack_red.fits', overwrite=True)


plot_stacks(stack_blue, stack_red, cutout_wcs_blue, cutout_wcs_red, catalog, aprad_px_blue,
            output_path=plotpath +'WEAVE_blue_red_stacks.pdf')


# Sources spécifiques
plot_spectra(wl_blue, blue_spectra, wl_red, red_spectra, catalog,
             source_indices=[75,77], output_dir=extractpath)


# Normaliser les spectres
blue_spectra_norm, blue_factors = normalize_spectra_matrix(blue_spectra, method='robust')
red_spectra_norm, red_factors = normalize_spectra_matrix(red_spectra, method='robust')



# To loop over sources:
for i in range(catalog.shape[0]):
    wl_m1, flux_m1, scale1 = merge_spectra(
        wl_blue, blue_spectra_norm[:, i],
        wl_red, red_spectra_norm[:, i]
    )

    # Check if spectrum is valid BEFORE calling detrend
    if np.all(~np.isfinite(flux_m1)) or np.all(flux_m1 == 0):
        print(f"Skipping source {i}: bad spectrum (all NaN or zeros)")
        continue
    
    if np.sum(~np.isfinite(flux_m1)) > len(flux_m1) * 0.5:
        print(f"Skipping source {i}: too many NaNs")
        continue
    
    # Now it's safe to call detrend
    try:
        flux_detrended, continuum_fit, mask = detrend_spectrum(
            wl_m1, flux_m1, method='iterative', degree=2, return_continuum=True
        )
        
        # Sauvegarder avec un nom unique pour chaque source
        output_file = f'{spdet}spectra_detrended_source_{i}.dat'  # Fichier unique par source
        save_detrended_to_dat(wl_m1, flux_detrended, output_file, source_ids=[i])
        
        # 
        continuum_file = f'{conts}continuum_source_{i}.dat'
        save_detrended_to_dat(wl_m1, continuum_fit, continuum_file, source_ids=[i])
        
        #plot
        plot_merged_simple(wl_m1, flux_detrended, catalog, source_idx=i, output_dir=plotpath+'merged_plots/')
        
    except ValueError as e:
        print(f"Skipping source {i}: detrending failed - {e}")
        continue

    

