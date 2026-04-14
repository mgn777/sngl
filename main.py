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

# im, sensfunc, position, size, wcs, catalog, aprad_px, wavelength_indices=None)
stack_blue, cutout_wcs_blue, blue_spectra = process_cube(im_blue, sensfunc_blue, position, size, wcs_blue, catalog, aprad_px_blue, source_indices=[172, 173], wavelength_indices=(0, len(wl_blue)))
stack_red, cutout_wcs_red, red_spectra= process_cube(im_red, sensfunc_red, position, size, wcs_red, catalog, aprad_px_red, source_indices=[172, 173], wavelength_indices=(0, len(wl_red)))



# plot_spectra(wl_blue, extract_spectra_blue[:, 0], wl_red, extract_spectra_red[:, 0], catalog.iloc[0], catalog['z_phot_mean'][0], output_path='spectra_source_0.pdf')
# plot_spectra(wl_blue, extract_spectra_blue[:, 1], wl_red, extract_spectra_red[:, 1], catalog.iloc[1], catalog['z_phot_mean'][1], output_path='spectra_source_1.pdf')

# save stacks as fits files with WCS info in header for display in ds9, etc.
newheader = cutout_wcs_blue.to_header()
newhdu = fits.PrimaryHDU(stack_blue, header=newheader)
newhdu.writeto(pathstack +'WEAVE_stack_blue.fits', overwrite=True)

newheader = cutout_wcs_red.to_header()
newhdu = fits.PrimaryHDU(stack_red, header=newheader)
newhdu.writeto(pathstack +'WEAVE_stack_red.fits', overwrite=True)

# Seulement les sources avec r_mag < 23
plot_stacks(stack_blue, stack_red, cutout_wcs_blue, cutout_wcs_red, catalog, aprad_px_blue,
            output_path=plotpath +'WEAVE_blue_red_stacks.pdf', mag_limit=23)


# Sources spécifiques
plot_spectra(wl_blue, blue_spectra, wl_red, red_spectra, catalog,
             source_indices=[172, 173], output_dir=extractpath)

# merged_spectra = []
# for i in range(blue_spectra.shape[1]):  # i = 0, 1 for sources 172, 173
#     wl_m, flux_m, scale = merge_spectra(
#         wl_blue, blue_spectra[:, i],
#         wl_red, red_spectra[:, i]
#     )
#     merged_spectra.append((wl_m, flux_m, scale))
#     print(f"Source {i}: scale factor = {scale:.3f}")

print(wl_blue[0], wl_blue[-1])
print(wl_red[0], wl_red[-1])


# Source 173 
wl_m1, flux_m1, scale1 = merge_spectra(
    wl_blue, blue_spectra[:, 172],
    wl_red, red_spectra[:, 172]
)

print(wl_m1[0], wl_m1[-1])



# Plot to check
plt.figure(figsize=(12,4))
plt.plot(wl_m1, flux_m1, 'r-', label='Source 173 merged')
plt.xlabel('Wavelength (Å)')
plt.ylabel('Flux')
plt.legend()
plt.savefig(plotpath +'merged_spectra_check.pdf')
plt.show()