import os
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from photutils.aperture import aperture_photometry
from photutils.aperture import CircularAperture
from photutils.aperture import CircularAnnulus
from photutils.aperture import aperture_photometry
from astropy.nddata import Cutout2D
from astropy import units as u
from astropy.table import Table


tab = ascii.read('ls_photoz_sources_rad100as.csv')


scred = 'supercubefits/supercube_3120819.fit'
pathstack = os.path.join('WEAVE_stacks/')
os.mkdir(pathstack, exist_ok=True)




# im_hdu = fits.open(filenames[k])
# ['aperture_sum']
with fits.open(scred) as hdul:
    ext=1
    im = hdul[ext].data
    
    w = WCS(hdul[ext].header)

    sensfunc = hdul[5].data
wcs = w.dropaxis(2) ## drop the 3rd axis (wavelength...)

hdr = hdul[ext].header
lam = (np.arange(hdr['NAXIS3']) + hdr['CRPIX3'] - 1) * hdr['CD3_3'] + hdr['CRVAL3']


# Make array nlam x nsources
red_spectra = np.zeros((len(lam),len(tab)))

as_per_px=3600.0*wcs.proj_plane_pixel_scales()[0].value

aprad_px= aprad_as/as_per_px

img_cutout = Cutout2D(im[0,:,:], position=position, size=size, wcs=wcs)

w,h = np.shape(img_cutout.data)
im_stack_sub = np.zeros((w,h))
im_stack = np.zeros((w,h))
fit_stack = np.zeros((w,h))


lind_min,lind_max=0,len(lam)-1
print(lind_min,lind_max)

badl=[]


for l in range(lind_min,lind_max):
    #print('l=%i / %i' %(l,len(lam)))
    img_cutout = Cutout2D(im[l,:,:], position=position, size=size, wcs=wcs)
    
    im_l = img_cutout.data*sensfunc[l]
    #im_l =  np.nan_to_num(img_cutout.data*sensfunc[l], copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    
    
    
    if l+1 not in badl:
        im_stack = im_stack + im_l
    else: 
        print('l=%i is bad...' %l )
    
    #lens_pos_px = img_cutout.wcs.world_to_pixel(g1_position)
    #bkg_pos_px = img_cutout.wcs.world_to_pixel(bkg_position)

    # for i in range(0,len(tab)):
    for i in range(172,173):
        ra,dec = tab['ra'][i],tab['dec'][i]
        pos = SkyCoord(ra,dec, unit='deg',frame='icrs')
        pos_px = img_cutout.wcs.world_to_pixel(pos)

        source_aperture = CircularAperture(pos_px, r=aprad_px)
        source_phot_table = aperture_photometry(im_l, source_aperture, method='exact')
        
        # print(source_phot_table['aperture_sum'].value)
        red_spectra[l,i] =source_phot_table['aperture_sum'][0]
    

        #Alternative bkg sub instead of annulus
        #A_f[l] = A_phot_table['aperture_sum'].value -  bkg_phot_table['aperture_sum'].value
        
lam_red = lam

print('Done')

newheader = img_cutout.wcs.to_header()
newhdu = fits.PrimaryHDU(im_stack, header=newheader)
newhdu.writeto('WEAVE_stacks/WEAVE_stack_red.fits',overwrite=True)
