#tab = ascii.read('ls_photoz_sources_rad100as.csv')

from utils import *

##FOR IFU CUBE
#g1_position = SkyCoord(109.1433701,38.3519160, unit='deg',frame='icrs') #re-fitted from IFU

#g1_position = SkyCoord(109.1505085214042,38.3569444106948,unit='deg',frame='icrs') #the other galaxy from desi
#bkg_position = SkyCoord(109.1385592,38.3576560, unit='deg',frame='icrs')

center_position = SkyCoord(109.1437778,38.3519358, unit='deg',frame='icrs') #center 

#size = u.Quantity((40., 40.), u.arcsec)
size = u.Quantity((80., 80.), u.arcsec)
position = center_position

aprad_as = 1.5