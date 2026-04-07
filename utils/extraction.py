import warnings
warnings.filterwarnings("ignore")


import numpy as np
import glob
import os


def save_spectra_dat(spectra, wavelength, catalog, output_dir, channel):
    """Save extracted spectra to ASCII .dat files
    
    Creates one .dat file per source with header metadata and two columns
    (wavelength, flux). Filenames: {output_dir}/{source_id}_{channel}.dat
    
    Parameters
    ----------
    spectra : ndarray
        2D array (wavelength, source_index) with flux values
    wavelength : ndarray
        1D wavelength array
    catalog : pandas.DataFrame
        Source catalog with columns: ra, dec, dered_mag_r, z_phot_mean
    output_dir : str
        Directory to save .dat files (created if doesn't exist)
    channel : str
        Channel identifier ('blue' or 'red') for filename
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for i in range(spectra.shape[1]):
        source_id = f"source_{i:03d}"
        filename = os.path.join(output_dir, f"{source_id}_{channel}.dat")
        
        # Create header with source metadata
        header = (f"# RA: {catalog['ra'][i]:.6f} deg\n"
                  f"# Dec: {catalog['dec'][i]:.6f} deg\n"
                  f"# r_mag: {catalog['dered_mag_r'][i]:.2f}\n"
                  f"# z_phot: {catalog['z_phot_mean'][i]:.3f}\n")
        
        # Save wavelength and flux to .dat file
        data = np.column_stack((wavelength, spectra[:, i]))
        np.savetxt(filename, data, header=header, fmt='%.6e', comments='')
        
        
def validate_spectra_dat(output_dir):
    """Validate extracted spectra files, flagging all-NaN files

    Reads all .dat files in output_dir and checks flux column for all-NaN values.
    Files where ALL flux values are NaN are excluded. Files with some NaNs are kept.

    Parameters
    ----------
    output_dir : str
        Directory containing .dat files to validate

    Returns
    -------
    valid_files : list
        Sorted list of valid .dat file paths (not all-NaN)
    excluded_files : list
        List of excluded .dat file paths (all values are NaN)

    Notes
    -----
    Prints validation report for each file.
    """
    valid_files = []
    excluded_files = []
    
    dat_files = glob.glob(os.path.join(output_dir, '*.dat'))
    
    for filepath in dat_files:
        data = np.loadtxt(filepath, comments='#')
        flux = data[:, 1]  # Assuming second column is flux
        
        if np.all(np.isnan(flux)):
            print(f"Excluding {os.path.basename(filepath)}: ALL flux values are NaN")
            excluded_files.append(filepath)
        else:
            print(f"Valid {os.path.basename(filepath)}: Contains valid flux values")
            valid_files.append(filepath)
    
    valid_files.sort()  # Sort valid files by name
    return valid_files, excluded_files