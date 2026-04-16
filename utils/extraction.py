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


def save_detrended_to_dat(wavelength, flux_detrended, output_path, source_ids=None, mode='a'):
    """
    Sauvegarde un spectre détendu dans un fichier .dat
    
    Parameters
    ----------
    wavelength : ndarray
        Longueurs d'onde (1D)
    flux_detrended : ndarray
        Spectre détendu (1D) ou matrice (n_wavelengths, n_sources)
    output_path : str
        Chemin du fichier de sortie
    source_ids : list, optional
        Identifiants des sources
    mode : str
        'w' pour écrire (écrase), 'a' pour ajouter (append)
    """
    # Vérifier si c'est un spectre 1D ou une matrice 2D
    if flux_detrended.ndim == 1:
        # Cas 1D : un seul spectre
        if source_ids is None:
            source_ids = [0]
        
        # Créer l'en-tête
        header = f"# Source {source_ids[0] if isinstance(source_ids, list) else source_ids}\n"
        header += f"# Columns: wavelength, flux_detrended\n"
        
        # Concaténer et sauvegarder
        data = np.column_stack([wavelength, flux_detrended])
        np.savetxt(output_path, data, header=header, comments='')
        print(f"Spectrum saved to {output_path}")
        
    else:
        # Cas 2D : plusieurs spectres
        n_wavelengths, n_sources = flux_detrended.shape
        if source_ids is None:
            source_ids = range(n_sources)
        
        header = f"# n_sources={n_sources}\n"
        header += f"# Columns: wavelength, " + ", ".join([f"source_{id}" for id in source_ids])
        
        data = np.column_stack([wavelength, flux_detrended])
        np.savetxt(output_path, data, header=header, comments='')
        print(f"Spectra saved to {output_path}")