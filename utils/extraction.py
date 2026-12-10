import warnings
warnings.filterwarnings("ignore")
import pandas as pd


import numpy as np
from pathlib import Path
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
        
        
        
def save_source_results_txt(
    src_id, z_ccf, z_ccf_err, z_lines, z_lines_err,
    z_final, z_final_err, method_used, line_results,
    output_dir="WEAVE_redshift_results"
):
    os.makedirs(output_dir, exist_ok=True)
    outfile = os.path.join(output_dir, f"source_{src_id}_redshift_results.txt")

    with open(outfile, "w") as f:
        f.write("====================================================\n")
        f.write(f"Source ID : {src_id}\n")
        f.write("====================================================\n\n")

        f.write("=============== FINAL REDSHIFT =====================\n")
        f.write(f"Method used : {method_used}\n")
        f.write(f"Final z     : {z_final:.6f} ± {z_final_err:.6f}\n\n")

        f.write("================== CCF RESULTS =====================\n")
        f.write(f"CCF z       : {z_ccf:.6f}\n")
        f.write(f"CCF z err   : {z_ccf_err:.6f}\n\n")

        if z_lines is not None:
            f.write("================ LINE RESULTS ======================\n")
            f.write(f"Lines z     : {z_lines:.6f}\n")
            f.write(f"Lines z err : {z_lines_err:.6f}\n\n")

        f.write("=============== INDIVIDUAL LINES ===================\n")
        header = (
            f"{'Line':<12} {'Rest(Å)':<10} {'Obs(Å)':<10} "
            f"{'z':<10} {'z_err':<10} {'SNR':<8} "
            f"{'σ_obs(km/s)':<15} {'σ_int(km/s)':<15} {'σ_int_err':<15} {'Used'}\n"
        )
        f.write(header)
        f.write("-" * len(header) + "\n")

        for r in line_results:
            used  = "YES" if r.get("used", False) else "NO"
            s_err = r.get("sigma_int_err_kms", float("nan"))
            f.write(
                f"{r['name']:<12} "
                f"{r['rest_wave']:<10.1f} "
                f"{r['obs_wave']:<10.2f} "
                f"{r['z']:<10.5f} "
                f"{r['z_err']:<10.5f} "
                f"{r['snr']:<8.2f} "
                f"{r['sigma_obs_kms']:<15.2f} "
                f"{r['sigma_int_kms']:<15.2f} "
                f"{s_err:<15.2f} "          # ← added sigma_int_err
                f"{used}\n"
            )

    print(f"Saved detailed results -> {outfile}")


def append_summary_results_short(
    src_id, r_mag, z_phot, 
    z_final, z_final_err, method_used,
    summary_file="WEAVE_redshift_results/all_redshifts_summary_v2.csv"
):
    os.makedirs(os.path.dirname(summary_file), exist_ok=True)

    new_row = pd.DataFrame([{
        'src_id':      src_id,
        'r_mag':       r_mag,
        'z_phot':      z_phot,
        'z_final':     z_final,
        'z_final_err': z_final_err,
        'method':      method_used,
    }])

    if os.path.exists(summary_file):
        df = pd.read_csv(summary_file)
        df = df[df['src_id'] != src_id]  # drop existing row for this source
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        df = new_row

    df = df.round({
        'r_mag':       2,
        'z_phot':      5,
        'z_final':     5,
        'z_final_err': 5,
    })


    df.to_csv(summary_file, index=False)
    print(f"Updated summary file -> {summary_file}")
    
def append_summary_results_long(
    src_id, r_mag, z_phot, z_ccf, z_ccf_err, z_lines, z_lines_err,
    z_final, z_final_err, method_used,
    summary_file="WEAVE_redshift_results/all_redshifts_summary.csv"
):
    os.makedirs(os.path.dirname(summary_file), exist_ok=True)

    new_row = pd.DataFrame([{
        'src_id':      src_id,
        'r_mag':       r_mag,
        'z_phot':      z_phot,
        'z_ccf':       z_ccf,
        'z_ccf_err':   z_ccf_err,
        'z_lines':     z_lines,
        'z_lines_err': z_lines_err,
        'z_final':     z_final,
        'z_final_err': z_final_err,
        'method':      method_used,
    }])

    if os.path.exists(summary_file):
        df = pd.read_csv(summary_file)
        df = df[df['src_id'] != src_id]  # drop existing row for this source
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        df = new_row

    df = df.round({
        'r_mag':       2,
        'z_phot':      5,
        'z_ccf':       5,
        'z_ccf_err':   5,
        'z_lines':     5,
        'z_lines_err': 5,
        'z_final':     5,
        'z_final_err': 5,
    })


    df.to_csv(summary_file, index=False)
    print(f"Updated summary file -> {summary_file}")
    
    
def save_spectrum(data, output_path, header):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_path, data, header=header)