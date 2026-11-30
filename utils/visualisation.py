
import warnings
import os

import numpy as np
from scipy.optimize import curve_fit

import astropy.units as u
from astropy.coordinates import SkyCoord

# Plotting
import matplotlib.pyplot as plt
from matplotlib import gridspec

# from .io import load_fits_cube, load_catalog
# from .processing import compute_wavelength_array
# from .extraction import save_spectra_dat, validate_spectra_dat
warnings.filterwarnings("ignore")



def plot_stacks(img_blue, img_red, wcs_blue, wcs_red, catalog, 
                aperture_radius_px, output_path=None, mag_limit=None,
                sigfac_blue=0.5, sigfac_red=0.5, 
                circle_color='white', text_color='black', fontsize='small'):
    """Plot stacked blue and red images side-by-side with source overlays
    
    Displays 2D stacks with source positions marked as circles.
    Sources are labeled with catalog index. Only sources within the image
    boundaries are plotted.
    
    Parameters
    ----------
    img_blue : ndarray
        2D blue stacked image
    img_red : ndarray
        2D red stacked image
    wcs_blue : WCS
        WCS for blue image
    wcs_red : WCS
        WCS for red image
    catalog : pandas.DataFrame
        Source catalog (columns: ra, dec, dered_mag_r)
    aperture_radius_px : float
        Aperture radius in pixels for circle overlay
    output_path : str, optional
        Path to save PDF. If None, displays only
    mag_limit : float, optional
        Magnitude limit for sources to plot (e.g., 23 for r_mag < 23).
        If None, all sources are plotted.
    sigfac_blue : float, default=1.0
        Scaling factor for blue image display (vmin/vmax = +/- sigfac_blue * std)
    sigfac_red : float, default=0.5
        Scaling factor for red image display (vmin/vmax = +/- sigfac_red * std)
    circle_color : str, default='white'
        Color of the circle overlays
    text_color : str, default='red'
        Color of source index labels
    fontsize : str or int, default='small'
        Font size for source labels
    
    Returns
    -------
    None
    """
    fig = plt.figure(figsize=(10,5))
    axs = gridspec.GridSpec(ncols=2, nrows=1, wspace=0.0, figure=fig)
    axb = fig.add_subplot(axs[0, 0])
    axr = fig.add_subplot(axs[0, 1])
    
    # Blue stack display
    # Subtract median for better contrast
    image_median_blue, image_std_blue = np.nanmedian(img_blue), np.nanstd(img_blue)
    print(f'Blue image median, std: {image_median_blue:.3e}, {image_std_blue:.3e}')
    
    axb.set_title('WEAVE blue data (stacked)')
    im_blue = axb.imshow(img_blue - image_median_blue,
                         vmin=-sigfac_blue * image_std_blue,
                         vmax=sigfac_blue * image_std_blue,
                         origin='lower', cmap='RdBu')
    
    # Red stack display
    image_median_red, image_std_red = np.nanmedian(img_red), np.nanstd(img_red)
    print(f'Red image median, std: {image_median_red:.3e}, {image_std_red:.3e}')
    
    axr.set_title('WEAVE red data (stacked)')
    im_red = axr.imshow(img_red - image_median_red,
                        vmin=-sigfac_red * image_std_red,
                        vmax=sigfac_red * image_std_red,
                        origin='lower', cmap='RdBu')
    
    # Determine which sources to plot based on magnitude limit
    if mag_limit is not None and 'dered_mag_r' in catalog.columns:
        mask = catalog['dered_mag_r'] < mag_limit
        sources_to_plot = catalog[mask]
        print(f"Plotting {len(sources_to_plot)} sources with r_mag < {mag_limit}")
    else:
        sources_to_plot = catalog
        print(f"Plotting all {len(sources_to_plot)} sources")
    
    # Get image boundaries for clipping
    xmin,xmax=0,np.shape(img_blue.data)[0]
    ymin,ymax=0,np.shape(img_blue.data)[1]
    
    # Plot sources on both images
    for idx, row in sources_to_plot.iterrows():
        
        
        ra, dec = row['ra'], row['dec']
        print(row, ra, dec)

        source_pos = SkyCoord(ra=ra, dec=dec, unit='deg',frame='icrs')
        
        # Convert to pixel coordinates for blue and red images
        pos_px_blue = wcs_blue.world_to_pixel(source_pos)
        pos_px_red = wcs_red.world_to_pixel(source_pos)
        
        # Check if source is within blue image boundaries
        if (pos_px_blue[0]>xmin-1) & (pos_px_blue[0]<xmax+1) & (pos_px_blue[1]>ymin-1) & (pos_px_blue[1]<ymax+1):
            circ_blue = plt.Circle(pos_px_blue, aperture_radius_px, 
                                   ls='--', color=circle_color, alpha=0.7, fill=False)
            axb.add_patch(circ_blue)
            axb.text(pos_px_blue[0], pos_px_blue[1], str(idx), color=text_color, fontsize=fontsize)
        
        # Check if source is within red image boundaries
        if (pos_px_red[0]>xmin-1) & (pos_px_red[0]<xmax+1) & (pos_px_red[1]>ymin-1) & (pos_px_red[1]<ymax+1):
            circ_red = plt.Circle(pos_px_red, aperture_radius_px,
                                  ls='--', color=circle_color, alpha=0.7, fill=False)
            axr.add_patch(circ_red)
            axr.text(pos_px_red[0], pos_px_red[1], str(idx), color=text_color, fontsize=fontsize)
    
    axb.set_xlabel('Pixel X')
    axb.set_ylabel('Pixel Y')
    axr.set_xlabel('Pixel X')

    
    axb.set_title('WEAVE blue data (stacked)')
    axr.set_title('WEAVE red data (stacked)')
    
    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path)
        print(f"Saved figure to: {output_path}")
    plt.show()





def plot_spectra(wavelength_blue, blue_spectra, wavelength_red, red_spectra,
                 catalog, output_dir=None, source_indices=None, 
                 redshift_fixed=None, smooth_window=7, smooth_order=3, 
                 gaussian_kernel=5, desi_dir='WEAVE_extractions'):
    """Plot extracted spectra with emission/absorption line overlays
    
    Creates side-by-side blue/red spectra with spectral lines marked.
    Applies Savitzky-Golay smoothing and Gaussian convolution for display.
    Can plot all sources or a subset.
    
    Parameters
    ----------
    wavelength_blue : ndarray
        Blue channel wavelength array
    blue_spectra : ndarray
        Blue channel spectra (wavelength, source_index)
    wavelength_red : ndarray
        Red channel wavelength array
    red_spectra : ndarray
        Red channel spectra (wavelength, source_index)
    catalog : pandas.DataFrame
        Source catalog with columns: ra, dec, dered_mag_r, type, 
        z_phot_mean, z_phot_u68, z_phot_l68
    output_dir : str, optional
        Directory to save PDF files. If None, saves to current directory
    source_indices : list, optional
        List of source indices to plot. If None, plots all sources
    redshift_fixed : float, optional
        Fixed redshift to use for line plotting. If None, uses photometric redshift
    smooth_window : int, default=7
        Window size for Savitzky-Golay filter
    smooth_order : int, default=3
        Polynomial order for Savitzky-Golay filter
    gaussian_kernel : int, default=5
        Kernel width for Gaussian convolution
    desi_dir : str, default='WEAVE_extractions'
        Directory containing DESI spectrum files (format: {source_id}_desi_spectrum.dat)
    
    Returns
    -------
    None
    """
    from scipy.signal import savgol_filter as sg
    from astropy.convolution import convolve, Gaussian1DKernel
    from astropy.io import ascii
    
    # Define spectral lines (rest-frame)
    galaxy_spectral_lines = {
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
        ]
    }
    
    # Determine which sources to plot
    if source_indices is None:
        source_indices = range(len(catalog))
    
    for i in source_indices:
        fig = plt.figure(figsize=(12,12))
        axs = gridspec.GridSpec(ncols=1, nrows=2, wspace=0.2, figure=fig)
        ax0 = fig.add_subplot(axs[0, 0])
        ax1 = fig.add_subplot(axs[1, 0])
        
        flam_blue = blue_spectra[:, i]
        flam_red = red_spectra[:, i]
        
        print(flam_blue[:10], flam_red[:10])
        
        # Plot smoothed and convolved spectra
        ax0.step(wavelength_blue, sg(flam_blue, smooth_window, smooth_order),
                 where='mid', ls='-', alpha=0.2, c='b')
        ax0.step(wavelength_blue, convolve(flam_blue, Gaussian1DKernel(gaussian_kernel)),
                 where='mid', ls='-', alpha=1, c='b')
        
        ax1.step(wavelength_red, sg(flam_red, smooth_window, smooth_order),
                 where='mid', ls='-', alpha=0.2, c='r')
        ax1.step(wavelength_red, convolve(flam_red, Gaussian1DKernel(gaussian_kernel)),
                 where='mid', ls='-', alpha=1, c='r')
        
        # Overplot DESI spectrum if available
        try:
            desi_file = os.path.join(desi_dir, f'{i}_desi_spectrum.dat')
            sp = ascii.read(desi_file)
            
            # Blue channel overlay
            desi_ind = (sp['col1'] > 4500) & (sp['col1'] < 6000)
            weave_ind = (wavelength_blue > 4500) & (wavelength_blue < 6000)
            if np.any(weave_ind) and np.any(desi_ind):
                scale = np.nanmedian(flam_blue[weave_ind]) / np.nanmedian(sp['col2'][desi_ind])
                ax0.step(sp['col1'], scale * convolve(sp['col2'], Gaussian1DKernel(3)),
                         c='k', alpha=0.6, label='DESI spec')
            
            # Red channel overlay
            ind = (sp['col1'] > np.min(wavelength_red)) & (sp['col1'] < np.max(wavelength_red))
            if np.any(ind):
                scale = np.nanmedian(flam_red) / np.nanmedian(sp['col2'][ind])
                ax1.step(sp['col1'], scale * convolve(sp['col2'], Gaussian1DKernel(3)),
                         c='k', alpha=0.6)
        except Exception as e:
            print(f'No DESI spectrum for source {i}: {e}')
        
        # Add source information as labels
        ax0.plot(0, 0, ls='None', marker='None',
                 label=r'%i: ra=%.4f dec=%.4f' % (i, catalog['ra'].iloc[i], catalog['dec'].iloc[i]))
        ax0.plot(0, 0, ls='None', marker='None',
                 label=r'r=%.2f mag (type=%s)' % (catalog['dered_mag_r'].iloc[i], catalog['type'].iloc[i]))
        ax0.plot(0, 0, ls='None', marker='None',
                 label=r'photoz=%.2f (+%.2f / -%.2f)' % (catalog['z_phot_mean'].iloc[i],
                                                          catalog['z_phot_u68'].iloc[i] - catalog['z_phot_mean'].iloc[i],
                                                          catalog['z_phot_mean'].iloc[i] - catalog['z_phot_l68'].iloc[i]))
        
        # Set y-limits
        ax0.set_ylim(np.nanmedian(flam_blue) - 1.0 * np.nanstd(flam_blue),
                     np.nanmedian(flam_blue) + 1.0 * np.nanstd(flam_blue))
        ax1.set_ylim(np.nanmedian(flam_red) - 2.0 * np.nanstd(flam_red),
                     np.nanmedian(flam_red) + 2.0 * np.nanstd(flam_red))
        
        # Set x-limits
        ax0.set_xlim(3900, 6000)
        ax1.set_xlim(5800, 9600)
        
        # Determine redshift for line plotting
        if redshift_fixed is not None:
            z = redshift_fixed
        else:
            z = catalog['z_phot_mean'].iloc[i]
        #z = 0.375  # Uncomment to force specific redshift
        
        # Plot emission lines
        for line in galaxy_spectral_lines["emission_lines"]:
            obs_wave = line["wavelength"] * (1 + z)
            if np.min(wavelength_blue) <= obs_wave <= np.max(wavelength_blue):
                ax0.axvline(obs_wave, color="k", linestyle="--", alpha=0.7)
                ax0.text(obs_wave, 1.4 * np.nanmedian(flam_blue), line["name"],
                         rotation=90, color="k", verticalalignment="bottom", fontsize=8)
            
            if np.min(wavelength_red) <= obs_wave <= np.max(wavelength_red):
                ax1.axvline(obs_wave, color="k", linestyle="--", alpha=0.7)
                ax1.text(obs_wave, 1.4 * np.nanmedian(flam_red), line["name"],
                         rotation=90, color="k", verticalalignment="bottom", fontsize=8)
        
        # Plot absorption lines
        for line in galaxy_spectral_lines["absorption_lines"]:
            obs_wave = line["wavelength"] * (1 + z)
            if np.min(wavelength_blue) <= obs_wave <= np.max(wavelength_blue):
                ax0.axvline(obs_wave, color="k", linestyle=":", alpha=0.7)
                ax0.text(obs_wave, 0.6 * np.nanmedian(flam_blue), line["name"],
                         rotation=90, color="k", verticalalignment="top", fontsize=8)
            if np.min(wavelength_red) <= obs_wave <= np.max(wavelength_red):
                ax1.axvline(obs_wave, color="k", linestyle=":", alpha=0.7)
                ax1.text(obs_wave, 0.6 * np.nanmedian(flam_red), line["name"],
                         rotation=90, color="k", verticalalignment="top", fontsize=8)
        
        # Legend for line styles
        ax0.plot(0, 0, c='k', ls="--", label='z=%.3f Em lines' % z)
        ax0.plot(0, 0, c='k', ls=":", label='z=%.3f abs lines' % z)
        
        # Labels
        ax0.set_ylabel(r'Flux')
        ax1.set_ylabel(r'Flux')
        ax1.set_xlabel(r'Wavelength [Å]')
        
        ax0.legend(loc='upper left')
        
        # Save figure
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, f'{i}_rmag={catalog["dered_mag_r"].iloc[i]:.2f}_photoz={catalog["z_phot_mean"].iloc[i]:.2f}.pdf')
        else:
            save_path = f'{i}_rmag={catalog["dered_mag_r"].iloc[i]:.2f}_photoz={catalog["z_phot_mean"].iloc[i]:.2f}.pdf'
        
        plt.savefig(save_path)
        print(f"Saved spectrum for source {i} to: {save_path}")
        plt.show()
    

def plot_merged_simple(wavelength, flux, catalog, source_idx, output_dir='WEAVE_plots/merged_plots',
                    redshift_fixed=None, smooth_window=9, smooth_order=3, 
                    gaussian_kernel=5, desi_dir='WEAVE_extractions'):
    """Plot a merged spectrum with spectral line overlays

    Parameters
    ----------
    wavelength : ndarray
        Wavelength array
    flux : ndarray
        Flux array
    catalog : pandas.DataFrame
        Source catalog with columns: ra, dec, dered_mag_r, type, 
        z_phot_mean, z_phot_u68, z_phot_l68
    source_idx : int
        Index of the source in catalog
    output_dir : str, optional
        Directory to save PDF files
    redshift_fixed : float, optional
        Fixed redshift to use. If None, uses photometric redshift
    smooth_window : int, default=7
        Window size for Savitzky-Golay filter
    smooth_order : int, default=3
        Polynomial order for Savitzky-Golay filter
    gaussian_kernel : int, default=5
        Kernel width for Gaussian convolution
    desi_dir : str, default='WEAVE_extractions'
        Directory containing DESI spectrum files
    """
    from scipy.signal import savgol_filter as sg
    from astropy.convolution import convolve, Gaussian1DKernel
    from astropy.io import ascii
    import matplotlib.pyplot as plt

    # Define spectral lines (rest-frame)
    galaxy_spectral_lines = {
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
        ]
    }
    
    # # Interpolate over NaNs before any smoothing
    # flux = flux.copy()
    # nan_mask = ~np.isfinite(flux)
    # if nan_mask.any():
    #     good = np.where(~nan_mask)[0]
    #     if len(good) > 2:
    #         flux[nan_mask] = np.interp(
    #             np.where(nan_mask)[0], good, flux[good]
    #         )
    #     else:
    #         flux[nan_mask] = 0.0

    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot smoothed and convolved spectra
    # flux_sg = sg(flux, smooth_window, smooth_order)
    # flux_conv = convolve(flux, Gaussian1DKernel(gaussian_kernel))

    # ax.step(wavelength, flux, where='mid', ls='-', alpha=0.3, c='orange') 
    ax.step(wavelength, flux, where='mid', ls='-', alpha=1, c='purple', linewidth=1.5)

    # Overplot DESI spectrum if available
    try:
        desi_file = os.path.join(desi_dir, f'{source_idx}_desi_spectrum.dat')
        sp = ascii.read(desi_file)
        
        # Find overlap region for scaling
        overlap_mask = (wavelength > 5000) & (wavelength < 7000)
        desi_overlap_mask = (sp['col1'] > 5000) & (sp['col1'] < 7000)
        
        if np.any(overlap_mask) and np.any(desi_overlap_mask):
            scale = np.nanmedian(flux[overlap_mask]) / np.nanmedian(sp['col2'][desi_overlap_mask])
            flux_desi_conv = convolve(sp['col2'], Gaussian1DKernel(3))
            ax.step(sp['col1'], scale * flux_desi_conv, c='gray', alpha=0.6, label='DESI')
    except Exception as e:
        print(f'No DESI spectrum for source {source_idx}: {e}')

    # Add source information as text
    ax.plot(0, 0, ls='None', marker='None',
            label=f'{source_idx}: RA={catalog["ra"].iloc[source_idx]:.4f} DEC={catalog["dec"].iloc[source_idx]:.4f}')
    ax.plot(0, 0, ls='None', marker='None',
            label=f'r={catalog["dered_mag_r"].iloc[source_idx]:.2f} mag (type={catalog["type"].iloc[source_idx]})')
    ax.plot(0, 0, ls='None', marker='None',
            label=f'photoz={catalog["z_phot_mean"].iloc[source_idx]:.3f} (+{catalog["z_phot_u68"].iloc[source_idx]-catalog["z_phot_mean"].iloc[source_idx]:.3f}/-{catalog["z_phot_mean"].iloc[source_idx]-catalog["z_phot_l68"].iloc[source_idx]:.3f})')

    # Set y-limits
    flux_median = np.nanmedian(flux)
    flux_std = np.nanstd(flux)
    ax.set_ylim(flux_median - 3.0 * flux_std, flux_median + 3.0 * flux_std)

    # Set x-limits
    ax.set_xlim(np.min(wavelength), np.max(wavelength))

    # Determine redshift
    if redshift_fixed is not None:
        z = redshift_fixed
    else:
        z = catalog['z_phot_mean'].iloc[source_idx]

    # Plot emission lines
    y_min, y_max = ax.get_ylim()
    y_text_em = y_max * 0.85

    for line in galaxy_spectral_lines["emission_lines"]:
        obs_wave = line["wavelength"] * (1 + z)
        if np.min(wavelength) <= obs_wave <= np.max(wavelength):
            ax.axvline(obs_wave, color="k", linestyle="--", alpha=0.7)
            ax.text(obs_wave, y_text_em, line["name"],
                    rotation=90, color="k", verticalalignment="bottom", fontsize=8,
                    horizontalalignment='center')

    # Plot absorption lines
    y_text_abs = y_min + (y_max - y_min) * 0.15

    for line in galaxy_spectral_lines["absorption_lines"]:
        obs_wave = line["wavelength"] * (1 + z)
        if np.min(wavelength) <= obs_wave <= np.max(wavelength):
            ax.axvline(obs_wave, color="k", linestyle=":", alpha=0.7)
            ax.text(obs_wave, y_text_abs, line["name"],
                    rotation=90, color="k", verticalalignment="top", fontsize=8,
                    horizontalalignment='center')

    # Legend
    ax.plot(0, 0, c='k', ls="--", label=f'z={z:.3f} Em lines')
    ax.plot(0, 0, c='k', ls=":", label=f'z={z:.3f} Abs lines')

    ax.set_ylabel(r'Flux')
    ax.set_xlabel(r'Wavelength [Å]')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Save
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'{source_idx}_merged_rmag={catalog["dered_mag_r"].iloc[source_idx]:.2f}_z={z:.3f}.pdf')
    else:
        save_path = f'{source_idx}_merged_rmag={catalog["dered_mag_r"].iloc[source_idx]:.2f}_z={z:.3f}.pdf'

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved to: {save_path}")
    plt.show()
    plt.close()
    
    
    
# ============ MODULARIZED CODE FOR LINE ANALYSIS ============

def gaussian(x, amp, mean, sigma):
    """Gaussian function for line fitting"""
    return amp * np.exp(-(x - mean)**2 / (2 * sigma**2))


def plot_full_spectrum_with_highlight(ax, wavelength, flux, best_line):
    """Plot 1: Full spectrum with best line highlighted"""
    ax.plot(wavelength, flux, 'k-', alpha=0.7, linewidth=0.8)
    
    window_plot = 100
    ax.axvspan(best_line['obs_wave'] - window_plot, best_line['obs_wave'] + window_plot, 
               alpha=0.2, color='yellow', label=f"{best_line['line_name']} region")
    ax.axvline(best_line['obs_wave'], color='r', linestyle='--', alpha=0.7, 
               label=f"{best_line['line_name']} at {best_line['obs_wave']:.1f}Å")
    ax.set_xlabel('Wavelength (Å)')
    ax.set_ylabel('Flux')
    ax.set_title(f'Full Spectrum - Best Line: {best_line["line_name"]}')
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_zoomed_line_fit(ax, wavelength, flux, best_line):
    """Plot 2: Zoom on the best line with Gaussian fit"""
    window_width = 50 if best_line['line_name'] in ['Hα', 'Hβ'] else 30
    mask = (wavelength >= best_line['obs_wave'] - window_width) & \
           (wavelength <= best_line['obs_wave'] + window_width)
    wl_win = wavelength[mask]
    flux_win = flux[mask]
    
    # Subtract continuum
    edge_width = int(len(wl_win) * 0.2)
    wl_left = wl_win[:edge_width]
    flux_left = flux_win[:edge_width]
    wl_right = wl_win[-edge_width:]
    flux_right = flux_win[-edge_width:]
    
    coeffs = np.polyfit(np.concatenate([wl_left, wl_right]), 
                       np.concatenate([flux_left, flux_right]), 1)
    continuum = np.polyval(coeffs, wl_win)
    flux_corrected = flux_win - continuum
    
    if not best_line['is_emission']:
        flux_corrected = -flux_corrected
    
    try:
        popt, _ = curve_fit(gaussian, wl_win, flux_corrected,
                           p0=[best_line['amplitude'], best_line['obs_wave'], best_line['sigma']])
        
        ax.plot(wl_win, flux_win, 'k-', linewidth=1.5, label='Spectrum')
        ax.plot(wl_win, continuum, 'g--', alpha=0.7, label='Continuum')
        
        if best_line['is_emission']:
            fit_curve = continuum + gaussian(wl_win, *popt)
        else:
            fit_curve = continuum - gaussian(wl_win, *popt)
        
        ax.plot(wl_win, fit_curve, 'r-', linewidth=2, label='Gaussian fit')
        ax.axvline(best_line['obs_wave'], color='blue', linestyle=':', alpha=0.7,
                  label=f"Center: {best_line['obs_wave']:.2f}±{best_line['obs_wave_err']:.2f}Å")
        
        ax.set_xlabel('Wavelength (Å)')
        ax.set_ylabel('Flux')
        ax.set_title(f"{best_line['line_name']} - Best Line for Redshift Measurement\n"
                    f"z = {best_line['z']:.6f} ± {best_line['z_err']:.6f} (SNR={best_line['snr']:.1f})")
        ax.legend()
        ax.grid(True, alpha=0.3)
    except Exception as e:
        ax.plot(wl_win, flux_win, 'k-', linewidth=1.5)
        ax.set_title(f"{best_line['line_name']} - Fit error: {e}")


def plot_line_comparison(ax, df, best_line, cc_redshift):
    """Plot 3: Comparison of all line measurements"""
    df_sorted = df.sort_values('rest_wave')
    y_positions = np.arange(len(df_sorted))
    
    ax.errorbar(df_sorted['z'], y_positions, 
               xerr=df_sorted['z_err'], 
               fmt='o', capsize=5, capthick=1, markersize=8,
               color='blue', ecolor='gray', alpha=0.7)
    
    # Highlight the best line
    best_idx = df_sorted[df_sorted['line_name'] == best_line['line_name']].index
    if len(best_idx) > 0:
        best_pos = df_sorted.index.get_loc(best_idx[0])
        ax.errorbar(df_sorted.loc[best_idx[0], 'z'], best_pos,
                   xerr=df_sorted.loc[best_idx[0], 'z_err'],
                   fmt='o', capsize=5, capthick=2, markersize=12,
                   color='red', ecolor='red', alpha=0.9, 
                   label=f"Best: {best_line['line_name']}")
    
    ax.axvline(cc_redshift, color='green', linestyle='--', alpha=0.5, 
               label=f'CC z={cc_redshift:.5f}')
    ax.axvline(best_line['z'], color='red', linestyle=':', alpha=0.5,
              label=f"Best line z={best_line['z']:.5f}")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(df_sorted['line_name'])
    ax.set_xlabel('Redshift')
    ax.set_title('Redshift Measurements from Individual Lines')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')


def plot_uncertainty_comparison(ax, df, best_line):
    """Plot 4: Uncertainty comparison bar chart"""
    df_sorted = df.sort_values('z_err')
    
    colors = ['red' if name == best_line['line_name'] else 'steelblue' 
              for name in df_sorted['line_name']]
    
    bars = ax.barh(range(len(df_sorted)), 
                   df_sorted['z_err'] * 1000,  # Convert to 10^-3
                   color=colors, alpha=0.7)
    
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['line_name'])
    ax.set_xlabel('Redshift Uncertainty (×10⁻³)')
    ax.set_title('Uncertainty Comparison - Lower is Better')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (bar, unc) in enumerate(zip(bars, df_sorted['z_err'])):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
               f'{unc*1000:.2f}×10⁻³', va='center', fontsize=8)


def create_analysis_plots(df, best_line, cc_redshift, wavelength, flux, src_id):
    """
    Create all four analysis plots
    
    Parameters
    ----------
    df : DataFrame
        Results from analyze_all_spectral_lines
    best_line : dict
        Best line from get_best_line_statistics
    cc_redshift : float
        Cross-correlation redshift
    wavelength, flux : ndarray
        Spectrum data
    src_id : int
        Source ID for saving
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    plot_full_spectrum_with_highlight(axes[0, 0], wavelength, flux, best_line)
    plot_zoomed_line_fit(axes[0, 1], wavelength, flux, best_line)
    plot_line_comparison(axes[1, 0], df, best_line, cc_redshift)
    plot_uncertainty_comparison(axes[1, 1], df, best_line)
    
    plt.tight_layout()
    plt.savefig(f'WEAVE_plots/redshift_plots/source_{src_id}_best_line_analysis.png', dpi=150)
    plt.show()
    print(f"\nPlot saved: source_{src_id}_best_line_analysis.png")









