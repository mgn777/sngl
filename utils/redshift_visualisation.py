from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.convolution import Gaussian1DKernel, convolve
from astropy.io import ascii
from scipy.ndimage import gaussian_filter1d


def _plot_lines(ax, redshift, wavelength, lines_db, y_min, y_max):
    if not np.isfinite(redshift) or len(wavelength) == 0:
        return

    y_emission = y_max * 0.85
    y_absorption = y_min + 0.15 * (y_max - y_min)

    for line in lines_db["emission_lines"]:
        observed = line["wavelength"] * (1 + redshift)
        if wavelength.min() <= observed <= wavelength.max():
            ax.axvline(observed, color="blue", ls="--", alpha=0.6, lw=1)
            ax.text(
                observed, y_emission, line["name"], rotation=90, color="blue",
                va="bottom", ha="center", fontsize=7,
            )

    for line in lines_db["absorption_lines"]:
        observed = line["wavelength"] * (1 + redshift)
        if wavelength.min() <= observed <= wavelength.max():
            ax.axvline(observed, color="red", ls=":", alpha=0.6, lw=1)
            ax.text(
                observed, y_absorption, line["name"], rotation=90, color="red",
                va="top", ha="center", fontsize=7,
            )


def _load_desi_overlay(source_id, desi_dir, wavelength, detrended_convolved, weights):
    if desi_dir is None:
        return None

    desi_file = Path(desi_dir) / f"{source_id}_desi_spectrum.dat"
    if not desi_file.exists():
        return None

    try:
        spectrum = ascii.read(desi_file)
        desi_wavelength = np.asarray(spectrum["col1"], dtype=float)
        desi_flux = np.asarray(spectrum["col2"], dtype=float)
    except Exception as exc:
        print(f"Could not load optional DESI spectrum for source {source_id}: {exc}")
        return None

    in_range = (desi_wavelength >= 4500) & (desi_wavelength <= 9505)
    desi_wavelength = desi_wavelength[in_range]
    desi_flux = desi_flux[in_range]
    if len(desi_wavelength) < 3:
        return None

    continuum = gaussian_filter1d(desi_flux, sigma=200)
    detrended = desi_flux / continuum
    smoothed = convolve(detrended, Gaussian1DKernel(9 / 2.355))

    weave_overlap = (wavelength > 5000) & (wavelength < 7000) & (weights > 0)
    desi_overlap = (desi_wavelength > 5000) & (desi_wavelength < 7000)
    if not weave_overlap.any() or not desi_overlap.any():
        scale = 1.0
    else:
        weave_level = np.nanmedian(detrended_convolved[weave_overlap])
        desi_level = np.nanmedian(smoothed[desi_overlap])
        scale = weave_level / desi_level if np.isfinite(desi_level) and desi_level != 0 else 1.0

    return desi_wavelength, scale * smoothed


def plot_redshift_spectrum(
    source_id,
    catalog_row,
    wavelength,
    merged_flux,
    blue_wavelength,
    blue_flux,
    red_wavelength,
    red_flux,
    detrended_flux,
    detrended_convolved,
    continuum,
    weights,
    template_wavelength,
    template_flux,
    redshift,
    lines_db,
    output_path,
    desi_dir=None,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if np.isfinite(redshift):
        template_on_grid = np.interp(
            wavelength,
            template_wavelength * (1 + redshift),
            template_flux,
            left=np.nan,
            right=np.nan,
        )
    else:
        template_on_grid = np.full_like(wavelength, np.nan, dtype=float)
    good_template = np.isfinite(template_on_grid) & (weights > 0)
    if good_template.any():
        observed_level = np.nanmedian(detrended_convolved[weights > 0])
        template_level = np.nanmedian(template_on_grid[good_template])
        if np.isfinite(template_level) and template_level != 0:
            template_on_grid = template_on_grid / template_level * observed_level

    desi_data = _load_desi_overlay(
        source_id, desi_dir, wavelength, detrended_convolved, weights
    )

    wavelength_min, wavelength_max = wavelength[0], wavelength[-1]
    wavelength_range = wavelength_max - wavelength_min
    split_1 = wavelength_min + wavelength_range / 3
    split_2 = wavelength_min + 2 * wavelength_range / 3
    flux_min, flux_max = np.nanpercentile(merged_flux, [1, 99])
    padding = 0.1 * (flux_max - flux_min)
    flux_std = np.nanstd(detrended_convolved)
    margin = 5 * flux_std

    figure = plt.figure(figsize=(14, 12))
    grid = figure.add_gridspec(3, 2, height_ratios=[1.2, 1, 1], hspace=0.3, wspace=0.3)

    raw_axis = figure.add_subplot(grid[0, :])
    raw_axis.plot(wavelength, merged_flux, color="black", lw=0.8, label="WEAVE merged")
    raw_axis.plot(blue_wavelength, blue_flux, color="blue", lw=0.8, alpha=0.5, label="WEAVE blue arm")
    raw_axis.plot(red_wavelength, red_flux, color="red", lw=0.8, alpha=0.5, label="WEAVE red arm")
    raw_axis.plot(wavelength, continuum, color="green", lw=1.0, alpha=0.7, label="Continuum")
    _plot_lines(raw_axis, redshift, wavelength, lines_db, flux_min, flux_max)
    raw_axis.set_xlabel("Wavelength (Å)")
    raw_axis.set_ylabel("Flux")
    raw_axis.set_title(f"Source {source_id}: merged spectrum and continuum")
    raw_axis.set_ylim(flux_min - padding, flux_max + padding)
    raw_axis.legend(fontsize=8)

    sections = [
        (grid[1, 0], wavelength_min, split_1),
        (grid[1, 1], split_1, split_2),
        (grid[2, :], split_2, wavelength_max),
    ]
    for axis_index, (grid_position, lower, upper) in enumerate(sections):
        axis = figure.add_subplot(grid_position)
        mask = (wavelength >= lower) & (wavelength <= upper)
        section_wave = wavelength[mask]
        axis.plot(section_wave, detrended_flux[mask], color="black", alpha=0.25, lw=0.7, label="WEAVE detrended")
        axis.plot(section_wave, detrended_convolved[mask], color="purple", lw=0.8, label="WEAVE smoothed")
        axis.plot(section_wave, template_on_grid[mask], color="darkorange", lw=1.0, label=f"Template z={redshift:.5f}")
        axis.fill_between(
            section_wave,
            1 - margin,
            1 + margin,
            where=weights[mask] == 0,
            color="red",
            alpha=0.1,
            label="Masked pixels",
        )

        if desi_data is not None:
            desi_mask = (desi_data[0] >= lower) & (desi_data[0] <= upper)
            if desi_mask.any():
                axis.step(
                    desi_data[0][desi_mask],
                    desi_data[1][desi_mask],
                    color="steelblue",
                    alpha=0.65,
                    lw=0.8,
                    where="mid",
                    label="DESI",
                )

        _plot_lines(axis, redshift, section_wave, lines_db, 1 - margin, 1 + margin)
        axis.set_xlabel(f"Wavelength (Å) [{lower:.0f}-{upper:.0f}]")
        axis.set_ylabel("Normalized flux")
        axis.set_ylim(1 - margin, 1 + margin)
        axis.legend(fontsize=7, loc="upper right", ncol=2)

        if axis_index == 0:
            catalog_label = (
                f"RA={catalog_row['ra']:.4f} DEC={catalog_row['dec']:.4f}\n"
                f"r={catalog_row['dered_mag_r']:.2f} type={catalog_row['type']} "
                f"photo-z={catalog_row['z_phot_mean']:.3f}"
            )
            axis.text(0.01, 0.02, catalog_label, transform=axis.transAxes, fontsize=7, va="bottom")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_redshift_ccf(source_id, z_grid, correlation, redshift, photo_z, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(z_grid, correlation, color="steelblue", lw=1.2, label="CCF")
    if np.isfinite(redshift):
        axis.axvline(redshift, color="red", lw=1.5, label=f"Selected z={redshift:.5f}")
    if np.isfinite(photo_z):
        axis.axvline(photo_z, color="darkorange", ls="--", label=f"Photo-z={photo_z:.5f}")

    finite_redshifts = [value for value in (redshift, photo_z) if np.isfinite(value)]
    if finite_redshifts:
        margin = max(0.02, 0.1 * (max(z_grid) - min(z_grid)))
        axis.set_xlim(min(finite_redshifts) - margin, max(finite_redshifts) + margin)
    axis.set_xlabel("Redshift")
    axis.set_ylabel("Correlation")
    axis.set_title(f"Source {source_id}: cross-correlation")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_redshift_line_fits(source_id, line_results, redshift, output_path):
    used_results = [result for result in line_results if result.get("used", True)]
    if not used_results:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = 3
    rows = int(np.ceil(len(used_results) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(14, 3 * rows), squeeze=False)
    axes = axes.ravel()

    for axis, result in zip(axes, used_results):
        axis.plot(result["wl_win"], result["fl_win_phys"], color="black", lw=0.9)
        wavelength_fine = np.linspace(result["wl_win"][0], result["wl_win"][-1], 500)
        fit_parameters = result["popt"].copy()
        fit_parameters[0] = result["amp"]
        fit_flux = fit_parameters[0] * np.exp(
            -(wavelength_fine - fit_parameters[1]) ** 2 / (2 * fit_parameters[2] ** 2)
        )
        axis.plot(wavelength_fine, fit_flux, color="red", lw=1.2)
        if np.isfinite(redshift):
            axis.axvline(result["rest_wave"] * (1 + redshift), color="green", ls=":", alpha=0.6)
        axis.axvline(result["obs_wave"], color="red", ls="--", alpha=0.6)
        axis.set_title(
            f"{result['name']} z={result['z']:.5f} ± {result['z_err']:.5f} "
            f"SNR={result['snr']:.1f}",
            fontsize=8,
        )
        axis.set_xlabel("Wavelength (Å)")
        axis.set_ylabel("Flux")

    for axis in axes[len(used_results):]:
        axis.set_visible(False)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path