import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ---- 1. Velocity dispersion from WEAVE redshifts ----
sources = {
    135: 0.375162, 69: 0.370076, 172: 0.374072, 136: 0.375155,
    165: 0.379599, 76: 0.374871, 173: 0.378309, 77: 0.377746,
    170: 0.377357, 137: 0.372837,
}
c = 2.998e5  # km/s
z_arr = np.array(list(sources.values()))

z_final = z_arr
z_mean = 0.3767
sigma_z = 0.0031
sigma_v = c * sigma_z / (1 + z_mean)
sigma_v_err = sigma_v / np.sqrt(2 * (len(z_final) - 1))
print(f"N={len(z_final)}, z_mean={z_mean:.5f}, sigma_v={sigma_v:.1f}+/-{sigma_v_err:.1f} km/s")

# ---- 2. Four fiducial cosmologies to test H0-dependence ----
cosmologies = {
    'Planck (CMB)': 67.4,
    'SH0ES (Cepheids+SNe Ia)': 73.04,
    'JWST (Cepheids)': 73.18,
    'DESI (BAO)': 68.52,
}

A_sz, alpha = 1083.0, 0.3361
Om, Ol = 0.3, 0.7
z_l, z_s = 0.3767, 2.0104

def E(z):
    return np.sqrt(Om * (1 + z) ** 3 + Ol)

def chi(z, H0_val):
    r, _ = quad(lambda zp: 1 / E(zp), 0, z)
    return (c / H0_val) * r

def make_kappa(M200_val, h_val):
    rho_c = 2.775e11 * h_val ** 2 * E(z_l) ** 2
    r200 = (3 * M200_val / (4 * np.pi * 200 * rho_c)) ** (1 / 3)
    c200 = 5.71 * (M200_val / (2e12 / h_val)) ** (-0.084) * (1 + z_l) ** (-0.47)
    rs = r200 / c200
    rhos = M200_val / (4 * np.pi * rs ** 3 * (np.log(1 + c200) - c200 / (1 + c200)))

    def kappa(R_Mpc, Sigma_cr):
        R = np.atleast_1d(np.float64(R_Mpc))
        x = R / rs
        S = np.zeros_like(x)
        for i, xi in enumerate(x):
            if xi < 1 - 1e-6:
                f = np.arctanh(np.sqrt((1 - xi) / (1 + xi))) / np.sqrt(1 - xi ** 2)
            elif xi > 1 + 1e-6:
                f = np.arctan(np.sqrt((xi - 1) / (xi + 1))) / np.sqrt(xi ** 2 - 1)
            else:
                f = 1.0
            S[i] = 2 * rhos * rs * (1 / (xi ** 2 - 1)) * (1 - 2 * f) if abs(xi - 1) > 1e-6 else 2 * rhos * rs / 3
        return S / Sigma_cr

    return kappa, r200, c200, rs

images = {
    'A': (-1.1876, 1.3204), 'B': (-1.8051, -0.8020), 'C': (0.2097, -1.6057),
    'D': (2.7381, 1.0459), 'E': (0.6791, 2.5362),
}


# ---- Base H0 measured from Ecker et al. 2026 (isothermal model, eta=2) ----
H0_meas_eta2 = 61.1  # km/s/Mpc


results = {}
for label, H0_val in cosmologies.items():
    h_val = H0_val / 100

    M200 = (1e15 / h_val) * (sigma_v / A_sz) ** (1 / alpha)
    M200_hi = (1e15 / h_val) * ((sigma_v + sigma_v_err) / A_sz) ** (1 / alpha)
    M200_lo = (1e15 / h_val) * ((sigma_v - sigma_v_err) / A_sz) ** (1 / alpha)

    D_l = chi(z_l, H0_val) / (1 + z_l)
    D_s = chi(z_s, H0_val) / (1 + z_s)
    D_ls = (chi(z_s, H0_val) - chi(z_l, H0_val)) / (1 + z_s)

    G_Mpc = 6.674e-11 * 1.989e30 / 3.086e22 ** 3
    c_Mpc_s = 2.998e8 / 3.086e22
    Sigma_cr = (c_Mpc_s ** 2 / (4 * np.pi * G_Mpc)) * D_s / (D_l * D_ls)
    arcsec_kpc = D_l * np.pi / (180 * 3600) * 1e3

    kappa_c, r200, c200, rs = make_kappa(M200, h_val)
    kappa_hi, *_ = make_kappa(M200_hi, h_val)
    kappa_lo, *_ = make_kappa(M200_lo, h_val)

    rho_c_z = 2.775e11 * h_val ** 2 * E(z_l) ** 2  # Msun/Mpc^3, critical density at z_l
    rhos = M200 / (4 * np.pi * rs ** 3 * (np.log(1 + c200) - c200 / (1 + c200)))

    # R500: solve M_NFW(<r) = 500 * rho_crit(z) * (4/3) pi r^3
    from scipy.optimize import brentq

    def M_enclosed_3d(r_Mpc):
        x = r_Mpc / rs
        return 4 * np.pi * rhos * rs ** 3 * (np.log(1 + x) - x / (1 + x))

    def root_func(r_Mpc):
        return M_enclosed_3d(r_Mpc) - 500 * rho_c_z * (4 / 3) * np.pi * r_Mpc ** 3

    R500_Mpc = brentq(root_func, 1e-3, r200)
    R500_kpc = R500_Mpc * 1e3
    R200_kpc = r200 * 1e3

    # theta_E,cl: SIS Einstein radius from sigma_v, theta_E = 4*pi*(sigma_v/c)^2 * D_ls/D_s
    theta_E_cl_rad = 4 * np.pi * (sigma_v / c) ** 2 * (D_ls / D_s)
    theta_E_cl_arcsec = theta_E_cl_rad * (180 * 3600 / np.pi)
    theta_E_cl_kpc = theta_E_cl_arcsec * arcsec_kpc

    # theta_E,G1 = 1.6'' (fixed, fitted by Ecker et al., independent of cosmology choice here)
    theta_E_G1_kpc = 1.6 * arcsec_kpc

    img_kappa = {}
    for name, (t1, t2) in images.items():
        R_kpc = np.sqrt(t1 ** 2 + t2 ** 2) * arcsec_kpc
        k = kappa_c(np.array([R_kpc / 1e3]), Sigma_cr)[0]
        img_kappa[name] = (R_kpc, k)

    scale_radii = {
        'theta_E,G1': theta_E_G1_kpc,
        'theta_E,cl': theta_E_cl_kpc,
        'R500': R500_kpc,
        'R200': R200_kpc,
    }
    scale_kappa = {key: kappa_c(np.array([R_kpc / 1e3]), Sigma_cr)[0]
                   for key, R_kpc in scale_radii.items()}

    results[label] = dict(
        H0=H0_val, M200=M200, M200_hi=M200_hi, M200_lo=M200_lo,
        kappa_c=kappa_c, kappa_hi=kappa_hi, kappa_lo=kappa_lo,
        Sigma_cr=Sigma_cr, r200=r200, c200=c200, rs=rs,
        img_kappa=img_kappa, scale_radii=scale_radii, scale_kappa=scale_kappa,
    )

    print(f"\n--- {label} (H0={H0_val}) ---")
    print(f"M200 = {M200/1e14:.2f} +{(M200_hi-M200)/1e14:.2f} -{(M200-M200_lo)/1e14:.2f} x1e14 Msun")
    print(f"r200={r200*1e3:.0f} kpc, c200={c200:.2f}, r_s={rs*1e3:.0f} kpc")
    for name, (R_kpc, k) in img_kappa.items():
        print(f"  Image {name}: R={R_kpc:.1f} kpc, kappa={k:.3f}")
    for key, R_kpc in scale_radii.items():
        print(f"  {key}: R={R_kpc:.1f} kpc, kappa={scale_kappa[key]:.3f}")
        
        
        # H0_true = (1 - kappa) * H0_measured  (avec H0_measured = 61.1 venant du modèle de lentille)
    print(f"\n  Corrected H0 values (eta=2, H0_meas = {H0_meas_eta2:.1f} km/s/Mpc):")
    print(f"  {'Scale':<20} {'R [kpc]':<10} {'kappa':<8} {'lambda':<8} {'H0_true':<10}")
    print("  " + "-"*60)
    for scale in ['theta_E,G1', 'theta_E,cl', 'R500', 'R200']:
        R_kpc = scale_radii[scale]
        kappa = scale_kappa[scale]
        lam = 1 - kappa
        H0_true = lam * H0_val # <-- LA FORMULE
        print(f"  {scale:<20} {R_kpc:<10.1f} {kappa:<8.3f} {lam:<8.3f} {H0_true:<10.1f}")

# ---- 3. Plot: four cosmologies overlaid (original single-panel style) ----
fig, ax = plt.subplots(figsize=(10, 6))

R_arr = np.logspace(np.log10(3e-3), np.log10(2.5), 600)
R_kpc_arr = R_arr * 1e3

styles = {
    'Planck (CMB)': dict(color='#2c7bb6', ls='-'),
    'SH0ES (Cepheids+SNe Ia)': dict(color='#d7191c', ls='--'),
    'JWST (Cepheids)': dict(color='#fdae61', ls='-.'),
    'DESI (BAO)': dict(color='#1a9641', ls=':'),
}

for label, res in results.items():
    Sigma_cr = res['Sigma_cr']
    k_c = res['kappa_c'](R_arr, Sigma_cr)
    k_h = res['kappa_hi'](R_arr, Sigma_cr)
    k_l = res['kappa_lo'](R_arr, Sigma_cr)
    sty = styles[label]
    ax.fill_between(R_kpc_arr, k_l, k_h, alpha=0.1, color=sty['color'])
    ax.loglog(R_kpc_arr, k_c, color=sty['color'], ls=sty['ls'], lw=2.3,
              label=f"{label}, $H_0={res['H0']:.2f}$")

ax.axhline(1.0, color='gray', ls=':', lw=1.2, alpha=0.8, label=r'$\kappa=1$ (critical)')

# Key physical scales (using Planck as reference cosmology for annotation;
# note R500, R200, theta_E,cl are now computed self-consistently per cosmology,
# not fixed values from a different h)
ref = results['Planck (CMB)']
scale_colors = {
    'theta_E,G1': '#d7191c', 'theta_E,cl': '#fdae61',
    'R500': '#1a9641', 'R200': '#7b2d8b',
}
scale_labels = {
    'theta_E,G1': r'$\theta_{E,\mathrm{G1}}$', 'theta_E,cl': r'$\theta_{E,\mathrm{cl}}$',
    'R500': r'$R_{500}$', 'R200': r'$R_{200}$',
}
for key, col in scale_colors.items():
    R_kpc = ref['scale_radii'][key]
    k_val = ref['scale_kappa'][key]
    ax.axvline(R_kpc, color=col, ls='--', lw=1.3, alpha=0.8)
    ax.scatter([R_kpc], [k_val], color=col, s=90, zorder=5, edgecolors='white', lw=0.8)
    ax.text(R_kpc * 1.07, k_val * 1.4,
            f'{scale_labels[key]}\n' + r'$\kappa$=' + f'{k_val:.3f}\n$R$={R_kpc:.0f} kpc',
            color=col, fontsize=8, va='bottom')

# Image positions (Planck reference; values are essentially identical across cosmologies)
colors_img = {'A': '#e41a1c', 'B': '#ff7f00', 'C': '#4daf4a', 'D': '#377eb8', 'E': '#984ea3'}
for name, (R_kpc, k) in ref['img_kappa'].items():
    ax.scatter([R_kpc], [k], color=colors_img[name], s=160, zorder=6,
               edgecolors='black', lw=0.8, marker='D',
               label=f'Image {name}  (R={R_kpc:.0f} kpc, ' + r'$\kappa$=' + f'{k:.2f})')

# ax.axvspan(8, 37, alpha=0.07, color='red')

ax.set_xlabel('Projected radius $R$ from G1 [kpc]', fontsize=13)
ax.set_ylabel(r'NFW convergence $\kappa_\mathrm{NFW}(R)$', fontsize=13)
ax.set_title('Cluster NFW convergence — SN 2025wny image positions', fontsize=12)
ax.set_xlim(4, 2500)
ax.set_ylim(0.005, 4)
ax.legend(fontsize=8, loc='lower left', framealpha=0.9)
ax.grid(True, alpha=0.2, which='both')
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('nfw_kappa_4cosmo.pdf', bbox_inches='tight')
plt.savefig('nfw_kappa_4cosmo.png', dpi=150, bbox_inches='tight')
print("\nSaved.")
