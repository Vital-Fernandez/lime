"""
AbsorpFit Example.ipynb as a script, followed by the equivalent LiMe fit (Spectrum.fit.ionic_absorptions).

Data (CLASSY HST/COS co-added spectrum of J0934+5514 and its stellar continuum fit) are in the AbsorpFit repository:
https://github.com/sgazagnes/AbsorpFit  -> set DATA_DIR to the folder with LineModels.py, IonClass.py, linelist.csv
and the two .fits files.

Steps
    1. Continuum-divided, rest-frame spectrum (notebook cells 4-8).
    2. AbsorpFit fit (cells 11-37): H I, Si II and N I of the galaxy + Milky Way H I and Si II.
    3. LiMe fit: same atomic data, same fitting windows, same Gaussian LSF (FWHM = 105 km/s).
    4. Parameters table and comparison plot: both fits are run without and with the covering fraction
       (FCOV_CASES) and shown in two columns (left: fcov = 1, right: fcov fitted, with the fcov of each code in the title).

Run:  python absorpfit_example.py
Toggle what runs with the RUN_* flags below.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import matplotlib.pyplot as plt
from astropy.io import fits

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE                                   # AbsorpFit repository folder
OUT_DIR = HERE / 'absorpfit_example_output'
CFG_FILE =  './absorpfit_example_cfg.toml'

SPEC_FILE = '/home/vital/Downloads/hlsp_classy_hst_cos_j0934+5514_multi_v2_coadded.fits'
STELLAR_FILE = '/home/vital/Downloads/J0934+5514_SB99fit.fits'
REDSHIFT = 0.0025
FWHM_OBS = 105.0                                  # km/s, Table 3 in Berg+22
C_KMS = 299792.458

TIE_KINEMATICS = True                             # v(H I) = v(N I) = v(Si II), each b free (as AbsorpFit, see the .toml)
# Both fits are run twice and plotted side by side: tag -> fix_fcov (True: fcov = 1, False: one fcov shared by
# H I, Si II and N I in both codes). Left column = first entry, right column = second.
FCOV_CASES = {'nofcov': True, 'fcov': False}
FCOV_LINES = ['H1_1216A', 'Si2_1190A', 'N1_1200A']  # LiMe species with the covering fraction (fix_fcov = False)

# Line whose profiles are saved with Spectrum.save_spectrum (one file per case) and overplotted (None to skip)
PROFILE_LABEL = 'N1_1200A'



# AbsorpFit lines and masks (rest frame, notebook cells 18 and 23)
ABSORPFIT_LINES = ['HI1216', 'SiII1190', 'SiII1193', 'SiII1260', 'NI1199', 'NI1200.2', 'NI1200.7']
ABSORPFIT_MW_LINES = ['SiII1190', 'SiII1193', 'HI1216']
ABSORPFIT_MASKS = [[1185, 1195], [1199, 1202], [1207, 1210], [1214, 1240], [1258.5, 1261]]

# LiMe equivalents: AbsorpFit name -> LiMe label (lab rest wavelength, same for every origin -- the (1+z) factor is
# applied per-origin by LiMe itself, host at REDSHIFT and "MW" at z = 0 via its _REDSHIFT_DICT)
HOST_LINES = {'HI1216': 'H1_1216A', 'SiII1190': 'Si2_1190A', 'SiII1193': 'Si2_1193A',
              'SiII1260': 'Si2_1260A', 'NI1199': 'N1_1200A', 'NI1200.2': 'N1_1200.2A',
              'NI1200.7': 'N1_1201A'}

# Host lines with a Milky Way counterpart (notebook cell 35: SiII1190, SiII1193, HI1216)
MW_LINES = ['H1_1216A', 'Si2_1190A', 'Si2_1193A']

# Velocity half-width of each fitting window (band_vsigma, km/s) and n_sigma -> half-width = band_vsigma * n_sigma.
# These are a SYMMETRIC approximation of AbsorpFit's fixed, often-asymmetric pixel masks; the grouped lines
# (_b entries in the .toml) merge the per-component windows so the combined region covers every member.
BAND_VSIGMA = 100.0
BAND_NSIGMA = 4
MAP_BAND_VSIGMA = {'H1_1216A': 700.0,  # AbsorpFit: [1214, 1240] A, i.e. mostly the red damping wing
                   'Si2_1260A': 60.0}  # AbsorpFit: [1258.5, 1261] A, a narrow window


# ----------------------------------------------------------------------------------------------------------------------
# 1. Spectrum (notebook cells 4-8)
# ----------------------------------------------------------------------------------------------------------------------
def load_spectrum(continuum='regression'):

    """Rest-frame wavelength, continuum-divided flux and error arrays."""

    with fits.open(DATA_DIR/SPEC_FILE) as hdul:
        hrb = hdul[10].data     # Rest-frame, extinction-corrected, co-added, binned high-resolution spectrum
        wave, flux, err = (np.array(hrb[key], dtype=float) for key in ('WAVE', 'FLUX DENSITY', 'ERROR'))

    # Continuum from the stellar population fit (cell 6)
    if continuum == 'stellar':
        with fits.open(DATA_DIR/STELLAR_FILE) as hdul:
            stell_fit = scipy.signal.medfilt(np.array(hdul[1].data['fit'], dtype=float), 25)
            cont = hdul[1].data['norm'][0] * stell_fit

    # Continuum from a quadratic fit to the median-filtered flux (cell 8, the one used by the notebook fitting)
    else:
        flux_med = scipy.signal.medfilt(flux, 91)
        bad = np.isnan(wave) | np.isnan(flux_med) | (wave < 1230)
        cont = np.poly1d(np.polyfit(wave[~bad], flux_med[~bad], 2))(wave)

    wave, flux, err = wave, flux / cont, err / cont

    # Only the pixels with wavelength
    good = np.isfinite(wave)

    return wave[good], flux[good], err[good]


# ----------------------------------------------------------------------------------------------------------------------
# 2. AbsorpFit (notebook cells 11-37)
# ----------------------------------------------------------------------------------------------------------------------
def run_absorpfit(wave, flux, err, fix_fcov=True, tag=''):

    sys.path.insert(0, str(DATA_DIR))
    import LineModels as LM

    # LineModels reads 'linelist.csv' from the working directory
    cwd = Path.cwd()
    os.chdir(DATA_DIR)
    try:
        ctrl = LM.FitController(wave, flux, err, redshift=REDSHIFT, vdisp=FWHM_OBS/2.355)
        ctrl.include_lines(ABSORPFIT_LINES)

        # Parameter modifications (cell 20)
        ctrl.update_parameter('lognSiII', maxV=16)
        ctrl.update_parameter('lognNI', maxV=16)
        ctrl.update_parameter('bSiII', maxV=150, minV=1)
        ctrl.update_parameter('vHI', expr='vSiII')

        # Masks (cell 23) and MW lines (cell 35)
        ctrl.define_masks(ABSORPFIT_MASKS)
        ctrl.include_MW_lines(ABSORPFIT_MW_LINES)
        ctrl.update_parameter('vMWSiII', expr='vMWHI')

        # Kinematic ties (cell 37)
        ctrl.update_parameter('vHI', expr='vSiII')
        ctrl.update_parameter('vNI', expr='vSiII')
        if fix_fcov:
            for ion in ('HI', 'SiII', 'NI'):
                ctrl.update_parameter(f'fcov{ion}', value=1.0, vary=False)
        else:
            # One covering fraction for the three ions (as the single LiMe fcov parameter)
            ctrl.update_parameter('fcovNI', expr='fcovSiII')
            ctrl.update_parameter('fcovHI', expr='fcovSiII')

        ctrl.fit_model(method='leastsq')
        fig = ctrl.plot_spectra(masks=True, fit=True, fit_ion=True, fit_MW_ion=True)
        fig.savefig(OUT_DIR/f'absorpfit_fit_{tag}.png', dpi=100)
        plt.close('all')

    finally:
        os.chdir(cwd)

    # Fitted parameters: [value, uncertainty]
    results = {}
    for ion in ctrl.model.ions_list:
        results[ion.name] = dict(v=ion.v, b=ion.b, logN=ion.logn, fcov=ion.fcov)
    for ion in ctrl.model.ions_MW_list:
        results[f'MW{ion.name}'] = dict(v=ion.v, b=ion.b, logN=ion.logn, fcov=ion.fcov)

    return ctrl.model.fit, results


# ----------------------------------------------------------------------------------------------------------------------
# 3. LiMe
# ----------------------------------------------------------------------------------------------------------------------
def build_ref_bands():

    """Reference bands table in LiMe format from the AbsorpFit line list (lab/rest wavelengths, f and A only --
    the w1-w6 window is left for retrieve.lines_frame() to compute from band_vsigma/map_band_vsigma)."""

    linelist = pd.read_csv('/home/vital/Downloads/linelist.csv').set_index('Name')

    rows = {}
    for name, label in HOST_LINES.items():
        wave_0 = linelist.at[name, 'Wave']
        rows[label] = dict(particle=label.split('_')[0], wavelength=wave_0, wave_vac=wave_0, units_wave='Angstrom',
                           osc_str=linelist.at[name, 'f'], trans_prob=linelist.at[name, 'A'])

    return pd.DataFrame.from_dict(rows, orient='index')


def lime_bands(spec):

    """Bands table with the host galaxy and MW lines, grouped per the .toml "_b"/"grouped_lines" entries.

    retrieve.lines_frame() places each origin's components in its own rest frame (host at REDSHIFT, "MW" at
    z = 0 via its internal _REDSHIFT_DICT), computes a band_vsigma/map_band_vsigma velocity window per line, and
    then -- because fit_cfg/grouped_lines name the "_b" keys from the .toml -- merges the windows of the
    components listed in each "_b" string into one combined row (e.g. "H1_1216A_b" covers both the host and
    MW H I 1216 components in a single fitting region).
    """

    bands = spec.retrieve.lines_frame(adjust_central_band=True, band_vsigma=BAND_VSIGMA, n_sigma=BAND_NSIGMA,
                                      map_band_vsigma=MAP_BAND_VSIGMA, instrumental_correction=True,
                                      fit_cfg=CFG_FILE, grouped_lines=None,  # grouped_lines also live in the .toml
                                      map_origin={'none': {'line_list': list(HOST_LINES.values())},
                                                  'MW': {'line_list': list(MW_LINES)}})

    return bands


def run_lime(wave, flux, err, fix_fcov=True, tag=''):

    import lime

    # Observed-frame spectrum: host lines at lambda_0 * (1 + z) and MW lines at lambda_0 (origin "MW", z = 0)
    spec = lime.Spectrum(wave * (1 + REDSHIFT), flux, err, redshift=REDSHIFT, norm_flux=1.0)

    bands = lime_bands(spec)
    # Diagnostic: check the grouped windows (w3/w4, rest frame) before trusting the fit -- in particular, that
    # H1_1216A_b's window is wide enough to cover both the host and MW components (see the .toml comment on
    # AbsorpFit's asymmetric H I 1216 mask).
    diag_cols = [c for c in ('wavelength', 'origin', 'group_label', 'w3', 'w4', 'osc_str', 'trans_prob')
                if c in bands.columns]
    print('\nLiMe bands:\n', bands[diag_cols].to_string())

    # Gaussian LSF with the instrument FWHM (AbsorpFit vdisp = FWHM/2.355)
    spec.fit.ionic_opacity(bands, fit_cfg=CFG_FILE, lsf_treatment={'fwhm': FWHM_OBS}, lsf_nsub=1,
                           fcov_lines=None if fix_fcov else FCOV_LINES,
                           err_from_bands=False, obj_cfg_prefix='tied' if TIE_KINEMATICS else None)
    print(spec.fit.ionic_report(return_text=True))
    # spec.plot.spectrum()
    # spec.plot.grid()
    # spec.plot.bands('N1_1200A')

    if PROFILE_LABEL is not None:
        spec.save_spectrum(f'./{PROFILE_LABEL}_profile_{tag}.txt', line_label=PROFILE_LABEL, split_components=False)
    spec.save_frame(f'./10_absobfit_comparison_{tag}.txt')

    return spec


# ----------------------------------------------------------------------------------------------------------------------
# 4. Comparison
# ----------------------------------------------------------------------------------------------------------------------
def compare_parameters(absorpfit_res, spec, fix_fcov=True, tag=''):

    # AbsorpFit ion -> LiMe row (first transition of the component)
    lime_rows = {'HI': 'H1_1216A', 'SiII': 'Si2_1190A', 'NI': 'N1_1200A',
                 'MWHI': 'H1_1216A_o-MW', 'MWSiII': 'Si2_1190A_o-MW'}

    table = []
    for ion, label in lime_rows.items():
        if (ion not in absorpfit_res) or (label not in spec.frame.index):
            continue
        row, af = spec.frame.loc[label], absorpfit_res[ion]

        # Velocity: host relative to the systemic redshift, MW relative to z = 0 (AbsorpFit vMW)
        if ion.startswith('MW'):
            v_lime, v_err = C_KMS * row.z_line, C_KMS * row.z_line_err
        else:
            v_lime, v_err = row.v_r, row.v_r_err

        # Covering fraction (1 for the fully covered LiMe components)
        fcov_lime, fcov_lime_err = (row.fcov, row.fcov_err) if np.isfinite(row.get('fcov', np.nan)) else (1.0, np.nan)

        table.append([ion, af['v'][0], af['v'][1], v_lime, v_err, af['b'][0], af['b'][1], row.b, row.b_err,
                      af['logN'][0], af['logN'][1], row.logN, row.logN_err,
                      af['fcov'][0], af['fcov'][1], fcov_lime, fcov_lime_err])

    cols = ['ion', 'v_AF', 'v_AF_err', 'v_LiMe', 'v_LiMe_err', 'b_AF', 'b_AF_err', 'b_LiMe', 'b_LiMe_err',
            'logN_AF', 'logN_AF_err', 'logN_LiMe', 'logN_LiMe_err', 'fcov_AF', 'fcov_AF_err', 'fcov_LiMe',
            'fcov_LiMe_err']
    df = pd.DataFrame(table, columns=cols).set_index('ion')
    print(f'\nAbsorpFit vs LiMe, {tag} (v, b in km/s):\n', df.round(3).to_string())
    df.to_csv(OUT_DIR/f'comparison_{tag}.csv')

    if not fix_fcov:
        print('\nNote: AbsorpFit applies fcov per line after the convolution, LiMe once for all the covered gas before '
              'it. The models differ where lines overlap (N I triplet, Si II 1190/1193 host + MW)')

    return df


def load_saved_profiles(fname):

    """Rest-frame wavelength and profile columns from a file written by Spectrum.save_spectrum (line_label given)."""

    data = np.genfromtxt(fname, names=True)
    names = [name for name in data.dtype.names if name not in ('wave', 'flux', 'err_flux', 'pixel_mask')]

    return data['wave'] / (1 + REDSHIFT), {name: data[name] for name in names}


def _fmt_fcov(value, err):

    """'0.812 +/- 0.034' (error omitted if not available)"""

    if value is None or not np.isfinite(value):
        return 'n/a'
    return f'{value:.3f}' + (f' $\\pm$ {err:.3f}' if (err is not None and np.isfinite(err)) else '')


def fcov_title(case):

    """Column title with the covering fraction predicted by each library (Si II row, shared by all the species)"""

    if case['fix_fcov']:
        return r'Without $f_{cov}$ ($f_{cov}$ = 1)'

    af_val = af_err = lime_val = lime_err = None
    if case['res_af'] is not None:
        af_val, af_err = case['res_af']['SiII']['fcov']
    if case['spec'] is not None and 'Si2_1190A' in case['spec'].frame.index:
        row = case['spec'].frame.loc['Si2_1190A']
        lime_val, lime_err = row.get('fcov', np.nan), row.get('fcov_err', np.nan)

    return (r'With $f_{cov}$' + f'\nAbsorpFit: {_fmt_fcov(af_val, af_err)}  |  LiMe: {_fmt_fcov(lime_val, lime_err)}')


def plot_column(axes, wave, case, saved_list):

    """Fit regions of one case (data, LiMe model, AbsorpFit model, saved profiles) in a column of axes"""

    regions = case['spec'].fit.ionic.regions
    absorpfit_model = case['fit_af']

    for ax, region in zip(axes, regions):
        wave_rest = region.wave / (1 + REDSHIFT)
        ax.step(wave_rest, region.flux, where='mid', c='k', label='Data')
        ax.step(wave_rest, np.where(region.mask, region.model, np.nan), where='mid', c='tab:red', label='LiMe')
        if absorpfit_model is not None:
            idcs = (wave >= wave_rest[0]) & (wave <= wave_rest[-1])
            ax.step(wave[idcs], absorpfit_model[idcs], where='mid', c='tab:blue', ls='--', label='AbsorpFit')

        # Saved profiles which fall within the region
        text_list = []
        for name, wave_saved, prof_saved, total_check in saved_list:
            idcs = (wave_saved >= wave_rest[0]) & (wave_saved <= wave_rest[-1])
            if idcs.sum() > 1:
                ax.step(wave_saved[idcs], prof_saved[idcs], where='mid', c='tab:green', ls=':', lw=2,
                        label=f'{name} (save_spectrum)')

                # Compare the total saved profile with the fit model in the region pixels it covers
                if total_check:
                    saved_i = np.interp(wave_rest, wave_saved, prof_saved, left=np.nan, right=np.nan)
                    idcs_cmp = region.mask & np.isfinite(saved_i) & np.isfinite(region.model)
                    if idcs_cmp.any():
                        diff = saved_i[idcs_cmp] - region.model[idcs_cmp]
                        text_list.append(f'{name}: save_spectrum - fit model\n'
                                         f'max|$\\Delta$| = {np.abs(diff).max():.2e}, rms = {np.sqrt(np.mean(diff**2)):.2e} '
                                         f'({idcs_cmp.sum()} px)')
                        print(text_list[-1].replace('\n', ' | '))

        if text_list:
            ax.text(0.02, 0.05, '\n'.join(text_list), transform=ax.transAxes, fontsize=7, va='bottom',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.set_ylim(0, 1.5)

    axes[-1].set_xlabel(r'Rest-frame wavelength ($\AA$)')


def plot_comparison(wave, cases):

    """Two columns: left = first case (no covering fraction), right = second case (with it). Each case is a dict with
    the keys fix_fcov, fit_af, res_af, spec and profile_file."""

    n_rows = max(len(case['spec'].fit.ionic.regions) for case in cases.values())
    fig, axes = plt.subplots(n_rows, len(cases), figsize=(7 * len(cases), 2.8 * n_rows), squeeze=False, sharey=True)

    for col, case in enumerate(cases.values()):

        # Profiles saved by Spectrum.save_spectrum (observed-frame wavelengths, continuum = 1)
        saved_list = []
        fname = case.get('profile_file')
        if fname is not None:
            if Path(fname).is_file():
                wave_saved, profiles = load_saved_profiles(fname)
                saved_list = [(name, wave_saved, arr, len(profiles) == 1) for name, arr in profiles.items()]
            else:
                print(f'Profile file not found: {fname}')

        n_reg = len(case['spec'].fit.ionic.regions)
        plot_column(axes[:n_reg, col], wave, case, saved_list)
        for ax in axes[n_reg:, col]:
            ax.set_visible(False)

        axes[0, col].set_title(fcov_title(case), fontsize=10)

    for ax in axes[:, 0]:
        ax.set_ylabel('Normalized flux')
    axes[0, 0].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR/'comparison.png', dpi=100)
    # plt.close(fig)
    plt.show()

# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':

    # What to run
    CONTINUUM = 'regression'  # 'regression' or 'stellar' (load_spectrum)
    RUN_ABSORPFIT = True
    RUN_LIME = True
    RUN_COMPARISON = True  # needs RUN_ABSORPFIT and RUN_LIME
    RUN_PLOT = True  # needs RUN_LIME

    OUT_DIR.mkdir(exist_ok=True)
    wave_arr, flux_arr, err_arr = load_spectrum(CONTINUUM)

    cases = {}
    for tag_i, fix_i in FCOV_CASES.items():

        fit_af, res_af = run_absorpfit(wave_arr, flux_arr, err_arr, fix_i, tag_i) if RUN_ABSORPFIT else (None, None)
        spec_lime = run_lime(wave_arr, flux_arr, err_arr, fix_i, tag_i) if RUN_LIME else None

        if RUN_COMPARISON and (res_af is not None) and (spec_lime is not None):
            compare_parameters(res_af, spec_lime, fix_i, tag_i)

        if spec_lime is not None:
            profile_file = f'./{PROFILE_LABEL}_profile_{tag_i}.txt' if PROFILE_LABEL is not None else None
            cases[tag_i] = dict(fix_fcov=fix_i, fit_af=fit_af, res_af=res_af, spec=spec_lime, profile_file=profile_file)

    if RUN_PLOT and cases:
        plot_comparison(wave_arr, cases)

    print(f'\nOutputs in {OUT_DIR}')