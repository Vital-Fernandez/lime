from pathlib import Path
import numpy as np
import pytest
from matplotlib import pyplot as plt
import lime
from lime.fitting.ionic import opacity_profiles_computation     # ASSUMED location of the function


# Data for the tests
baseline_folder = Path(__file__).parent / 'baseline'
spec_address = baseline_folder/'NGC4861_rebinned_LymanAlphaCorrected_norm.txt'
bands_address = baseline_folder/'NGC4861_bands.txt'
lsf_address = baseline_folder/'NGC4861_hasp_lsf.txt'
voigtfit_frame_address = baseline_folder/'NGC4861_Voigtfit_lines_frame.txt'
conf_file_address = baseline_folder/'lime_tests.toml'

obj = 'NGC4861'
redshift = 0.002548
lsf_nsub = 6                                    # Spectrum rebinned x6 with respect to the LSF table pixels
cfg = lime.load_cfg(conf_file_address)
ionic_cfg = cfg['ionic_opacity'][obj]

vf_df = lime.load_frame(voigtfit_frame_address)
species = {'FeII': 'Fe2_1143A', 'SiII': 'Si2_1193A', 'SII': 'S2_1254A', 'CII': 'C2_1335A', 'CII*': 'C2*_1336A'}

# Tolerances with respect to VoigtFit (same data, LSF and nsub)
tol_logN = 0.02                                 # dex
tol_sigma = 1.0                                 # b and v_r within this many VoigtFit sigmas
tol_err_ratio = (0.8, 1.25)                     # LiMe/VoigtFit uncertainty ratio

# Plots with the opacity profiles: all of them draw in an input figure from the fitted spec.frame
plot_calls = {'spectrum': lambda spec, fig: spec.plot.spectrum(in_fig=fig, show_profiles=True),
              'grid': lambda spec, fig: spec.plot.grid(in_fig=fig, show_profiles=True),
              'bands': lambda spec, fig: spec.plot.bands('C2_1335A', in_fig=fig, show_profile=True)}
tol_profile = 1e-3                              # Normalized flux units (continuum = 1)


def ionic_fit(lsf_treatment=None, lsf_nsub=None):

    spec = lime.Spectrum.from_file(spec_address, instrument='text')
    bands_df = lime.load_frame(bands_address)
    spec.fit.ionic_opacity(bands_df, fit_cfg=ionic_cfg['LiMeAbs']['fit_cfg'],
                           lsf_treatment=lsf_treatment, lsf_nsub=lsf_nsub)
    # spec.plot.spectrum()
    print(f'RESULT')
    print(list(spec.fit.ionic.components))

    return spec


@pytest.fixture(scope='module')
def spec_lsf():
    return ionic_fit(lsf_address, lsf_nsub)


@pytest.fixture(scope='module')
def spec_no_lsf():
    return ionic_fit()


# LSF sampling

def test_lsf_sampling(spec_lsf):

    assert spec_lsf.lsf.nsub == lsf_nsub
    assert spec_lsf.lsf.kernel.shape[0] == 321

    # With nsub=1 the 9.6 A kernel padding merged the SII 1254 and 1260 regions (n_pixels = 40 + 55 = 95)
    assert spec_lsf.frame.loc['S2_1254A', 'n_pixels'] == 40
    assert spec_lsf.frame.loc['S2_1260A', 'n_pixels'] == 55


def test_fit_quality(spec_lsf):

    output = spec_lsf.fit.ionic.output
    assert output.success and output.errorbars
    assert output.ndata == 259
    assert output.redchi < 2.0
    assert np.all(spec_lsf.frame.observations == 'no')


# Comparison with VoigtFit

def test_column_densities(spec_lsf):

    for ion, line in species.items():
        logN, logN_vf = spec_lsf.frame.at[line, 'logN'], vf_df.at[line, 'logN']
        assert np.isclose(logN, logN_vf, atol=tol_logN), f'{ion}: LiMe {logN:.3f} vs VoigtFit {logN_vf:.3f}'


def test_doppler_parameter(spec_lsf):

    b, b_vf, b_err_vf = spec_lsf.frame.at['C2_1335A', 'b'], vf_df.at['C2_1335A', 'b'], vf_df.at['C2_1335A', 'b_err']
    assert abs(b - b_vf) < tol_sigma * b_err_vf


def test_velocity(spec_lsf):

    # LiMe applies a true convolution (flipped kernel): ~0.7 km/s from VoigtFit for the asymmetric COS LSF
    v_r, v_vf, v_err_vf = spec_lsf.frame.at['C2_1335A', 'v_r'], vf_df.at['C2_1335A', 'v_r'], vf_df.at['C2_1335A', 'v_r_err']
    assert abs(v_r - v_vf) < tol_sigma * v_err_vf


def test_uncertainties(spec_lsf):

    for param in ('logN_err', 'b_err', 'v_r_err'):
        ratio = spec_lsf.frame.loc[list(species.values()), param].to_numpy() / vf_df.loc[list(species.values()), param].to_numpy()
        assert np.all((ratio > tol_err_ratio[0]) & (ratio < tol_err_ratio[1])), f'{param}: {ratio}'


def test_ties(spec_lsf):

    # z and b of all the ions are tied to the CII component
    frame = spec_lsf.frame
    assert np.allclose(frame.z_line, frame.at['C2_1335A', 'z_line'])
    assert np.allclose(frame.b, frame.at['C2_1335A', 'b'])


# Fitting without the LSF

def test_no_lsf_bias(spec_lsf, spec_no_lsf):

    assert spec_no_lsf.lsf is None

    # The b absorbs the instrumental broadening
    assert spec_no_lsf.frame.at['C2_1335A', 'b'] > spec_lsf.frame.at['C2_1335A', 'b'] + 15

    # Saturated lines (tau0 ~ 3-4) are biased low, optically thin ones are not
    dlogN = spec_no_lsf.frame.logN - spec_lsf.frame.logN
    assert dlogN['Si2_1193A'] < -0.1 and dlogN['C2_1335A'] < -0.1
    assert abs(dlogN['S2_1254A']) < 0.05


# Opacity profiles in the plots

def drawn_profiles(fig, spec):

    """Model curves in a matplotlib figure as (observed wavelength, normalized flux) arrays.

    The lines which are not model profiles are discarded: the observed flux, the guides (constant x or y) and those
    outside the [0, 1] range of an absorption normalized flux."""

    wave, flux = spec.wave.data, spec.flux.data

    curves = []
    for ax in fig.axes:
        for line in ax.get_lines():
            x, y = np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)

            if (x.size < 3) or (x.size != y.size) or np.ptp(x) == 0 or np.ptp(y) == 0 or not np.all(np.isfinite(y)):
                continue
            if (y.min() < -tol_profile) or (y.max() > 1 + tol_profile):
                continue

            # Rest frame axis to the observed frame
            x = x * (1 + spec.redshift) if x.max() < wave[0] else x

            # The observed flux
            if np.allclose(y, np.interp(x, wave, flux), atol=1e-8):
                continue

            curves.append((x, y))

    return curves


def reference_profile(spec, x):

    # Normalized flux (all the transitions) for the spectrum interval of a curve
    wave = spec.wave.data
    idx_0, idx_f = np.searchsorted(wave, x[0], side='left'), np.searchsorted(wave, x[-1], side='right')
    _, _, total_arr = opacity_profiles_computation(spec.frame, wave, idx_0, idx_f, spec.units_wave, lsf=spec.lsf)

    return wave[idx_0:idx_f], total_arr


def profile_envelope(curves):

    # Lowest normalized flux at each wavelength: the total opacity profile (the transitions' individual fluxes are higher)
    envelope = {}
    for x, y in curves:
        for x_i, y_i in zip(np.round(x, 4), y):
            envelope[x_i] = min(y_i, envelope.get(x_i, np.inf))

    return envelope


@pytest.fixture(scope='module')
def figures(spec_lsf):

    figs = {}
    for kind, plot_call in plot_calls.items():
        figs[kind] = plt.figure()
        plot_call(spec_lsf, figs[kind])
        assert len(figs[kind].axes) > 0, f'plot.{kind} did not draw in the input figure'

    yield figs
    plt.close('all')


@pytest.mark.parametrize('kind', list(plot_calls))
def test_plot_profiles_match_computation(spec_lsf, figures, kind):

    curves = drawn_profiles(figures[kind], spec_lsf)
    assert len(curves) > 0, f'plot.{kind} does not have opacity profiles'

    # The curves sharing an interval (total and transitions) must include the computed total opacity profile
    intervals = {}
    for x, y in curves:
        intervals.setdefault((round(x[0], 4), round(x[-1], 4), x.size), []).append((x, y))

    for key, group in intervals.items():
        wave_ref, total_ref = reference_profile(spec_lsf, group[0][0])
        matches = [np.allclose(np.interp(x, wave_ref, total_ref), y, atol=tol_profile) for x, y in group]
        assert np.any(matches), f'plot.{kind}: no profile in the [{key[0]}, {key[1]}] A interval matches the computation'


def test_plot_profiles_same_between_plots(spec_lsf, figures):

    # The total opacity profile at the pixels shared by the plots must be the same
    envelopes = {kind: profile_envelope(drawn_profiles(fig, spec_lsf)) for kind, fig in figures.items()}

    kinds = list(envelopes)
    for i, kind_a in enumerate(kinds):
        for kind_b in kinds[i + 1:]:
            shared = np.array(sorted(set(envelopes[kind_a]) & set(envelopes[kind_b])))
            assert shared.size > 0, f'plot.{kind_a} and plot.{kind_b} do not have pixels in common'

            flux_a = np.array([envelopes[kind_a][x] for x in shared])
            flux_b = np.array([envelopes[kind_b][x] for x in shared])
            assert np.allclose(flux_a, flux_b, atol=tol_profile), \
                f'plot.{kind_a} and plot.{kind_b} differ by up to {np.abs(flux_a - flux_b).max():0.4f}'


def test_plot_profiles_include_lsf(spec_lsf, figures):

    # The drawn profiles must be the LSF convolved ones (the saturated lines are shallower without the convolution)
    curves = drawn_profiles(figures['spectrum'], spec_lsf)
    x_ref = max(curves, key=lambda curve: curve[0].size)[0]

    wave = spec_lsf.wave.data
    idx_0, idx_f = np.searchsorted(wave, x_ref[0], side='left'), np.searchsorted(wave, x_ref[-1], side='right')
    _, _, flux_lsf = opacity_profiles_computation(spec_lsf.frame, wave, idx_0, idx_f, spec_lsf.units_wave, lsf=spec_lsf.lsf)
    _, _, flux_no_lsf = opacity_profiles_computation(spec_lsf.frame, wave, idx_0, idx_f, spec_lsf.units_wave, lsf=None)

    envelope = profile_envelope(curves)
    x_pix = np.round(wave[idx_0:idx_f], 4)
    drawn = np.array([envelope.get(x, np.nan) for x in x_pix])
    idcs = np.isfinite(drawn)

    assert idcs.sum() > 0
    assert np.allclose(drawn[idcs], flux_lsf[idcs], atol=tol_profile)
    assert np.abs(flux_lsf - flux_no_lsf).max() > 0.01        # The test is sensitive to the LSF