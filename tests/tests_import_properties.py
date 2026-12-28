import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lime
from lime.io import LiMe_Error
from lime.transitions import Line
from lime.workflow import import_line_properties

# Data for the tests
baseline_folder = Path(__file__).parent / 'baseline'
file_address = baseline_folder/'SHOC579_MANGA38-35.txt'
conf_file_address = baseline_folder/'lime_tests.toml'
bands_file_address = baseline_folder/'SHOC579_MANGA38-35_bands.txt'

redshift, norm_flux = 0.0475, 1e-17
wave_array, flux_array, err_array, pixel_mask = np.loadtxt(file_address, unpack=True)

cfg = lime.load_cfg(conf_file_address)

# Columns read by import_line_properties from a measurements log
log_columns = ['amp', 'amp_err', 'center', 'center_err', 'sigma', 'sigma_err', 'wavelength', 'profile']


def synthetic_log(norm=1.0, profile='g'):

    # De-normalized O3_5007A measurement (observed frame center) as stored in a lines frame
    row = [30.0 * norm, 3.0 * norm, 5006.77 * (1 + redshift), 0.1, 2.2, 0.2, 5006.77, profile]

    return pd.DataFrame([row], columns=log_columns, index=['O3_5007A'])


def new_spectrum():

    return lime.Spectrum(wave_array, flux_array, err_array, redshift=redshift, norm_flux=norm_flux,
                         pixel_mask=pixel_mask, id_label='SHOC579_Manga38-35')


def band_label(prefix):

    # Lines may be listed under a grouped label in the bands file (e.g. "O3_4959A_b")
    bands_df = lime.load_frame(bands_file_address)

    return bands_df.index[bands_df.index.str.startswith(prefix)][0]


def measure_parent(spec, parent='O3_4959A'):

    # In the baseline configuration O3_4959A is measured first and O3_5007A imports its kinematics
    spec.fit.frame(bands_file_address, cfg, obj_cfg_prefix='38-35', line_list=[band_label(parent)], progress_output=None)

    assert parent in spec.frame.index, f'{parent} was not measured from the bands entry "{band_label(parent)}"'

    return


class TestImportLineProperties:

    def test_blended_group(self):

        # Both parent and child in the same blend -> lmfit expressions in LiMe notation
        fit_cfg = {'O3_4959A_b': 'O3_4959A+O3_5007A',
                   'O3_4959A_kinem': 'O3_5007A',
                   'O3_4959A_flux': 'O3_5007A/3.0'}
        line = Line.from_transition('O3_4959A_b', fit_cfg=fit_cfg)

        import_line_properties(line, 1 + redshift, synthetic_log(), fit_cfg, norm_flux)

        factor = line.list_comps[0].wavelength / line.list_comps[1].wavelength
        assert fit_cfg['O3_4959A_center'] == {'expr': f'{factor:0.8f}*O3_5007A_center'}
        assert fit_cfg['O3_4959A_sigma'] == {'expr': f'{factor:0.8f}*O3_5007A_sigma'}
        assert fit_cfg['O3_4959A_amp'] == {'expr': 'O3_5007A_amp/3.0', 'min': -np.inf, 'max': np.inf}

        # No fixed values nor error entries in this branch
        assert 'O3_4959A_amp_err' not in fit_cfg
        assert 'O3_4959A_center_err' not in fit_cfg

        return

    def test_from_previous_measurement(self):

        # Parent in the log -> fixed values, log amplitude converted to the normalized units of the fit
        log = synthetic_log(norm=norm_flux)
        fit_cfg = {'O3_4959A_kinem': 'O3_5007A', 'O3_4959A_flux': '0.5*O3_5007A/1.5'}
        line = Line.from_transition('O3_4959A')

        import_line_properties(line, 1 + redshift, log, fit_cfg, norm_flux)

        wave_ratio = line.wavelength / log.loc['O3_5007A', 'wavelength']

        # Kinematics in the rest frame (define_param re-applies the redshift to the center)
        assert fit_cfg['O3_4959A_center'] == {'value': wave_ratio * 5006.77, 'vary': False}
        assert fit_cfg['O3_4959A_sigma'] == {'value': wave_ratio * 2.2, 'vary': False}
        assert np.isclose(fit_cfg['O3_4959A_center_err'], wave_ratio * 0.1)
        assert np.isclose(fit_cfg['O3_4959A_sigma_err'], wave_ratio * 0.2)

        # Amplitude: 30/3 in normalized units, error propagated through the expression
        amp_conf = fit_cfg['O3_4959A_amp']
        assert amp_conf['vary'] is False
        assert np.isclose(amp_conf['value'], 10.0)
        assert (amp_conf['min'], amp_conf['max']) == (-np.inf, np.inf)
        assert np.isclose(fit_cfg['O3_4959A_amp_err'], 1.0)

        return

    def test_norm_flux_none(self):

        # Without normalization the log amplitude is used as it is
        fit_cfg = {'O3_4959A_flux': 'O3_5007A/3.0'}
        import_line_properties(Line.from_transition('O3_4959A'), 1 + redshift, synthetic_log(), fit_cfg, None)

        assert np.isclose(fit_cfg['O3_4959A_amp']['value'], 10.0)

        return

    def test_longest_label_match(self):

        # "O3_5007A_k-1" must not be confused with "O3_5007A"
        log = synthetic_log()
        log.loc['O3_5007A_k-1'] = [12.0, 1.2, 5006.77 * (1 + redshift), 0.1, 5.0, 0.3, 5006.77, 'g']

        fit_cfg = {'O3_4959A_flux': 'O3_5007A_k-1/3.0'}
        import_line_properties(Line.from_transition('O3_4959A'), 1 + redshift, log, fit_cfg, None)

        assert np.isclose(fit_cfg['O3_4959A_amp']['value'], 4.0)
        assert np.isclose(fit_cfg['O3_4959A_amp_err'], 0.4)

        return

    def test_profile_restriction(self):

        # Amplitude export only for Gaussian and Lorentzian profiles
        fit_cfg = {'O3_4959A_flux': 'O3_5007A/3.0'}
        with pytest.raises(LiMe_Error):
            import_line_properties(Line.from_transition('O3_4959A'), 1 + redshift, synthetic_log(profile='v'),
                                   fit_cfg, None)

        fit_cfg = {'O3_4959A_p-e_flux': 'O3_5007A/3.0'}
        with pytest.raises(LiMe_Error):
            import_line_properties(Line.from_transition('O3_4959A_p-e'), 1 + redshift, synthetic_log(), fit_cfg, None)

        return

    def test_missing_parent(self, caplog):

        # Parent neither in the group nor measured before -> warning, parameters left free
        fit_cfg = {'O3_4959A_kinem': 'O3_4363A', 'O3_4959A_flux': 'O3_4363A/3.0'}

        with caplog.at_level(logging.WARNING, logger='LiMe'):
            import_line_properties(Line.from_transition('O3_4959A'), 1 + redshift, synthetic_log(), fit_cfg, None)

        assert 'O3_4959A_amp' not in fit_cfg
        assert 'O3_4959A_center' not in fit_cfg
        assert 'O3_4959A_sigma' not in fit_cfg
        assert sum('O3_4363A' in record.message for record in caplog.records) == 2

        return

    def test_bad_expression(self):

        fit_cfg = {'O3_4959A_flux': 'O3_5007A/'}
        with pytest.raises(LiMe_Error):
            import_line_properties(Line.from_transition('O3_4959A'), 1 + redshift, synthetic_log(), fit_cfg, None)

        return


class TestFittingWithImportedProperties:

    def test_doublet_from_previous_measurement(self):

        # Baseline order: O3_4959A first, O3_5007A components import their kinematics from it. Add the amplitudes.
        spec = new_spectrum()
        measure_parent(spec)

        fit_cfg = deepcopy(cfg['38-35_line_fitting'])
        child_line = Line.from_transition(band_label('O3_5007A'), fit_cfg)
        pairs = [(comp.label, fit_cfg[f'{comp.label}_kinem']) for comp in child_line.list_comps
                 if f'{comp.label}_kinem' in fit_cfg]
        assert len(pairs) > 0

        for child_label, parent_label in pairs:
            assert parent_label in spec.frame.index
            fit_cfg[f'{child_label}_flux'] = f'{parent_label}*3.0'

        spec.fit.bands(child_line.label, bands_file_address, fit_cfg)

        for child_label, parent_label in pairs:
            parent, child = spec.frame.loc[parent_label], spec.frame.loc[child_label]
            wave_ratio = child.wavelength / parent.wavelength

            # Kinematics fixed from the parent (observed frame center) with their errors
            assert np.isclose(child.center, wave_ratio * parent.center)
            assert np.isclose(child.sigma, wave_ratio * parent.sigma)
            assert np.isclose(child.center_err, wave_ratio * parent.center_err)
            assert np.isclose(child.sigma_err, wave_ratio * parent.sigma_err)

            # Amplitude fixed from the parent, with its uncertainty
            assert np.isclose(child.amp, parent.amp * 3.0)
            assert np.isclose(child.amp_err, parent.amp_err * 3.0)

            # Gaussian flux follows F = sqrt(2 pi) * amp * sigma
            assert np.isclose(child.profile_flux, parent.profile_flux * wave_ratio * 3.0, rtol=0.02)
            assert np.isfinite(child.profile_flux_err) and (child.profile_flux_err > 0)
            assert np.isclose(child.profile_flux_err / child.profile_flux,
                              np.sqrt((child.amp_err / child.amp) ** 2 + (child.sigma_err / child.sigma) ** 2),
                              rtol=0.02)

        return

    def test_flux_only_from_previous_measurement(self):

        # Only the amplitude is imported (single line, no group), the kinematics remain free
        spec = new_spectrum()
        measure_parent(spec)
        spec.fit.bands('O3_5007A', bands_file_address, {'O3_5007A_flux': 'O3_4959A*3.0'})

        parent, child = spec.frame.loc['O3_4959A'], spec.frame.loc['O3_5007A']

        assert np.isclose(child.amp, parent.amp * 3.0)
        assert np.isclose(child.amp_err, parent.amp_err * 3.0)
        assert child.sigma_err > 0
        assert not np.isclose(child.sigma, child.wavelength / parent.wavelength * parent.sigma, rtol=1e-6)

        return

    def test_blended_components(self):

        # Tie the wide component to the narrow one inside the blend (same wavelength -> factor 1)
        spec = new_spectrum()
        fit_cfg = deepcopy(cfg['38-35_line_fitting'])
        fit_cfg['H1_4861A_k-1_kinem'] = 'H1_4861A'
        fit_cfg['H1_4861A_k-1_flux'] = 'H1_4861A/5.0'

        spec.fit.bands('H1_4861A_b', bands_file_address, fit_cfg)
        m = spec.fit.line.measurements
        params = spec.fit.profile.output.params

        # Configuration entries converted to lmfit expressions (the input dictionary itself is copied, not modified)
        assert 'H1_4861A_k-1_amp' not in fit_cfg or fit_cfg['H1_4861A_k-1_amp'].get('expr') != 'H1_4861A_amp/5.0'
        assert params['line1_amp'].expr == 'line0_amp/5.0'
        assert params['line1_center'].expr == '1.00000000*line0_center'
        assert params['line1_sigma'].expr == '1.00000000*line0_sigma'

        # Fit respects the ties and lmfit propagates the uncertainties through the expressions
        assert np.isclose(m.amp[1], m.amp[0] / 5.0)
        assert np.isclose(m.center[1], m.center[0])
        assert np.isclose(m.sigma[1], m.sigma[0])
        assert np.isclose(m.amp_err[1], m.amp_err[0] / 5.0)
        assert np.isclose(m.profile_flux[1], m.profile_flux[0] / 5.0, rtol=0.02)

        # The tied parameters appear with their LiMe labels in the report
        report = spec.fit.report(return_text=True)
        assert 'H1_4861A_k-1_amp' in report
        assert "== 'H1_4861A_amp/5.0'" in report

        return

    def test_original_frame_not_affected(self):

        # Importing properties for one line does not alter a previously measured one
        spec = new_spectrum()
        measure_parent(spec)
        parent_before = spec.frame.loc['O3_4959A'].copy()

        spec.fit.bands('O3_5007A', bands_file_address, {'O3_5007A_kinem': 'O3_4959A', 'O3_5007A_flux': 'O3_4959A*3.0'})

        pd.testing.assert_series_equal(parent_before, spec.frame.loc['O3_4959A'])

        return