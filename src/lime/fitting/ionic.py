import logging
import re
import warnings
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from lmfit import Parameters, Minimizer, fit_report

from lime.io import LiMe_Error, check_fit_conf, deep_dict_update, lime_cfg
from lime.tools import au, LSF, check_lsf_type, check_file_dataframe, empty_frame
from lime.transitions import Line
from lime.fitting.lines import c_KMpS, _VERBOSE_WARNINGS
from lime.fitting.formulae import voigt_tau

_logger = logging.getLogger('LiMe')

# Starting values for ions missing in the lime.toml [voigt_default_params]
_DEFAULT_B = 10.0
_DEFAULT_LOGN = 14.0

# Column density below which a fitted component is considered undetected (its logN runs away)
_LOGN_UNDETECTED = 6.0

# Default configuration for the ionic components parameters
_Z_ION_PAR = dict(value=None, min=-np.inf, max=np.inf, vary=True, expr=None)
_B_ION_PAR = dict(value=None, min=0, max=np.inf, vary=True, expr=None)
_LOGN_ION_PAR = dict(value=None, min=-np.inf, max=np.inf, vary=True, expr=None)

# Components configuration: orig.<origin>.<entry>, orig.<origin>.k-N.<entry>, orig.<origin>.k-N.<ion>.<entry>
_ORIG_TABLE = 'orig'
_ORIG_ENTRIES = ('z', 'b', 'logN', 'var_z', 'var_b', 'var_N', 'kinem')
_TIED_PARAMS = ('z', 'b')
_VARY_KEYS = {'z': 'var_z', 'b': 'var_b', 'logN': 'var_N'}
_KINEM_TABLE = re.compile(r'^k-(\d+)$')
_OLD_TIE_KEY = re.compile(r'^k-(\d+)_tie$')
_PARTICLE_KEY = re.compile(r'^[A-Z][a-z]?\d+\*?$')    # LiMe particle notation: H1, Si2, C2* (fine structure)

# Particles computed in all the regions to include their damping wings
_WING_PARTICLES = ('H1',)

# Covering fraction: one parameter per fit for the species of the "fcov_lines" (configuration: fcov, var_fcov)
_FCOV_NAME = 'fcov'
_FCOV_KEYS = ('fcov', 'var_fcov')
_DEFAULT_FCOV = 0.9

# Opacity frame columns to reconstruct the absorption profiles (same order as the voigt_tau arguments)
_OPACITY_PROFILE_COLUMNS = ('osc_str', 'trans_prob', 'z_line', 'b', 'logN')


def origin_key(line):

    origin = line.origin
    if (origin is None) or (isinstance(origin, float) and np.isnan(origin)):
        origin = 'none'

    return origin


def is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def check_orig_entries(entries, path):

    """
    Check the entries of one "orig" configuration level and expand the "kinem" entry into its "z" and "b" ties.

    The values are starting values (numbers), ties to the component of a parent line (line labels) or "false" to
    cancel a tie and use the default starting value. The "kinem" entry ties both "z" and "b" and it cannot disagree
    with a "z" or "b" entry at the same level.
    """

    output = {}
    for key, value in entries.items():

        # The covering fraction is one parameter per fit
        if key in _FCOV_KEYS:
            raise LiMe_Error(f'The configuration entry "{path}.{key}" is not valid. The covering fraction is a single '
                             f'parameter for the species of the "fcov_lines" argument: please use the "{key}" entry '
                             f'at the top of the fitting configuration section')

        # Recognized entries
        if key not in _ORIG_ENTRIES:
            raise LiMe_Error(f'The configuration entry "{path}.{key}" is not recognized. '
                             f'Please use: {", ".join(_ORIG_ENTRIES)}')

        # Quoted numbers are read as line labels
        if isinstance(value, str):
            try:
                float(value)
                raise LiMe_Error(f'The configuration entry "{path}.{key} = "{value}"" is a string. Please remove the '
                                 f'quotes for a starting value or use a line label to tie the parameter')
            except ValueError:
                pass

        # Check the value types
        if key in _TIED_PARAMS:
            valid, expected = is_number(value) or isinstance(value, str) or (value is False), \
                              'a number (starting value), a line label (tie) or false (no tie)'
        elif key == 'kinem':
            valid, expected = isinstance(value, str) or (value is False), 'a line label (tie z and b) or false (no tie)'
        elif key == 'logN':
            valid, expected = is_number(value), 'a number (the column density cannot be tied)'
        else:
            valid, expected = isinstance(value, (bool, np.bool_)), 'true or false'

        if not valid:
            raise LiMe_Error(f'The configuration entry "{path}.{key} = {value}" must be {expected}')

        output[key] = value

    # Expand the kinem entry into the z and b ties
    if 'kinem' in output:
        kinem_value = output.pop('kinem')
        for param in _TIED_PARAMS:
            if param in output:
                param_value = output[param]
                conflict = (param_value != kinem_value) if isinstance(kinem_value, str) else isinstance(param_value, str)
                if conflict:
                    raise LiMe_Error(f'The configuration entries "{path}.kinem = {kinem_value}" and "{path}.{param} = '
                                     f'{param_value}" are contradictory. Please keep only one of them')
            else:
                output[param] = kinem_value

    return output


def parse_orig_conf(fit_cfg):

    """
    Read the "orig" table of the fitting configuration with the ionic components parameters.

    There are three levels with increasing priority:

    .. code-block:: toml

       orig.MW.var_b = false              # 1. All the MW components
       orig.MW.k-0.z = "H1_1216A_o-MW"    # 2. The kinematic component 0 of all the MW ions
       orig.MW.k-0.H1.logN = 20.5         # 3. The kinematic component 0 of the MW H1

    The ions use the LiMe particle notation (H1, Si2, "C2*"). The ties (line labels) are only accepted at the
    kinematic component levels (2 and 3).

    Returns
    -------
    dict
        ``{origin: {"entries": {...}, "kinem": {N: {"entries": {...}, "ions": {ion: {...}}}}}}``
    """

    # Previous "kinem" notation
    if isinstance(fit_cfg.get('kinem'), dict):
        raise LiMe_Error('The "kinem" table of the ionic absorptions configuration has been replaced by "orig" with the '
                         'levels: orig.<origin>.<entry>, orig.<origin>.k-N.<entry> and orig.<origin>.k-N.<ion>.<entry>. '
                         'For example: "kinem.MW.HI.logN = 20" -> "orig.MW.k-0.H1.logN = 20" and '
                         '"kinem.none.k-0_tie = "C2_1335A"" -> "orig.none.k-0.kinem = "C2_1335A""')

    orig_cfg = fit_cfg.get(_ORIG_TABLE, {})
    if not isinstance(orig_cfg, dict):
        raise LiMe_Error(f'The "{_ORIG_TABLE}" configuration entry must be a table: {_ORIG_TABLE}.<origin>.<entry>')

    conf = {}
    for origin, origin_cfg in orig_cfg.items():

        path = f'{_ORIG_TABLE}.{origin}'
        if origin in _FCOV_KEYS:
            check_orig_entries({origin: origin_cfg}, _ORIG_TABLE)
        if not isinstance(origin_cfg, dict):
            raise LiMe_Error(f'The configuration entry "{path}" must be a table: {path}.<entry> or {path}.k-N.<entry>')

        origin_entries, kinem_conf = {}, {}
        for key, value in origin_cfg.items():

            # Kinematic component table
            kinem_match = _KINEM_TABLE.match(key)
            if kinem_match is not None:
                if not isinstance(value, dict):
                    raise LiMe_Error(f'The configuration entry "{path}.{key}" must be a table: {path}.{key}.<entry> or '
                                     f'{path}.{key}.<ion>.<entry>')
                kinem_conf[int(kinem_match.group(1))] = parse_kinem_table(value, f'{path}.{key}')

            # Previous tie notation
            elif _OLD_TIE_KEY.match(key) is not None:
                raise LiMe_Error(f'The "{path}.{key}" notation has been replaced by '
                                 f'"{path}.k-{_OLD_TIE_KEY.match(key).group(1)}.kinem"')

            # The ions are configured per kinematic component
            elif isinstance(value, dict):
                raise LiMe_Error(f'The configuration entry "{path}.{key}" is not a kinematic component table (k-N). The '
                                 f'ion entries are specified per kinematic component: "{path}.k-0.{key}.<entry>"')

            else:
                origin_entries[key] = value

        # No ties at the origin level (they would tie the kinematic components of the same ion)
        origin_entries = check_orig_entries(origin_entries, path)
        tied = [param for param in _TIED_PARAMS if isinstance(origin_entries.get(param), str)]
        if len(tied) > 0:
            raise LiMe_Error(f'The ties are not accepted at the origin level ("{path}": {", ".join(tied)}). Please '
                             f'specify them per kinematic component: "{path}.k-N.kinem", "{path}.k-N.z" or '
                             f'"{path}.k-N.b"')

        conf[origin] = {'entries': origin_entries, 'kinem': kinem_conf}

    return conf


def parse_kinem_table(kinem_cfg, path):

    # Entries for all the ions (scalars) and for each ion (tables)
    entries, ions = {}, {}
    for key, value in kinem_cfg.items():

        if isinstance(value, dict):

            # Ions in LiMe particle notation (Si2 not SiII)
            if _PARTICLE_KEY.match(key) is None:
                raise LiMe_Error(f'The configuration entry "{path}.{key}" is not a LiMe particle. Please use the '
                                 f'particle notation (for example, "SiII" -> "Si2", "HI" -> "H1", "CIIa" -> "C2*")')

            # No deeper levels
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, dict):
                    raise LiMe_Error(f'The configuration entry "{path}.{key}.{sub_key}" is not valid. The ion entries '
                                     f'cannot include tables: {path}.{key}.<entry>')

            ions[key] = check_orig_entries(value, f'{path}.{key}')

        else:
            entries[key] = value

    return {'entries': check_orig_entries(entries, path), 'ions': ions}


def orig_param_conf(orig_conf, ion, origin, kinem):

    """
    Configuration of an ionic component from the parsed "orig" entries with increasing priority:
    origin < kinematic component < ion kinematic component.
    """

    origin_conf = orig_conf.get(origin)
    if origin_conf is None:
        return {}

    comp_conf = {**origin_conf['entries']}
    kinem_conf = origin_conf['kinem'].get(kinem)
    if kinem_conf is not None:
        comp_conf.update(kinem_conf['entries'])
        comp_conf.update(kinem_conf['ions'].get(ion, {}))

    return comp_conf


def band_pixel_error(wave_arr, flux_arr, idcs_cont, min_pixels=3):

    # Linear fit to the adjacent continua and standard deviation of its residuals (as LiMe err_from_bands)
    x_cont, y_cont = wave_arr[idcs_cont], flux_arr[idcs_cont]
    if x_cont.size < min_pixels:
        return None

    m_cont, n_cont = np.polyfit(x_cont, y_cont, 1)

    return np.std(y_cont - (m_cont * x_cont + n_cont), ddof=2)


def lsf_convolution_matrix(lsf, wave_arr, width_arr):

    """
    Sparse matrix with the LSF convolution and pixel integration of a model evaluated on a sub-pixel grid.

    The model is computed on ``lsf.nsub`` sub-pixels per data pixel, extended beyond the region limits by the kernel
    half-width. Each output sub-pixel is convolved with the LSF at its wavelength (per-pixel kernel, flipped so
    asymmetric kernels act as a true convolution) and the sub-pixels are averaged into the data pixels. Since the LSF does
    not change during the fitting the matrix is computed only once.

    Parameters
    ----------
    lsf : LSF
        Instrument line spread function.
    wave_arr : numpy.ndarray
        Wavelength of the data pixels in Angstroms.
    width_arr : numpy.ndarray
        Width of the data pixels in Angstroms.

    Returns
    -------
    sub_wave : numpy.ndarray
        Model sub-pixel grid in Angstroms.
    conv_matrix : scipy.sparse.csr_matrix
        Matrix with shape ``(wave_arr.size, sub_wave.size)`` such that ``model_pixels = conv_matrix @ model_sub``.
    """

    nsub, n_samples = lsf.nsub, lsf.kernel.shape[0]
    half_kernel = n_samples // 2

    # Extend the data grid by the kernel half-width (in data pixels)
    n_ext = int(np.ceil(half_kernel / nsub)) + 1
    ext_blue = wave_arr[0] - width_arr[0] * np.arange(n_ext, 0, -1)
    ext_red = wave_arr[-1] + width_arr[-1] * np.arange(1, n_ext + 1)
    pixel_wave = np.concatenate([ext_blue, wave_arr, ext_red])
    pixel_width = np.concatenate([np.full(n_ext, width_arr[0]), width_arr, np.full(n_ext, width_arr[-1])])

    # Sub-pixel centers
    sub_offsets = (np.arange(nsub) + 0.5) / nsub - 0.5
    sub_wave = (pixel_wave[:, None] + sub_offsets[None, :] * pixel_width[:, None]).ravel()

    # Kernels for the sub-pixels within the data pixels
    idcs_out = n_ext * nsub + np.arange(wave_arr.size * nsub)
    kernel_arr = lsf(sub_wave[idcs_out])

    # Output sub-pixel i collects the model at i - (j - half_kernel) with weight kernel_i[j] (true convolution)
    rows = np.repeat(np.arange(idcs_out.size) // nsub, n_samples)
    cols = (idcs_out[:, None] - (np.arange(n_samples)[None, :] - half_kernel)).ravel()
    conv_matrix = csr_matrix((kernel_arr.ravel() / nsub, (rows, cols)), shape=(wave_arr.size, sub_wave.size))

    return sub_wave, conv_matrix


def param_value_err(params, name):

    # Recover the parameter value and its uncertainty (nan if not available)
    param = params[name]
    param_err = np.nan if param.stderr is None else param.stderr

    # Check for negative -0.0 # FIXME -0.0 error
    if np.signbit(param_err):
        param_err = np.nan

    return param.value, param_err


def opacity_profiles_computation(frame, wave_arr, idx_0, idx_f, units_wave, lsf=None, wing_particles=_WING_PARTICLES):

    """
    Normalized flux (continuum = 1) of the ionic absorptions in an opacity lines frame for a spectrum interval.

    The optical depth is computed from the frame measurements (``wavelength``, ``osc_str``, ``trans_prob``,
    ``z_line``, ``b`` and ``logN``) as in the fitting: the interval includes the transitions whose center is within
    its limits plus those from the ``wing_particles`` (H I damping wings). If an LSF is provided, exp(-tau) is
    computed on its sub-pixel grid, convolved and integrated in the pixels. Otherwise, it is evaluated at the pixel
    centers.

    The transitions with a finite ``fcov`` (covering fraction) share one partial coverage term per ``fcov`` value:
    ``exp(-tau_rest) * (1 - fcov + fcov * exp(-tau_cov))``. Frames without the ``fcov`` column are fully covered.

    Parameters
    ----------
    frame : pandas.DataFrame
        Lines frame with the ionic absorptions measurements (``kind = "opacity"``).
    wave_arr : numpy.ndarray
        Observed wavelength array of the spectrum.
    idx_0, idx_f : int
        Indexes of the spectrum interval (``wave_arr[idx_0:idx_f]``).
    units_wave : str or astropy.units.Unit
        Units of the spectrum wavelength array and the frame ``wavelength`` column.
    lsf : lime.tools.LSF, optional
        Instrument line spread function (in the observed frame). Default is ``None`` (no instrumental broadening).
    wing_particles : tuple, optional
        Particles whose transitions are included in every interval. Default is ``("H1",)``.

    Returns
    -------
    comp_labels : list
        Labels of the transitions with their center in the interval.
    comps_arr : numpy.ndarray
        Normalized flux of each of these transitions with shape ``(len(comp_labels), idx_f - idx_0)``.
    total_arr : numpy.ndarray
        Normalized flux from all the transitions in the interval.
    """

    # Check the frame has the profile parameters
    missing = [column for column in ('wavelength',) + _OPACITY_PROFILE_COLUMNS if column not in frame.columns]
    if len(missing) > 0:
        raise LiMe_Error(f'The lines frame does not have the columns to compute the opacity profiles: '
                         f'{", ".join(missing)}')

    # Observation in Angstroms
    wave_factor = au.Unit(units_wave).to(au.AA)
    wave_arr = np.asarray(wave_arr, dtype=float) * wave_factor
    idcs = slice(idx_0, idx_f)

    # Model grid: the pixel centers or the LSF sub-pixels
    if lsf is None:
        sub_wave, matrix = wave_arr[idcs], None
    else:
        sub_wave, matrix = lsf_convolution_matrix(lsf, wave_arr[idcs], np.gradient(wave_arr)[idcs])

    # Transitions parameters
    lambda_arr = frame['wavelength'].to_numpy(dtype=float) * wave_factor
    param_arr = frame.loc[:, list(_OPACITY_PROFILE_COLUMNS)].to_numpy(dtype=float)
    idcs_valid = np.isfinite(lambda_arr) & np.all(np.isfinite(param_arr), axis=1)

    # Transitions in the interval and those with wings
    lambda_obs = lambda_arr * (1 + param_arr[:, 2])
    idcs_in = idcs_valid & (lambda_obs >= sub_wave[0]) & (lambda_obs <= sub_wave[-1])
    idcs_wings = idcs_valid & frame['particle'].isin(wing_particles).to_numpy()

    # Covering fraction of the transitions (nan: fully covered)
    fcov_arr = frame[_FCOV_NAME].to_numpy(dtype=float) if _FCOV_NAME in frame.columns else np.full(frame.index.size, np.nan)

    # Optical depth from the transitions: fully covered and per covering fraction value
    tau_arr, tau_cov = np.zeros(sub_wave.size), {}
    comp_labels, comps_list = [], []
    for i in np.flatnonzero(idcs_in | idcs_wings):
        tau_i = voigt_tau(sub_wave, lambda_arr[i], *param_arr[i])
        fcov_i = fcov_arr[i]
        if np.isfinite(fcov_i):
            tau_cov[fcov_i] = tau_cov.get(fcov_i, 0) + tau_i
        else:
            tau_arr += tau_i

        if idcs_in[i]:
            flux_i = np.exp(-tau_i) if not np.isfinite(fcov_i) else 1 - fcov_i + fcov_i * np.exp(-tau_i)
            comp_labels.append(frame.index[i])
            comps_list.append(flux_i if matrix is None else matrix @ flux_i)

    # Normalized flux convolved with the LSF and integrated in the data pixels if available
    total_arr = np.exp(-tau_arr)
    for fcov_i, tau_i in tau_cov.items():
        total_arr *= 1 - fcov_i + fcov_i * np.exp(-tau_i)
    total_arr = total_arr if matrix is None else matrix @ total_arr
    comps_arr = np.array(comps_list).reshape(len(comps_list), total_arr.size)

    return comp_labels, comps_arr, total_arr


@dataclass
class IonComponent:
    ion: str
    origin: str
    kinem: int
    z_ref: float
    names: dict = field(default_factory=dict)
    conf: dict = field(default_factory=dict)


@dataclass
class IonTerm:
    label: str
    core: str
    comp_key: tuple
    line: object
    band_line: object
    declared: bool
    regions: list = field(default_factory=list)


@dataclass
class FitRegion:
    idx_0: int
    idx_f: int
    bands: list = field(default_factory=list)
    wave: np.ndarray = None
    flux: np.ndarray = None
    err: np.ndarray = None
    mask: np.ndarray = None
    sub_wave: np.ndarray = None
    matrix: object = None
    terms: list = field(default_factory=list)
    model: np.ndarray = None


class OpacityFitting:

    def __init__(self, spec, line_list, fit_cfg, bands=None, err_from_bands=False, min_pixels=3, fcov_lines=None):


        # Observation in Angstroms and normalized flux units TODO need to add logic to change voigt profile non angstrom fitting
        try:
            wave_factor = au.Unit(spec.units_wave).to(au.AA)
        except Exception:
            raise LiMe_Error(f'The input LSF wavelength array input units are not valid: {spec.units_wave})')

        # Containers (lsf = None: no instrumental broadening, the model is sampled at the pixel centers)
        self.lsf = spec.lsf
        self.z_ref = spec.redshift
        self.transitions = {}
        self.components = {}
        self.terms = []
        self.regions = []
        self.params = None
        self.output = None
        self.fcov_keys = set()
        self.fcov_species = []
        self.fcov_conf = None
        self._bands = []
        self._declared = {}

        self._wave = spec.wave.data * wave_factor
        self._flux = spec.flux.data * spec.norm_flux
        self._err = None if spec.err_flux is None else spec.err_flux.data * spec.norm_flux
        self._pixel_mask = np.ma.getmaskarray(spec.flux)
        self._width = np.gradient(self._wave)

        # Lines bands, transitions and components
        self.declared_lines(spec, line_list, err_from_bands, min_pixels)

        # Regions with the merged bands and their LSF matrices (if any)
        self.compile_regions()

        # Components parameters configuration
        self.components_conf(fit_cfg, bands)

        # Components with the covering fraction
        self.covering_fraction_conf(fcov_lines, fit_cfg, bands)

        # Transitions absorbed by each component and their regions
        self.compile_terms(fit_cfg, bands)

        # Compile the LmFit parameters
        self.compile_params()

        return

    def declared_lines(self, spec, line_list, err_from_bands, min_pixels):

        # Containers for the band uncertainty
        missing_data = []
        err_sum, err_count = np.zeros(self._wave.size), np.zeros(self._wave.size)
        limit_blue, limit_red = spec.wave.data[0], spec.wave.data[-1]

        for line in line_list:

            # Check if the line bands are provided
            if line.mask is None:
                _logger.warning(f'Line {line} was not found on the input bands database. It won\'t be measured')
                continue

            # The bands redshift is the one from the line (z_line or origin) or the observation
            z_band = self.z_ref if line.redshift is None else line.redshift

            # Check if the line is within the w3, w4 limits
            w3_obs, w4_obs = line.mask[2] * (1 + z_band), line.mask[3] * (1 + z_band)
            if (w3_obs < limit_blue) or (w4_obs > limit_red):
                _logger.warning(f'Line {line} bands are outside spectrum wavelength range: w3 < w_min ({w3_obs:0.2f} < '
                                f'{limit_blue:0.2f}) or w4 > w_max ({w4_obs:0.2f} > {limit_red:0.2f}). '
                                f'It won\'t be measured')
                continue

            # Line band pixels (with the line pixel mask) and adjacent continua
            idcs_line, idcs_cont = line.index_bands(spec.wave, z_band)
            idx_0, idx_f = line.index_bands(spec.wave, z_band, just_band_edges=True)[2:4]
            idcs_valid = idcs_line & ~self._pixel_mask & np.isfinite(self._flux)

            # Check the band has enough pixels
            if np.sum(idcs_valid) < min_pixels:
                _logger.warning(f'Line {line} has only {np.sum(idcs_valid)} pixels. It won\'t be measured')
                continue

            # Pixel uncertainty from the adjacent continua
            if err_from_bands:
                band_err = band_pixel_error(self._wave, self._flux, idcs_cont & ~self._pixel_mask, min_pixels)
                if band_err is None:
                    _logger.warning(f'Line {line} continuum bands have less than {min_pixels} pixels to compute the '
                                    f'uncertainty. It won\'t be measured')
                    continue
                err_sum[idx_0:idx_f] += band_err
                err_count[idx_0:idx_f] += 1

            # Store the band
            idx_band = len(self._bands)
            self._bands.append(dict(line=line, idx_0=idx_0, idx_f=idx_f, idcs_valid=idcs_valid))

            # Unpack the merged components inside blended groups
            comp_list = []
            for comp in line.list_comps:
                comp_list += comp.list_comps if (comp.group == 'm' and comp is not line) else [comp]

            # Loop through the transitions in the band
            for comp in comp_list:

                # Check the atomic data
                osc_str = None if comp.atom_data is None else comp.atom_data.osc_str
                gamma = None if comp.atom_data is None else comp.atom_data.trans_prob
                if (osc_str is None) or (gamma is None):
                    missing_data.append(comp.label)
                    continue

                # Transition (one per core label)
                ion = comp.particle.label
                if comp.core not in self.transitions:
                    lambda_0 = comp.wavelength * au.Unit(comp.units_wave).to(au.AA)
                    self.transitions[comp.core] = dict(lambda_0=lambda_0, osc_str=osc_str, gamma=gamma, ion=ion)

                # Component (one per ion, origin and kinematic component)
                comp_key = (ion, origin_key(comp), comp.kinem)
                if comp_key not in self.components:
                    z_comp = self.z_ref if comp.redshift is None else comp.redshift
                    self.components[comp_key] = IonComponent(ion, comp_key[1], comp.kinem, z_comp)

                # Transition absorbed by this component in the input bands
                self._declared[(comp.core, comp_key)] = (comp, idx_band)

        # Stop for missing atomic data
        if len(missing_data) > 0:
            raise LiMe_Error(f'Missing atomic data (osc_str, trans_prob) for the transitions: {", ".join(missing_data)}. '
                             f'Please include them in the input bands')

        if len(self._bands) == 0:
            raise LiMe_Error(f'None of the input lines could be measured')

        # Pixel uncertainty
        if err_from_bands:
            with np.errstate(invalid='ignore', divide='ignore'):
                self._err = err_sum / err_count

        return

    def compile_regions(self):

        # Merge the overlapping bands into regions (the pixels enter the fitting only once)
        for idx_band in np.argsort([band['idx_0'] for band in self._bands]):
            band = self._bands[idx_band]
            if (len(self.regions) > 0) and (band['idx_0'] < self.regions[-1].idx_f):
                self.regions[-1].idx_f = max(self.regions[-1].idx_f, band['idx_f'])
                self.regions[-1].bands.append(idx_band)
            else:
                self.regions.append(FitRegion(band['idx_0'], band['idx_f'], [idx_band]))

        # Data, fitting mask and LSF convolution matrix for each region
        for region in self.regions:

            idcs = slice(region.idx_0, region.idx_f)
            region.wave, region.flux, region.err = self._wave[idcs], self._flux[idcs], self._err[idcs]

            # Pixels within the bands with valid data and uncertainty
            idcs_valid = np.zeros(self._wave.size, dtype=bool)
            for idx_band in region.bands:
                idcs_valid |= self._bands[idx_band]['idcs_valid']
            region.mask = idcs_valid[idcs] & np.isfinite(region.err) & (region.err > 0)

            # No LSF: the model is evaluated at the pixel centers
            if self.lsf is None:
                region.sub_wave, region.matrix = region.wave, None
                continue

            # Check the region is covered by the LSF table
            if (region.wave[0] < self.lsf.wave[0]) or (region.wave[-1] > self.lsf.wave[-1]):
                _logger.warning(f'The region [{region.wave[0]:0.2f}, {region.wave[-1]:0.2f}] Angstrom is not fully '
                                f'covered by the LSF table [{self.lsf.wave[0]:0.2f}, {self.lsf.wave[-1]:0.2f}] Angstrom. '
                                f'The closest table kernel will be used')

            region.sub_wave, region.matrix = lsf_convolution_matrix(self.lsf, region.wave, self._width[idcs])

        return

    def components_conf(self, fit_cfg, bands):

        # Default starting values: lime.toml < configuration file "voigt_default_params"
        default_params = deep_dict_update(lime_cfg.get('voigt_default_params', {}),
                                          fit_cfg.get('voigt_default_params', {}))
        missing_defaults = []

        # Components parameters configuration: orig.<origin>[.k-N[.<ion>]].<entry>
        orig_conf = parse_orig_conf(fit_cfg)
        ties = {}

        for comp_key, comp in self.components.items():

            ion, origin, kinem = comp_key
            comp_conf = orig_param_conf(orig_conf, ion, origin, kinem)

            # LmFit parameters labels
            comp_label = re.sub(r'\W', '_', f'{ion}_{origin}_k{kinem}')
            comp.names = {param: f'{comp_label}_{param}' for param in ('z', 'b', 'logN')}

            # Starting values: defaults < configuration
            b_0 = default_params.get('b', {}).get(ion)
            logN_0 = default_params.get('logN', {}).get(ion)
            b_conf = comp_conf.get('b')
            if (((b_0 is None) and not (is_number(b_conf) or isinstance(b_conf, str))) or
                    ((logN_0 is None) and ('logN' not in comp_conf))):
                missing_defaults.append(ion)

            start = {'z': comp.z_ref,
                     'b': _DEFAULT_B if b_0 is None else b_0,
                     'logN': _DEFAULT_LOGN if logN_0 is None else logN_0}

            # Numbers are starting values, line labels are ties and false cancels the ties (default starting value)
            for param, param_dict in (('z', _Z_ION_PAR), ('b', _B_ION_PAR), ('logN', _LOGN_ION_PAR)):
                value = comp_conf.get(param)
                comp.conf[param] = {**param_dict, 'value': value if is_number(value) else start[param],
                                    'vary': bool(comp_conf.get(_VARY_KEYS[param], True))}
                if isinstance(value, str):
                    ties.setdefault(comp_key, {})[param] = value

        # Warn for ions without starting values
        if len(missing_defaults) > 0:
            _logger.warning(f'No starting b or logN for {", ".join(np.unique(missing_defaults))} in the lime.toml '
                            f'[voigt_default_params] nor the configuration. Using b = {_DEFAULT_B} km/s and '
                            f'logN = {_DEFAULT_LOGN}')

        # Tie the parameters to the component of the parent line
        parent_keys, missing_parents = {}, []
        for comp_key, comp_ties in ties.items():
            comp = self.components[comp_key]
            for param, parent_label in comp_ties.items():

                # Parent component from the line label
                if parent_label not in parent_keys:
                    try:
                        parent = Line.from_transition(parent_label, data_frame=bands, verbose=False)
                    except Exception:
                        raise LiMe_Error(f'The tie "{parent_label}" for the {comp.ion} component (origin = {comp.origin}, '
                                         f'k-{comp.kinem}) is not a valid line label')
                    parent_keys[parent_label] = (parent.particle.label, origin_key(parent), parent.kinem)
                parent_key = parent_keys[parent_label]

                # The parent component ignores its own tie
                if parent_key == comp_key:
                    continue

                # Ties between origins are not physical
                if parent_key[1] != comp_key[1]:
                    raise LiMe_Error(f'The {param} of the {comp.ion} component (origin = {comp.origin}, '
                                     f'k-{comp.kinem}) cannot be tied to "{parent_label}" (origin = {parent_key[1]}): '
                                     f'the ties between origins are not accepted')

                # Parent not measured
                if parent_key not in self.components:
                    missing_parents.append(parent_label)
                    continue

                # Fixed parameters cannot be tied
                if not comp.conf[param]['vary']:
                    raise LiMe_Error(f'The {param} of the {comp.ion} component (origin = {comp.origin}, k-{comp.kinem}) '
                                     f'is fixed ({_VARY_KEYS[param]} = false) and tied to "{parent_label}". Please '
                                     f'remove one of them (use "orig.{comp.origin}.k-{comp.kinem}.z" instead of '
                                     f'"kinem" to tie only the redshift)')

                comp.conf[param]['expr'] = self.components[parent_key].names[param]

        if len(missing_parents) > 0:
            _logger.warning(f'The tie lines {", ".join(np.unique(missing_parents))} are not in the measured lines. '
                            f'Their ties will not be applied')

        # Check for circular ties (A -> B -> A)
        expr_map = {comp.names[param]: comp.conf[param]['expr'] for comp in self.components.values()
                    for param in _TIED_PARAMS if comp.conf[param]['expr'] is not None}
        for name in expr_map:
            chain = [name]
            while chain[-1] in expr_map:
                chain.append(expr_map[chain[-1]])
                if chain[-1] in chain[:-1]:
                    raise LiMe_Error(f'Circular tie in the configuration: {" -> ".join(chain)}')

        # Warn if kinematic components of the same ion start with the same redshift
        for comp_key, comp in self.components.items():
            if comp_key[2] > 0 and comp.conf['z']['expr'] is None:
                twin = self.components.get((comp_key[0], comp_key[1], 0))
                if (twin is not None) and (twin.conf['z']['value'] == comp.conf['z']['value']):
                    _logger.warning(f'The {comp_key[0]} kinematic component {comp_key[2]} (origin = {comp_key[1]}) has '
                                    f'the same starting redshift as component 0. Please provide a different "z" in the '
                                    f'configuration ({_ORIG_TABLE}.{comp_key[1]}.k-{comp_key[2]}.{comp_key[0]}.z)')

        return

    def covering_fraction_conf(self, fcov_lines, fit_cfg, bands):

        # Configuration entries: starting value and fixed or free
        fcov_0, var_fcov = fit_cfg.get('fcov', _DEFAULT_FCOV), fit_cfg.get('var_fcov', True)

        # No covering fraction
        if fcov_lines is None:
            if any(key in fit_cfg for key in _FCOV_KEYS):
                _logger.warning(f'The configuration includes "fcov" entries but no "fcov_lines" were provided. The '
                                f'fit does not include a covering fraction')
            return

        # Check the configuration entries
        if (not is_number(fcov_0)) or not (0 <= fcov_0 <= 1):
            raise LiMe_Error(f'The configuration entry "fcov = {fcov_0}" must be a number between 0 and 1 (the '
                             f'covering fraction starting value)')
        if not isinstance(var_fcov, (bool, np.bool_)):
            raise LiMe_Error(f'The configuration entry "var_fcov = {var_fcov}" must be true or false')
        if var_fcov and (fcov_0 in (0, 1)):
            _logger.warning(f'The covering fraction starts at its bound (fcov = {fcov_0}). The "leastsq" fitting may '
                            f'not move it. Please use a value between 0 and 1 (for example the default '
                            f'{_DEFAULT_FCOV})')

        # Species (ion, origin) from the input lines (the components of the groups included)
        fcov_lines = [fcov_lines] if isinstance(fcov_lines, str) else list(fcov_lines)
        for label in fcov_lines:
            try:
                line = Line.from_transition(label, fit_cfg, bands, def_shape='abs', def_profile='v', verbose=False)
            except Exception:
                raise LiMe_Error(f'The "fcov_lines" entry "{label}" is not a valid line label')

            comp_list = []
            for comp in (line.list_comps if line.group == 'b' else [line]):
                comp_list += comp.list_comps if (comp.group == 'm' and comp is not line) else [comp]

            for comp in comp_list:
                species = (comp.particle.label, origin_key(comp))
                if species not in self.fcov_species:
                    self.fcov_species.append(species)

        # All the kinematic components of these species share the covering fraction
        missing = []
        for ion, origin in self.fcov_species:
            comp_keys = [key for key in self.components if key[:2] == (ion, origin)]
            if len(comp_keys) == 0:
                missing.append(f'{ion} (origin = {origin})')
            self.fcov_keys.update(comp_keys)

        if len(missing) > 0:
            raise LiMe_Error(f'The "fcov_lines" species {", ".join(missing)} are not in the fitted components. Please '
                             f'check the input lines')

        self.fcov_conf = {'value': fcov_0, 'min': 0, 'max': 1, 'vary': bool(var_fcov)}

        return

    def compile_terms(self, fit_cfg, bands):

        # Starting redshift of the components (from the first parent without a tie if tied)
        name_values = {comp.names['z']: comp.conf['z']['value'] for comp in self.components.values()}
        name_exprs = {comp.names['z']: comp.conf['z']['expr'] for comp in self.components.values()}
        z_start = {}
        for comp_key, comp in self.components.items():
            name = comp.names['z']
            while name_exprs.get(name) is not None:
                name = name_exprs[name]
            z_start[comp_key] = name_values[name]

        # Region of each declared band
        band_region = {}
        for idx_region, region in enumerate(self.regions):
            for idx_band in region.bands:
                band_region[idx_band] = idx_region

        # Assign the regions to the observed transitions
        for core, trans in self.transitions.items():
            for comp_key, comp in self.components.items():

                if comp_key[0] != trans['ion']:
                    continue

                # Line from the input bands or rebuilt from its label
                declared_entry = self._declared.get((core, comp_key))
                if declared_entry is not None:
                    line, idx_band = declared_entry
                    label, band_line = line.label, self._bands[idx_band]['line']
                else:
                    idx_band = None
                    label = (f'{core}{f"_k-{comp_key[2]}" if comp_key[2] > 0 else ""}'
                             f'{f"_o-{comp_key[1]}" if comp_key[1] != "none" else ""}')
                    line = Line.from_transition(label, fit_cfg, bands, def_shape='abs', def_profile='v', verbose=False)
                    band_line = None

                # Regions: the declared band, those including the line center and all for H1 (damping wings)
                lambda_obs = trans['lambda_0'] * (1 + z_start[comp_key])
                term_regions = []
                for idx_region, region in enumerate(self.regions):
                    if ((trans['ion'] in _WING_PARTICLES) or (region.sub_wave[0] <= lambda_obs <= region.sub_wave[-1])
                            or (band_region.get(idx_band) == idx_region)):
                        term_regions.append(idx_region)

                # Bands for implied transitions from the first region with the line
                if (band_line is None) and (len(term_regions) > 0):
                    band_line = self._bands[self.regions[term_regions[0]].bands[0]]['line']

                # Store the transition component
                idx_term = len(self.terms)
                self.terms.append(IonTerm(label, core, comp_key, line, band_line, declared_entry is not None,
                                          term_regions))
                for idx_region in term_regions:
                    self.regions[idx_region].terms.append(idx_term)

        return

    def compile_params(self):

        # Parameters values first and their links afterwards
        self.params = Parameters()
        for comp in self.components.values():
            for param in ('z', 'b', 'logN'):
                param_conf = comp.conf[param]
                self.params.add(comp.names[param], value=param_conf['value'], vary=param_conf['vary'],
                                min=param_conf['min'], max=param_conf['max'])

        for comp in self.components.values():
            for param in ('z', 'b', 'logN'):
                if comp.conf[param]['expr'] is not None:
                    self.params[comp.names[param]].expr = comp.conf[param]['expr']

        # Covering fraction (one parameter for the species of the fcov_lines)
        if self.fcov_conf is not None:
            self.params.add(_FCOV_NAME, **self.fcov_conf)

        # Check there are enough pixels for the free parameters
        n_pixels = np.sum([region.mask.sum() for region in self.regions])
        n_free = np.sum([param.vary and not param.expr for param in self.params.values()])
        if n_pixels <= n_free:
            raise LiMe_Error(f'The ionic absorptions fitting has {n_free} free parameters but only {n_pixels} pixels')

        return

    def region_model(self, region, values):

        # Optical depth from the transitions in the region: fully covered and with the covering fraction
        tau_arr, tau_cov = np.zeros(region.sub_wave.size), np.zeros(region.sub_wave.size)
        for idx_term in region.terms:
            term = self.terms[idx_term]
            trans, names = self.transitions[term.core], self.components[term.comp_key].names
            tau_i = voigt_tau(region.sub_wave, trans['lambda_0'], trans['osc_str'], trans['gamma'],
                              values[names['z']], values[names['b']], values[names['logN']])
            if term.comp_key in self.fcov_keys:
                tau_cov += tau_i
            else:
                tau_arr += tau_i

        # Normalized flux (continuum = 1): exp(-tau_rest) * (1 - fcov + fcov * exp(-tau_cov))
        flux_arr = np.exp(-tau_arr)
        if self.fcov_conf is not None:
            fcov = values[_FCOV_NAME]
            flux_arr *= 1 - fcov + fcov * np.exp(-tau_cov)

        # Convolved with the LSF and integrated in the data pixels if available
        return flux_arr if region.matrix is None else region.matrix @ flux_arr

    def residual(self, params):

        # Residuals of all the regions weighted by the pixel uncertainty
        values = params.valuesdict()
        residual_list = [None] * len(self.regions)
        for i, region in enumerate(self.regions):
            model_arr = self.region_model(region, values)
            residual_list[i] = (region.flux[region.mask] - model_arr[region.mask]) / region.err[region.mask]

        return np.concatenate(residual_list)

    def fit(self, method='leastsq', scale_covar=True):

        # Small initial steps for the saturated lines but with the default tolerance
        min_kws = {'factor': 1.0} if method == 'leastsq' else {}

        # Run the fitting
        with warnings.catch_warnings():
            warnings.simplefilter(_VERBOSE_WARNINGS)
            minimizer = Minimizer(self.residual, self.params, nan_policy='omit', scale_covar=scale_covar)
            self.output = minimizer.minimize(method=method, **min_kws)

        # Best fit model in each region
        values = self.output.params.valuesdict()
        for region in self.regions:
            region.model = self.region_model(region, values)

        # Check for undetected components: their logN runs away and the parameters covariance becomes singular
        undetected = [f'{comp.ion} (origin = {comp.origin}, k-{comp.kinem}): logN = {values[comp.names["logN"]]:0.1f}'
                      for comp in self.components.values()
                      if self.output.params[comp.names['logN']].vary and values[comp.names['logN']] < _LOGN_UNDETECTED]
        if len(undetected) > 0:
            _logger.warning(f'Components not detected (logN < {_LOGN_UNDETECTED}): {"; ".join(undetected)}. Please fix '
                            f'or remove them: they make the uncertainty estimation of the fit fail')

        # Check fitting quality
        if not self.output.errorbars:
            _logger.warning(f'The ionic absorptions fit uncertainty estimation failed')

        return

    def results_to_log(self, log):

        # Fitting diagnostics
        observations = 'no' if self.output.success else 'failed_convergence'
        if not self.output.errorbars:
            observations = 'No_errorbars' if observations == 'no' else f'{observations}_No_errorbars'

        for term in self.terms:

            # Only the input transitions or those with data
            if not term.declared and len(term.regions) == 0:
                continue

            label, line, band_line = term.label, term.line, term.band_line
            names = self.components[term.comp_key].names

            # Identifiers
            log.at[label, 'particle'] = line.particle.label
            log.at[label, 'wavelength'] = line.wavelength
            log.at[label, 'latex_label'] = line.latex_label
            log.at[label, 'group_label'] = 'none' if line.group_label is None else line.group_label
            log.at[label, 'profile'] = 'v'
            log.at[label, 'shape'] = 'abs'

            # Atomic data (to reconstruct the profiles from the frame)
            log.at[label, 'osc_str'] = self.transitions[term.core]['osc_str']
            log.at[label, 'trans_prob'] = self.transitions[term.core]['gamma']

            # Add bands wavelengths
            for i, band_edge in enumerate(('w1', 'w2', 'w3', 'w4', 'w5', 'w6')):
                log.at[label, band_edge] = band_line.mask[i]
            log.at[label, 'pixel_mask'] = band_line.pixel_mask

            # Profile parameters
            z, z_err = param_value_err(self.output.params, names['z'])
            b, b_err = param_value_err(self.output.params, names['b'])
            logN, logN_err = param_value_err(self.output.params, names['logN'])

            log.at[label, 'z_line'], log.at[label, 'z_line_err'] = z, z_err
            log.at[label, 'v_r'] = c_KMpS * (z - self.z_ref) / (1 + self.z_ref)
            log.at[label, 'v_r_err'] = c_KMpS * z_err / (1 + self.z_ref)
            log.at[label, 'b'], log.at[label, 'b_err'] = b, b_err
            log.at[label, 'logN'], log.at[label, 'logN_err'] = logN, logN_err

            # Covering fraction (nan for the fully covered components)
            if (self.fcov_conf is not None) or (_FCOV_NAME in log.columns):
                fcov, fcov_err = np.nan, np.nan
                if term.comp_key in self.fcov_keys:
                    fcov, fcov_err = param_value_err(self.output.params, _FCOV_NAME)
                log.at[label, _FCOV_NAME], log.at[label, f'{_FCOV_NAME}_err'] = fcov, fcov_err

            # Fitting diagnostics
            log.at[label, 'n_pixels'] = np.sum([self.regions[i].mask.sum() for i in term.regions])
            log.at[label, 'chisqr'], log.at[label, 'redchi'] = self.output.chisqr, self.output.redchi
            log.at[label, 'aic'], log.at[label, 'bic'] = self.output.aic, self.output.bic
            log.at[label, 'observations'] = observations if logN >= _LOGN_UNDETECTED else f'{observations}_undetected'

        return


class SpecOpacity:


    def __init__(self):

        self.ionic = None

        return


    def ionic_opacity(self, bands, fit_cfg=None, lsf_treatment=None, lsf_nsub=None, fcov_lines=None, norm_obs=False,
                      line_list=None, min_method='leastsq', err_from_bands=None, scale_covar=True,
                      default_cfg_prefix='default', obj_cfg_prefix=None, update_default=True):

        """
        Fit ionic absorption lines as Voigt profiles parametrized by the redshift, Doppler parameter and column
        density (z, b, logN) of each ion component using a forward model.

        Every transition in the input ``bands`` is fitted using the list of components and boundary conditions from the
        input ``fit_cfg``.

        If an instrument line spread function (LSF) is provided (``lsf_treatment``), the optical depth is computed on
        a sub-pixel grid (``lsf_nsub``) and the normalized flux, exp(-tau), is
        convolved with the LSF and integrated in the data pixels. Otherwise, exp(-tau) is evaluated at the pixel centers.
        All the regions defined by the line bands (w3-w4) are fitted simultaneously.

        Parameters
        ----------
        bands : pandas.DataFrame, str, or pathlib.Path
            Bands table defining the line labels and bands limits (w1 to w6) for each line. The atomic data
            (``osc_str``, ``trans_prob``) and the ``particle`` of each transition are read from this table or, if
            missing, from the LiMe lines database (as the frames generated with :func:`lime.lines_frame`). The fine
            structure levels must have their own particle (e.g. ``C2*``).

        fit_cfg : dict, str, or pathlib.Path, optional
            Fitting configuration dictionary or a path to a TOML configuration file with the line groups and the
            ``orig`` entries for the components parameters (see **Notes**).

        lsf_treatment : None, str, pathlib.Path, lime.tools.LSF, float or dict, optional
            Instrument line spread function treatment:

            * ``None`` (default): use the spectrum ``lsf`` attribute if available, otherwise no instrumental
              broadening (the model only includes the Voigt opacity profiles).
            * ``str`` or ``pathlib.Path``: LSF table file in the HST/COS format (wavelength dependent kernels).
            * ``lime.tools.LSF``: LSF object (for example the spectrum ``lsf`` attribute from a previous fit).
            * ``float``: Gaussian LSF with this resolving power, R = c/FWHM (constant in velocity).
            * ``dict``: Gaussian LSF with one of the keys ``"R"``, ``"fwhm"`` (km/s) or ``"sigma"`` (km/s).

            The table and Gaussian LSFs are stored in the spectrum ``lsf`` attribute.

        lsf_nsub : int, optional
            Number of LSF kernel samples per spectrum pixel. Default is 1. Not used if ``lsf_treatment`` is ``None``
            (the stored spectrum ``lsf`` keeps its own ``nsub``).

        fcov_lines : str or list of str, optional
            Lines whose species (ion and origin, e.g. ``"Si2_1190A"`` -> Si2, ``"H1_1216A_o-MW"`` -> MW H1) are
            absorbed with a covering fraction. The fit has one ``fcov`` parameter in [0, 1] shared by all the kinematic
            components of these species (see **Notes**). If ``None`` (default), the source is fully covered.

        norm_obs : bool, optional
            If ``False`` (default), the input spectrum is assumed normalized with the continuum at 1. The continuum
            normalization (``True``) is not available yet.

        line_list : list of str, optional
            Subset of line labels from the bands table to process. If ``None``, all entries in ``bands`` are measured.

        min_method : str, optional
            Minimization algorithm used by :mod:`lmfit`. Default is ``"leastsq"``.

        err_from_bands : bool or None, optional
            If ``True``, estimate the pixel uncertainty from the continuum bands. If ``None``, use the spectrum's
            ``err_flux`` data or fall back to the continuum regions if not available. The default value is None.

        scale_covar : bool, optional
            Scale the parameters uncertainty by the reduced chi-square. Default is ``True``.

        default_cfg_prefix : str, optional
            Section key prefix for the default configuration in ``fit_cfg``. Default is ``"default"``.

        obj_cfg_prefix : str, optional
            Section key prefix for the object-specific configuration in ``fit_cfg``.

        update_default : bool, optional
            If ``True`` (default), merge the ``obj_cfg_prefix`` section into the ``default_cfg_prefix`` one (including
            the nested ``orig`` entries). If ``False``, the object configuration is used falling back to the default
            if not available.

        Returns
        -------
        None
            The measurements are stored in the spectrum's ``frame`` attribute with one row per transition and component
            (``z_line``, ``z_line_err``, ``v_r``, ``v_r_err``, ``b``, ``b_err``, ``logN``, ``logN_err``, and ``fcov``,
            ``fcov_err`` if ``fcov_lines`` is provided: nan for the fully covered components) and its atomic data
            (``osc_str``, ``trans_prob``). The fitting model is available in the ``Spectrum.fit.ionic`` attribute.

        Notes
        -----
        - The components parameters are configured in the ``orig`` entries with three levels of increasing priority:
          origin < kinematic component < ion kinematic component::

              orig.MW.b = 30.0                     # 1. Starting b of all the MW components (the same for z and logN)
              orig.MW.var_b = false                # 1. All MW lines have a fixed "b" to the initial value (var_z, var_b, var_N)
              orig.MW.k-1.z = 0.0001               # 2. MW kinematic component 1 for all species initial value
              orig.MW.k-1.Si2.logN = 13.0          # 3. MW kinematic component 1 logN starting value for Si2 lines
              orig.none.k-0.kinem = "C2_1335A"     # tie z and b of the k-0 ions to the C2 k-0 component for the default origin
              orig.none.k-0.z = "Si2_1190A"        # tie z for all the default origin kinematic component 0 to the Si2_1190A
              orig.none.k-0.N1.b = "Si2_1190A"     # tie only the N1 lines b of the default origin kinematic component 0 to the Si2_1190A
              orig.none.k-0.H1.b = false           # cancel a tie from a lower level (default starting value)
              orig.none.k-0."C2*".logN = 13.5      # fine structure line logN initial value (quoted key in TOML)

          The ions use the LiMe particle notation (``Si2``, ``H1``, ``C2*`` for the fine structure levels), the same
          as the line labels and the lime.toml ``[voigt_default_params]`` tables. The ``z`` and ``b`` values are starting
          values (numbers), ties to the component of a parent line (line labels) or ``false`` to cancel a tie. The
          ``kinem`` entry ties ``z`` and ``b`` and it cannot contradict a ``z`` or ``b`` entry at the same level.
        - The ties are only accepted at the kinematic component levels, between components of the same origin. The
          parent component ignores its own tie. The fixed parameters (``var_z = false``, ``var_b = false``) cannot be
          tied.
        - With ``update_default=True`` the object entries are merged with the default ones. The level priority is
          applied after merging: an object entry only overrides a default entry at the same or a lower level.
        - The starting ``b`` and ``logN`` values are read from the lime.toml ``[voigt_default_params]`` tables unless
          specified in the configuration (b = 10 km/s and logN = 14 if neither is available). Saturated lines can
          converge to a different minimum depending on these starting values. The starting ``z`` is the line redshift
          (``z_line`` or origin) or the spectrum redshift.
        - The velocities ``v_r`` are measured with respect to the spectrum redshift.
        - The H1 transitions are computed in all regions to include their damping wings.
        - With ``fcov_lines`` the normalized flux is ``conv(exp(-tau_rest) * (1 - fcov + fcov * exp(-tau_cov)))``,
          where ``tau_cov`` is the optical depth of all the covered components (one geometry for the covered gas) and
          ``tau_rest`` that of the rest. AbsorpFit multiplies one coverage term per line after the convolution: both
          models agree for lines which do not overlap. The ``fcov`` starting value and whether it is fixed are set at
          the top of the configuration section (not in the ``orig`` table)::

              fcov = 0.9           # starting value (default 0.9)
              var_fcov = true      # false: fixed at the starting value

        Examples
        --------
        Fit the ionic absorptions using the COS LSF for a spectrum rebinned by 6 pixels:

        >>> spec.fit.ionic_opacity(bands_df, fit_cfg="ism_fit.toml",
        ...                            lsf_treatment="aa_LSFTable_G130M_1291_LP4_cn.dat", lsf_nsub=6,
        ...                            obj_cfg_prefix="obj1")

        Fit with a Gaussian LSF of 105 km/s FWHM (or a resolving power with ``lsf_treatment=20000``):

        >>> spec.fit.ionic_opacity(bands_df, fit_cfg="ism_fit.toml", lsf_treatment={"fwhm": 105}, lsf_nsub=3)

        Fit a covering fraction for the host Si2, N1 and H1 (one parameter shared by the three species):

        >>> spec.fit.ionic_opacity(bands_df, fit_cfg="ism_fit.toml", lsf_treatment={"fwhm": 105},
        ...                            fcov_lines=["Si2_1190A", "N1_1200A", "H1_1216A"])

        Print the fitting report:

        >>> spec.fit.ionic_report()

        """

        # TODO add automatic normalization of adjacent bands
        if norm_obs:
            raise NotImplementedError('The continuum normalization is not available for the ionic absorptions yet. '
                                      'Please provide a normalized spectrum (continuum = 1) and use "norm_obs=False"')

        # LSF: an explicit input wins; otherwise use the valid LSF stored in the spectrum (if any)
        if lsf_treatment is not None:
            self._spec.lsf = check_lsf_type(lsf_treatment, lsf_nsub, self._spec.wave.data * self._spec.units_wave)

        # Check if the lines log is a dataframe or a file address
        bands = check_file_dataframe(bands)

        # Load configuration with a deep update of the nested entries if requested
        input_conf = check_fit_conf(fit_cfg, default_cfg_prefix, obj_cfg_prefix, update_default=update_default, deep_update=True)

        # User inputs override default behaviour for the pixel error
        err_from_bands = True if (err_from_bands is None) and (self._spec.err_flux is None) else err_from_bands

        # Get the line for the analysis
        if line_list is not None:
            bands = bands.loc[bands.index.isin(line_list)]
        line_objs = Line.from_list(bands.index.to_numpy(), input_conf, data_frame=bands, shape='abs', profile='v')

        # Prepare the model with the boundary conditions
        self.ionic = OpacityFitting(self._spec, line_objs, input_conf, bands, err_from_bands, fcov_lines=fcov_lines)

        # Fit the model
        self.ionic.fit(min_method, scale_covar)

        # Clear previous measurements
        if self._spec.frame is None:
            self._spec.frame = empty_frame('opacity')

        # Save the measurements
        self.ionic.results_to_log(self._spec.frame)

        return

    def ionic_report(self, return_text=False):

        """
        Print the setup summary and the LmFit report of the last ionic absorptions fitting
        """

        ionic = self.ionic
        if (ionic is None) or (ionic.output is None):
            raise LiMe_Error('No ionic absorptions fitting has been run. Please run "Spectrum.fit.ionic_opacity" first')

        # Model summary
        n_free = np.sum([param.vary and not param.expr for param in ionic.params.values()])
        fcov_str = 'None' if ionic.fcov_conf is None else \
                   ', '.join(ion if orig == 'none' else f'{ion} ({orig})' for ion, orig in ionic.fcov_species)

        # Line spread function
        lsf = ionic.lsf
        if lsf is None:
            lsf_lines = ['    LSF          : None']
        else:
            lsf_lines = [f'    Source       : {"table" if lsf.fname is None else Path(lsf.fname).name}',
                         f'    Wavelengths  : {lsf.wave.size} in [{lsf.wave[0]:.1f}, {lsf.wave[-1]:.1f}] Angstrom',
                         f'    Kernel       : {lsf.kernel.shape[0]} samples',
                         f'    nsub         : {lsf.nsub} samples/pixel']

        thick, thin = '=' * 60, '-' * 60
        report = '\n'.join(['', thick, '  Ionic absorptions fit', thick,
                            '  Model',
                            f'    Regions      : {len(ionic.regions)}',
                            f'    Transitions  : {len(ionic.transitions)}',
                            f'    Components   : {len(ionic.components)}',
                            f'    Free params  : {n_free}',
                            f'    Cov. fraction: {fcov_str}',
                            thin,
                            '  Line spread function', *lsf_lines,
                            thin,
                            '  LmFit report', fit_report(ionic.output),
                            thick, ''])

        # Print by default, otherwise return the report string
        if return_text:
            return report
        else:
            print(report)

        return