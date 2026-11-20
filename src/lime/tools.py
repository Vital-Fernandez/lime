__all__ = ['unit_conversion',
           'extract_fluxes',
           'normalize_fluxes',
           'redshift_calculation',
           'save_parameter_maps']

import logging
import numpy as np
import pandas as pd
from sys import stdout
from pathlib import Path
from scipy.interpolate import make_interp_spline

from astropy import units as au
from astropy.units.core import CompositeUnit, IrreducibleUnit, Unit

from astropy.io import fits

from lime.io import LiMe_Error, load_frame, log_to_HDU, _FRAME_DTYPES, assign_frame_kind, _KIND_COLUMNS, _kind_span


_logger = logging.getLogger('LiMe')

# Arrays for roman numerals conversion
VAL_LIST = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
SYB_LIST = ["M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"]


dict_units = {'flam': au.erg/au.s/au.cm**2/au.AA, 'FLAM': au.erg/au.s/au.cm**2/au.AA,
              'fnu': au.erg/au.s/au.cm**2/au.Hz, 'FNU': au.erg/au.s/au.cm**2/au.Hz,
              'photlam': au.photon/au.s/au.cm**2/au.AA, 'PHOTLAM': au.photon/au.s/au.cm**2/au.AA,
              'photnu': au.photon/au.s/au.cm**2/au.Hz, 'PHOTNU': au.photon/au.s/au.cm**2/au.Hz,
              'llam': au.Lsun / au.AA, 'LLAM': au.Lsun / au.AA,
              'lnu': au.Lsun / au.Hz, 'LNU': au.Lsun / au.Hz}
au.set_enabled_aliases(dict_units)
LUM_UNITS = (dict_units['LLAM'], dict_units['LNU'])


PARAMETER_LATEX_DICT = {'Flam': r'$F_{\lambda}$',
                        'Fnu': r'$F_{\nu}$',
                        'SN_line': r'$\frac{S}{N}_{line}$',
                        'SN_cont': r'$\frac{S}{N}_{cont}$'}


def unique_line_arr(frame, return_index = False):

    idcs_s = frame.group_label == 'none'
    idcs_m = pd.Series(frame.index.str.endswith('_m'), index=frame.index)

    # Initialize with False
    idcs_b = pd.Series(False, index=frame.index)
    idcs_components = frame.loc[~(idcs_s | idcs_m), 'group_label'].str.split('+').str[0].unique()
    idcs_components = idcs_b.index.isin(idcs_components)
    idcs_b[idcs_components] = True

    # Get merged lines in blended lines
    m_terms = (frame.loc[idcs_b, 'group_label'].apply(lambda x: [term for term in x.split('+')
                                                                 if term.endswith('_m')]))
    flat_m_terms = [item for sublist in m_terms if sublist for item in sublist]

    if len(flat_m_terms) > 0:
        idcs_m_in_b = pd.Series(False, index=frame.index)
        idcs_m_in_b.loc[flat_m_terms] = True
    else:
        idcs_m_in_b = pd.Series(False, index=frame.index)

    idcs_selection = (idcs_s | idcs_m | idcs_b) & ~idcs_m_in_b

    # Return a series with the same length as the original index
    if return_index:
        return idcs_selection

    # Return an array
    else:
        return idcs_selection[idcs_selection].index


def opacity_line_arr(frame):

    # One entry per line in an opacity frame: the single lines and the first transition of each group
    group_arr = frame['group_label'].to_numpy()
    idcs_group = ~frame['group_label'].duplicated().to_numpy()

    return frame.index[(group_arr == 'none') | idcs_group].to_numpy()


def mult_err_propagation(nominal_array, err_array, result):

    err_result = result * np.sqrt(np.sum(np.power(err_array/nominal_array, 2)))

    return err_result


def int_to_roman(num):
    i, roman_num = 0, ''
    while num > 0:
        for _ in range(num // VAL_LIST[i]):
            roman_num += SYB_LIST[i]
            num -= VAL_LIST[i]
        i += 1
    return roman_num


def pd_get(df, row, column, default=None, transform=None, nan_to_none=False, multi_row=False):

    # Single row
    if multi_row is False:
        try:
            cell = df.at[row, column]
        except KeyError:
            cell = default

    # Multiple rows
    else:
        try:
            cell = df.loc[row, column].to_numpy()
        except KeyError:
            cell = default

    # Transform the value from the dataframe to the default if requested
    if transform is not None:
        cell = default if cell == transform else cell

    # Transform nan to None # TODO is this all necessary
    if nan_to_none and (cell is not None):
        if isinstance(cell, float):
            cell = None if np.isnan(cell) else cell

    return cell


def extract_fluxes(log, flux_type='mixture', sample_level='line', column_name='line_flux', column_positions=None):

    if flux_type not in ('mixture', 'intg', 'profile'):
        raise LiMe_Error(f'Flux type "{flux_type}" is not recognized please one of "intg", "profile", or "mixture" ')

    # Get indeces of blended lines
    if not isinstance(log.index, pd.MultiIndex):
        idcs_blended = (log['group_label'] != 'none') & (~log.index.str.endswith('_m'))
    else:
        if sample_level not in log.index.names:
            raise LiMe_Error(f'Input log does not have a index level with column "{sample_level}"')

        idcs_blended = (log['group_label'] != 'none') & (~log.index.get_level_values('line').str.endswith('_m'))

    # Mixture models: Integrated fluxes for all lines except blended
    if flux_type == 'mixture' and np.any(idcs_blended):
        obsFlux = log['intg_flux'].to_numpy(copy=True)
        obsErr = log['intg_flux_err'].to_numpy(copy=True)
        obsFlux[idcs_blended.values] = log.loc[idcs_blended.values, 'profile_flux'].to_numpy(copy=True)
        obsErr[idcs_blended.values] = log.loc[idcs_blended.values, 'profile_flux_err'].to_numpy(copy=True)

    # Use the one requested by the user
    else:
        obsFlux = log[f'{flux_type}_flux'].to_numpy(copy=True)
        obsErr = log[f'{flux_type}_flux_err'].to_numpy(copy=True)

    # Add columns to input dataframe
    output_fluxes = [obsFlux, obsErr]
    if column_name is not None:
        column_positions = 0 if column_positions is None else column_positions
        if column_name in log.columns:
            log.loc[f'{column_name}'] = output_fluxes[0]
            log.loc[f'{column_name}_err'] = output_fluxes[1]
        else:
            log.insert(loc=column_positions, column=f'{column_name}', value=output_fluxes[0])
            log.insert(loc=column_positions + 1, column=f'{column_name}_err', value=output_fluxes[1])
        function_return = None
    else:
        function_return = output_fluxes

    return function_return


def check_lines_normalization(input_lines, norm_line, log):

    # Single or multi-index behaviour
    single_index_check = not isinstance(log.index, pd.MultiIndex)

    # If not input lines use all of them
    if input_lines is None:
        input_lines = log.index.to_numpy() if single_index_check else log.index.get_level_values('line').unique()
    else:
        input_lines = [input_lines] if isinstance(input_lines, str) else input_lines

    # 1) One-norm in norm_line  # 2) Multiple-norm in norm_line # 3) Multiple-norm in input_lines

    # Cases 1 and 2
    if norm_line is not None:

        # Unique normalization
        if isinstance(norm_line, str) or (len(norm_line) == 1):

            if single_index_check:
                line_list = list(log.loc[log.index.isin(input_lines)].index.to_numpy())
            else:
                line_list = list(log.loc[log.index.get_level_values('line').isin(input_lines)].index.get_level_values('line').unique())

            norm_list = [norm_line] * len(line_list)

        # Multiple normalizations
        else:
            if len(input_lines) and len(norm_line):
                line_list, norm_list = [], []
                candidate_lines = log.index if single_index_check else log.index.get_level_values('line')
                for i, line in enumerate(input_lines):
                    if (line in candidate_lines) and (norm_line[i] in candidate_lines):
                        line_list.append(line)
                        norm_list.append(norm_line[i])
            else:
                raise LiMe_Error(f'The number of normalization lines does not match the number of input lines:\n'
                                   f'- Model lines ({input_lines}): {input_lines}\n'
                                   f'- Norm lines  ({len(norm_line)}): {norm_line}')

    # Case 3
    else:

        # Split the nominators and denominators
        line_list, norm_list = [], []
        for ratio in input_lines:

            if '/' not in ratio:
                raise LiMe_Error(f'Input line list must use "/" with their normalization (for example H1_6563A/H1_4861A)\n'
                                   f'The input ratio: {ratio} does not have it. Try to specify a "norm_list" argument instead.')

            nomin_i, denom_i = ratio.replace(" ", "").split('/')
            line_list.append(nomin_i)
            norm_list.append(denom_i)

    return line_list, norm_list


def normalize_fluxes(log, line_list=None, norm_list=None, flux_column='profile_flux', column_name='line_flux',
                     column_position=0, column_normalization_name='norm_line', sample_levels=['id', 'line'],
                     clear_empty=False):

    '''

    If the normalization line is not available, no operation is added.

    '''

    # Check columns present in log
    if (flux_column not in log.columns) or (f'{flux_column}_err' not in log.columns):
        raise LiMe_Error(f'Input log is missing "{flux_column}" or "{flux_column}_err" columns')

    # Check the normalization for the lines
    # line_list = log.index.to_numpy() if line_list is None else line_list
    line_array, norm_array = check_lines_normalization(line_list, norm_list, log)

    # Add new columns if necessary
    if column_name not in log.columns:
        log.insert(loc=column_position, column=f'{column_name}', value=np.nan)
        log.insert(loc=column_position+1, column=f'{column_name}_err', value=np.nan)

    # Add new line with normalization by default
    if column_normalization_name not in log.columns:
        log.insert(loc=column_position+2, column=column_normalization_name, value='none')

    # Loop throught the lines to compute their normalization
    single_index = not isinstance(log.index, pd.MultiIndex)
    for i in np.arange(len(line_array)):

        numer, denom = line_array[i], norm_array[i]
        numer_flux, denom_flux = None, None

        # Single-index dataframe
        if single_index:
            idcs_ratios = numer
            if (numer in log.index) and (denom in log.index):
                numer_flux = log.loc[numer, flux_column]
                numer_err = log.loc[numer, f'{flux_column}_err']

                denom_flux = log.loc[denom, flux_column]
                denom_err = log.loc[denom, f'{flux_column}_err']

        #Multi-index dataframe
        else:

            if numer == denom:  # Same line normalization
                idcs_slice = log.index.get_level_values(sample_levels[-1]) == numer
                df_slice = log.loc[idcs_slice]
            else:  # Rest cases
                idcs_slice = log.index.get_level_values(sample_levels[-1]).isin([numer, denom])
                grouper = log.index.droplevel('line')
                idcs_slice = pd.Series(idcs_slice).groupby(grouper).transform('sum').ge(2).to_numpy()
                df_slice = log.loc[idcs_slice]

            # Get fluxes
            if df_slice.size > 0:
                num_slice = df_slice.xs(numer, level=sample_levels[-1], drop_level=False)
                numer_flux = num_slice[flux_column].to_numpy()
                numer_err = num_slice[f'{flux_column}_err'].to_numpy()

                denom_slice = df_slice.xs(denom, level=sample_levels[-1], drop_level=False)
                denom_flux = denom_slice[flux_column].to_numpy()
                denom_err = denom_slice[f'{flux_column}_err'].to_numpy()

                idcs_ratios = num_slice.index

        # Compute the ratios with error propagation
        ratio_array, ratio_err = None, None
        if (numer_flux is not None) and (denom_flux is not None):
            ratio_array = numer_flux / denom_flux
            ratio_err = ratio_array * np.sqrt(np.power(numer_err / numer_flux, 2) + np.power(denom_err / denom_flux, 2))

        # Store in dataframe (with empty columns)
        if (ratio_array is not None) and (ratio_err is not None):
            log.loc[idcs_ratios, f'{column_name}'] = ratio_array
            log.loc[idcs_ratios, f'{column_name}_err'] = ratio_err

            # Store normalization line
            if column_normalization_name is not None:
                log.loc[idcs_ratios, f'{column_normalization_name}'] = denom

    # Clear lines not on the input selection if requested
    if clear_empty:
        log = log[log[column_name].notna()]

    return log


def redshift_calculation(lines_frame, line_list=None, weight_parameter=None, max_centroid_err_frac=None, obj_label='spec_0'):

    """
    Computes the mean redshift of one or several objects from the lines in a LiMe-styled lines dataframe (pandas.DataFrame).

    For every line, the redshift is computed from the observed centroid of the fitted profile (``center``
    column, observed frame) and the transition reference wavelength (``wavelength`` column, rest frame) as
    ``z = center/wavelength - 1``, with uncertainty ``z_err = center_err/wavelength``. The user can request one of the lines
    dataframe parameters as a weight (such as the profile_flux or eqw) If the input frame has a MultiIndex, the calculation
    is performed per object (assuming by default lime.Sample.frame levels), producing one row per object.

    Parameters
    ----------
    lines_frame : pandas.DataFrame, str, pathlib.Path, Spectrum, Cube or Sample
        Lines frame with the measurements, a path to a file containing one, or a LiMe observation whose
        ``.frame`` attribute is used.
    line_list : str or list of str, optional
        Label(s) of the lines to include in the calculation. Default is ``None`` (all lines in the frame).
    weight_parameter : str, optional
        Column whose values weight the individual line redshifts (for example ``profile_flux``). Only lines
        with positive values are included. Default is ``None`` (uniform weights).
    max_centroid_err_frac : float, optional
        Maximum fractional centroid uncertainty (``center_err/center``, equivalent to the velocity precision
        ``sigma_v/c``) for a line to enter the calculation. This is a fraction, not a percentage
        (``0.001`` keeps lines with centroids constrained better than 0.1 per cent). Default is ``None`` (no cut).
    obj_label : str, optional
        Object name for the output index when the input frame has a single index. Default is ``"spec_0"``.

    Returns
    -------
    pandas.DataFrame
        Table indexed by object with the columns:

        * ``z_mean``: weighted mean redshift of the selected lines.
        * ``z_std``: formal uncertainty on ``z_mean`` propagated from the line centroid errors.
        * ``z_scatter``: uncertainty on ``z_mean`` from the line-to-line dispersion (standard error of the
          weighted mean). ``NaN`` when only one line is available.
        * ``n_lines``: Number of lines used in the redshift measurement.
        * ``lines``: comma-separated list of the lines used in the measurement.
        * ``weight``: value of ``weight_parameter`` used (``None`` for uniform weights).

    Raises
    ------
    LiMe_Error
        If the input is not recognized as a lines frame or if ``weight_parameter`` is not found among the
        frame columns.

    Notes
    -----
    Line selection: lines without a measurement (``NaN`` values in the ``profile_flux_err`` column) are excluded; if
    ``max_centroid_err_frac`` is provided, lines with ``center_err/center`` above the threshold are also
    excluded; if ``weight_parameter`` is provided, lines with non-positive weights are excluded.

    For weights ``w_i`` and line redshifts ``z_i`` with uncertainties ``z_err_i``:

    * ``z_mean = sum(w_i * z_i) / W`` with ``W = sum(w_i)``.
    * ``z_std = sqrt(sum(w_i**2 * z_err_i**2)) / W`` (error propagation with the weights as constants).
    * ``z_scatter = s / sqrt(n_eff)``, where ``s**2 = W * sum(w_i * (z_i - z_mean)**2) / (W**2 - sum(w_i**2))``
      is the unbiased weighted variance of the line redshifts and ``n_eff = W**2 / sum(w_i**2)`` is the Kish
      effective sample size. With uniform weights these reduce to the sample variance (``N - 1`` denominator)
      and ``s/sqrt(N)``.

    ``z_std`` and ``z_scatter`` are complementary: the former assumes all lines share the same redshift and
    reflects only the centroid measurement precision, while the latter grows when the lines disagree beyond
    their formal errors (resonant line offsets, blends, wavelength calibration residuals). A ``z_scatter``
    larger than ``z_std`` flags inconsistent line measurements.

    For a single line, ``z_std`` is the line ``z_err`` and ``z_scatter`` is ``NaN``. Objects without valid
    lines return ``NaN`` in all columns.

    Examples
    --------
    Redshift from the Balmer lines weighted by their flux:

    >>> z_df = redshift_calculation(sample, line_list=["H1_4861A", "H1_6563A"], weight_parameter="profile_flux")

    Redshift from all the lines in a log file with a velocity precision cut of ~30 km/s:

    >>> z_df = redshift_calculation("lines_log.txt", max_centroid_err_frac=1e-4)

    """

    lines_frame = check_file_dataframe(lines_frame, copy_input=False)
    if not isinstance(lines_frame, pd.DataFrame):
        if str(type(lines_frame)) in ["<class 'lime.observations.Spectrum'>", "<class 'lime.observations.Cube'>", "<class 'lime.observations.Sample'>"]:
            lines_frame = lines_frame.frame
        else:
            raise LiMe_Error(f'The input variable is not recognized as a dataframe: \n{lines_frame}')

    # Check if single or multi-index
    sample_check = isinstance(lines_frame.index, pd.MultiIndex)

    # Check the weighted parameter presence
    if weight_parameter is not None:
        if weight_parameter not in lines_frame.columns:
            raise LiMe_Error(f'The parameter {weight_parameter} is not found on the input lines log headers')

    # Check input line is not a string
    line_list = np.array(line_list, ndmin=1) if isinstance(line_list, str) else line_list

    if sample_check:
        levels = lines_frame.index.names
        id_list = lines_frame.index.droplevel(levels[-1]).unique()
    else:
        id_list = np.array([obj_label])
        levels = None

    # Container for redshifts
    z_df = pd.DataFrame(index=id_list, columns=['z_mean', 'z_std', 'n_lines', 'lines', 'weight', 'z_scatter'])
    if sample_check:
        z_df.rename_axis(index=levels[:-1], inplace=True)

    # Loop through the ids
    for idx in id_list:

        # Slice to the object log
        if not sample_check:
            df_slice = lines_frame
        else:
            df_slice = lines_frame.xs(idx, level=levels[0])

        # Get the lines requested
        if line_list is not None:
            idcs_slice = df_slice.index.isin(line_list)
            df_slice = df_slice.loc[idcs_slice]

        # Exclude lines which failed to be measured
        df_slice = df_slice.loc[df_slice.profile_flux_err.notnull()]

        # Exclude error lines:
        if max_centroid_err_frac is not None:
            idcs_slice = df_slice.center_err.to_numpy() / df_slice.center.to_numpy() <= max_centroid_err_frac
            df_slice = df_slice.loc[idcs_slice]

        # Check there are lines
        n_lines = len(df_slice.index)
        if n_lines > 0:
            z_array = (df_slice['center']/df_slice['wavelength'] - 1).to_numpy()
            z_err_array = df_slice.center_err.to_numpy() / df_slice.wavelength.to_numpy()
            line_array = df_slice.index.to_numpy()

            # Just one line
            if n_lines == 1:
                z_mean = z_array[0]
                z_std = z_err_array[0]
                z_scatter = np.nan

            # Multiple lines
            else:

                # Use weight parameter if requested
                w_array = np.ones(n_lines) if weight_parameter is None else df_slice[weight_parameter].to_numpy()

                # Use only positive weighted points.
                idcs_pos = w_array > 0
                w_array = w_array[idcs_pos]
                z_array, z_err_array, line_array = z_array[idcs_pos], z_err_array[idcs_pos], line_array[idcs_pos]

                # Formal nominal and uncertainty values
                w_sum = np.sum(w_array)
                z_mean = np.sum(w_array * z_array)/w_sum
                z_std = np.sqrt(np.sum(np.square(w_array) * np.square(z_err_array))) / w_sum

                # Scatter calculation (general, un-normalized weights)
                sum_w2 = np.sum(np.square(w_array))
                n_eff = np.square(w_sum) / sum_w2  # Kish effective sample size
                if n_eff > 1:
                    w_var = w_sum * np.sum(w_array * np.square(z_array - z_mean)) / (np.square(w_sum) - sum_w2)
                    z_scatter = np.sqrt(w_var) / np.sqrt(n_eff)  # error on the mean from line disagreement
                else:
                    z_scatter = np.nan

            # Lines used in the measurement
            obs_line_list = ','.join(list(line_array))

        else:
            z_mean, z_std, z_scatter, obs_line_list = np.nan, np.nan, np.nan, None

        # Add to dataframe
        z_df.loc[idx, 'z_mean':'z_scatter'] = z_mean, z_std, n_lines, obs_line_list, weight_parameter, z_scatter

    return z_df


def compute_FWHM0(idx_peak, spec_flux, delta_wave, cont_flux, emission_check=True):

    """

    :param idx_peak:
    :param spec_flux:
    :param delta_wave:
    :param cont_flux:
    :param emission_check:
    :return:
    """

    i = idx_peak
    i_final = 0 if delta_wave < 0 else spec_flux.size - 1

    if emission_check:
        while (spec_flux[i] >= cont_flux[i]) and (i != i_final):
            i += delta_wave
    else:
        while (spec_flux[i] <= cont_flux[i]) and (i != i_final):
            i += delta_wave

    return i


def res_power_approx(wavelength_arr):

    """
    Estimate the spectral resolving power R = λ / Δλ approximation for a wavelength array.

    The dispersion per pixel (Δλ/pixel) is computed from the finite differences
    of the wavelength array. The resolution element is assumed to be Nyquist-sampled
    by 2 pixels, so the FWHM resolution element is 2 * (Δλ/pixel), giving:

        R ≈ λ / (2 * Δλ_pixel)

    Note: This is an approximation. The true R depends on the slit width,
    detector sampling, and optical quality of the spectrograph. For precise
    instrumental broadening estimates, an empirical LSF from arc/sky lines
    is preferred.

    Parameters
    ----------
    wavelength_arr : np.ndarray
        1D array of wavelengths, assumed to be in a consistent unit (e.g. Å).
        Must be monotonically increasing and uniformly or smoothly sampled.

    Returns
    -------
    res_power : np.ndarray
        1D array of resolving power R at each pixel, same shape as wavelength_arr.
        Dimensionless.

    Notes
    -----
    - The last pixel is extrapolated by repeating the second-to-last dispersion
      value, since np.ediff1d produces N-1 differences for an N-element array.
    - If the wavelength array has non-uniform sampling (e.g. from a non-linear
      dispersion solution), R will vary across the array accordingly.
    - Assumes 2 pixels per resolution element (Nyquist sampling). If your
      spectrograph samples the LSF with a different number of pixels, replace
      the factor of 2 with the appropriate value.

    Examples
    --------
    >>> wave = np.linspace(4000, 7000, 3000)   # 1 Å/pixel
    >>> R = res_power_approx(wave)
    >>> print(R[0])   # expect ~2000 at 4000 Å with 1 Å/pixel dispersion
    2000.0

    """

    delta_lambda = np.ediff1d(wavelength_arr, to_end=0)
    delta_lambda[-1] = delta_lambda[-2]
    return wavelength_arr / (2 * delta_lambda)


def blended_label_from_log(line, log):

    # Default values: single line
    blended_check = False
    group_label = None

    if line in log.index:

        if 'group_label' in log.columns:

            if log.loc[line, 'group_label'] == 'none':
                group_label = None
            elif line.endswith('_m'):
                group_label = log.loc[line, 'group_label']
            else:
                blended_check = True
                group_label = log.loc[line, 'group_label']
    else:
        # TODO this causes and error if we forget the '_b' componentes in the configuration file need to check input cfg
        _logger.warning(f'The line {line} was not found on the input log. If you are specifying the components of a '
                        f'blended line in the fitting configuration, make sure you are not missing the "_b" subscript')

    return blended_check, group_label


def unit_conversion(in_units, out_units, wave_array=None, flux_array=None, dispersion_units=None, decimals=None):

    """
    Convert a wavelength or flux array from one physical unit to another.

    This function converts input quantities (wavelength or flux) from ``in_units`` to
    ``out_units`` using the `Astropy Units module
    <https://docs.astropy.org/en/stable/units/>`_.
    For flux conversions, the user must also provide the corresponding wavelength array
    and its dispersion units to correctly apply the spectral-density equivalency.

    Parameters
    ----------
    in_units : str
        Units of the input array. Must be a valid `Astropy unit string
        <https://docs.astropy.org/en/stable/units/#module-astropy.units>`_ (e.g.,
        ``"Angstrom"``, ``"Hz"``, ``"Jy"``, ``"erg / (s cm2 Angstrom)"``).
    out_units : str
        Target units for the conversion. Must also be a valid Astropy unit string.
    wave_array : numpy.ndarray, optional
        Wavelength array. Required for flux conversions (``flux_array`` not ``None``).
        Used to define the frequency–wavelength relationship in the conversion.
    flux_array : numpy.ndarray, optional
        Flux array to convert. If ``None``, the function assumes that the conversion
        applies to ``wave_array`` instead.
    dispersion_units : str, optional
        Units of the wavelength array, required when converting flux densities (e.g.,
        ``"Angstrom"`` or ``"Hz"``). Used to define the spectral density equivalency.
    decimals : int, optional
        Number of decimal places to round the output values. If ``None``, no rounding
        is applied.

    Returns
    -------
    numpy.ndarray
        Converted array (wavelength or flux) expressed in ``out_units`` and stripped
        of unit metadata.

    Notes
    -----
    - The conversion is performed through `astropy.units.Unit` objects and their corresponding equivalencies:
        * For wavelength conversions: ``astropy.units.spectral()``.
        * For flux conversions: ``astropy.units.spectral_density(wave_array)``.
    - Ensure that both input and output units are compatible for the desired
      transformation (e.g., wavelength ↔ frequency or flux per unit wavelength ↔ flux per unit frequency).
    - When converting flux densities, always provide both ``wave_array`` and
      ``dispersion_units`` to avoid unit-equivalency errors.

    Examples
    --------
    Convert wavelength from Angstroms to nanometers:

    >>> import numpy as np
    >>> wave_nm = unit_conversion("Angstrom", "nm", wave_array=np.array([5000, 6000]))
    >>> wave_nm
    array([500., 600.])

    Convert flux density from Fλ (erg s⁻¹ cm⁻² Å⁻¹) to Fν (erg s⁻¹ cm⁻² Hz⁻¹):

    >>> flux_fnu = unit_conversion("erg / (s cm2 Angstrom)", "erg / (s cm2 Hz)",
    ...                            wave_array=np.array([5000, 6000]),
    ...                            flux_array=np.array([1e-14, 2e-14]),
    ...                            dispersion_units="Angstrom", decimals=5)
    >>> flux_fnu
    array([3.33e-27, 6.67e-27])
    """

    # Converting the wavelength array
    if flux_array is None:
        input_array = wave_array * au.Unit(in_units)
        output_array = input_array.to(au.Unit(out_units), equivalencies=au.spectral())

    # Converting the flux array
    else:
        input_array = flux_array * au.Unit(in_units)
        dispersion_array = wave_array * au.Unit(dispersion_units)
        output_array = input_array.to(au.Unit(out_units), au.spectral_density(dispersion_array))

    # Remove the units
    output_array = output_array.value

    # Round to decimal places
    output_array = output_array if decimals is None else np.round(output_array, decimals)

    return output_array


def parse_unit_convertion(observation, wave_units_out, flux_units_out):

    # Recover the pixel mask
    pixel_mask = observation.flux.mask

    # Remove existing normalization
    old_norm = observation.norm_flux if ((observation.norm_flux != 1) and (observation.norm_flux is not None)) else 1
    input_wave = observation.wave if pixel_mask is None else observation.wave.data
    input_flux = observation.flux * old_norm if pixel_mask is None else observation.flux.data * old_norm

    if observation.err_flux is not None:
        input_err = observation.err_flux * old_norm if pixel_mask is None else observation.err_flux * old_norm
    else:
        input_err = None

    # Get the new units or use old
    wave_units_out = observation.units_wave if wave_units_out is None else wave_units_out
    flux_units_out = observation.units_flux if flux_units_out is None else flux_units_out

    # Flux conversion
    if flux_units_out != observation.units_flux:

        # Spectrum
        if len(input_flux.shape) == 1:
            # Flux conversion
            output_flux = unit_conversion(observation.units_flux, flux_units_out, wave_array=input_wave,
                                          flux_array=input_flux, dispersion_units=observation.units_wave)

            # Flux uncertainty conversion
            output_err = None if input_err is None else unit_conversion(observation.units_flux, flux_units_out,
                                                                        wave_array=input_wave,
                                                                        flux_array=input_err,
                                                                        dispersion_units=observation.units_wave)
        # Cube
        elif len(input_flux.shape) == 3:
            output_flux = np.empty_like(input_flux)
            output_err = np.empty_like(input_err) if input_err is not None else None
            for i in np.arange(input_flux.shape[0]):
                output_flux[i, :, :] = unit_conversion(observation.units_flux, flux_units_out, wave_array=input_wave[i],
                                                       flux_array=input_flux[i, :, :], dispersion_units=observation.units_wave)

                if input_err is not None:
                    output_err[i, :, :] = unit_conversion(observation.units_flux, flux_units_out, wave_array=input_wave[i],
                                                          flux_array=input_err[i, :, :],
                                                          dispersion_units=observation.units_wave)

        # Not recognized
        else:
            raise LiMe_Error(f'Input flux for unit conversion array size is not recognized:\n'
                             f'-- Please use 1-dimension array for lime.Spectrum and 3-dimension array for lime.Cube')

    else:
        output_flux, output_err = input_flux, input_err

    # Wavelength conversion
    if wave_units_out != observation.units_wave:
        output_wave = unit_conversion(observation.units_wave, wave_units_out, wave_array=input_wave)
    else:
        output_wave = input_wave

    return wave_units_out, flux_units_out, output_wave, output_flux, output_err, pixel_mask


def join_fits_files(log_file_list, output_address, delete_after_join=False, levels=['id', 'line']):

    """
    This functions combines multiple log files into single *.fits* file. The user can request to the delete the individual
    logs after the individual logs have been combined.

    If the case of individual *.fits* the function loop through the individual HDU and add them to the output file. Currently,
    this is not available to other multi-page files (such as .xlsx or .asdf)

    :param log_file_list: Input list of log files.
    :type log_file_list: list

    :param output_address: String or path for the output combined log file.
    :type output_address: str, Path, optional

    :param delete_after_join: Delete individual files after joining them. The default value is False
    :type output_address: bool, optional

    :param levels: Indexes name list for MultiIndex dataframes. The default value is ['id', 'line'].
    :type levels: list, optional

    :return:

    """

    # Confirm is a path
    output_address = Path(output_address)

    # Create new HDU for the combined file with a new PrimaryHDU
    hdulist = fits.HDUList([fits.PrimaryHDU()])

    # Progress bar
    n_log = len(log_file_list)
    pbar = ProgressBar('bar', f'log files combined')

    # Iterate through the file paths, open each FITS file, and append the non-primary HDUs to hdulist
    missing_files = []
    for i, log_path in enumerate(log_file_list):

        log_path = Path(log_path)
        pbar.output_message(i, n_log, pre_text="", post_text=None)

        if log_path.is_file():

            ext = log_path.suffix

            # Fits file
            if ext == '.fits':
                with fits.open(log_path) as hdul:
                    for j, hdu in enumerate(hdul):
                        if j == 0:
                            if not isinstance(hdu, fits.PrimaryHDU):
                                hdu_i = fits.BinTableHDU(data=hdu.data, header=hdu.header, name=hdu.name,
                                                         character_as_bytes=False)
                            else:
                                hdu_i = None

                        else:
                            hdu_i = fits.BinTableHDU(data=hdu.data, header=hdu.header, name=hdu.name,
                                                      character_as_bytes=False)
                        # Append
                        if hdu_i is not None:
                            hdulist.append(hdu_i)

            # Remaining types
            else:
                df_i = load_frame(log_path, levels=levels)
                name_i = log_path.stem
                hdu_i = log_to_HDU(df_i, ext_name=name_i)

                # Append
                if hdu_i is not None:
                    hdulist.append(hdu_i)

            # Append to the list
            # with fits.open(log_path) as hdulist_i:
            #
            #     for i, hdu in enumerate(hdulist_i):
            #         if i == 0:
            #             if not isinstance(hdu, fits.PrimaryHDU):
            #                 hdulist.append(fits.TableHDU(data=hdu.data, header=hdu.header, name=hdu.name))
            #         else:
            #             hdulist.append(fits.TableHDU(data=hdu.data, header=hdu.header, name=hdu.name))

        else:
            missing_files.append(log_path)

    # Save to a combined file
    hdulist.writeto(output_address, overwrite=True, output_verify='ignore')
    hdulist.close()

    # Warn of missing files
    if len(missing_files) > 0:
        _logger.info(f"Warning these files were missing: {missing_files}")

    # Delete individual files if requested
    if delete_after_join:
        if len(missing_files) == 0:
            for log_path in log_file_list:
                log_path.unlink()
        else:
            _logger.info("The individual masks won't be deleted")

    return


def check_units(units_wave, units_flux):

    # Check if input are already astropy units
    units_wave = au.Unit(units_wave) if not isinstance(units_wave, (IrreducibleUnit, CompositeUnit, Unit)) else units_wave
    units_flux = au.Unit(units_flux) if not isinstance(units_flux, (IrreducibleUnit, CompositeUnit, Unit)) else units_flux

    return units_wave, units_flux


def save_parameter_maps(lines_log_file, output_folder, param_list, line_list, mask_file=None, mask_list='all',
                        image_shape=None, log_ext_suffix='_LINELOG', spaxel_fill_value=np.nan, output_file_prefix=None,
                        header=None, wcs=None):

    """
    Convert the measurements from a cube FITS log into 2D parameter maps.

    For each requested parameter in ``param_list`` and each line in ``line_list``,
    this function builds a 2D image (spaxel grid) by reading the per-spaxel
    measurement pages from ``lines_log_file``. The resulting images are written
    as multi-extension FITS files to ``output_folder``—one output file per
    parameter, with one ImageHDU page per line.

    Spaxels to include can be specified via a spatial mask FITS file
    (``mask_file``). If multiple mask extensions exist, select a subset with
    ``mask_list`` or use ``'all'`` to include all masks. If no mask is provided,
    you must supply ``image_shape=(ny, nx)`` to define the output grid (this computation can be lengthy).

    Parameters
    ----------
    lines_log_file : str or pathlib.Path
        Path to the FITS file containing per-spaxel line measurements.
        Each spaxel must be stored in an extension named
        ``"{j}-{i}{log_ext_suffix}"`` (e.g., ``"25-30_LINELOG"``).
    output_folder : str or pathlib.Path
        Existing directory where output parameter maps will be saved.
    param_list : list of str
        Measurement fields to extract and map (e.g., ``["flux", "EW", "v_med"]``).
        These must be columns present in each spaxel page of ``lines_log_file``.
    line_list : list of str
        Line labels to include as pages in the output files. Each label must
        appear in the spaxel log’s ``index`` (line name) column.
    mask_file : str or pathlib.Path, optional
        FITS file with one or more binary masks (nonzero→included). If provided,
        only spaxels selected by the union of masks in ``mask_list`` are mapped.
    mask_list : {'all'} or list of str, optional
        Which mask extensions from ``mask_file`` to use. ``'all'`` (default)
        includes every non-PRIMARY extension. Otherwise, provide a list of
        extension names.
    image_shape : tuple of int, optional
        Output image shape ``(ny, nx)`` used when no ``mask_file`` is provided.
        Required if ``mask_file`` is ``None``.
    log_ext_suffix : str, optional
        Suffix used in spaxel extension names inside ``lines_log_file``.
        Default is ``"_LINELOG"``.
    spaxel_fill_value : float, optional
        Value used to fill pixels with missing data or spaxels not found in
        the log. Default is ``numpy.nan``.
    output_file_prefix : str, optional
        Prefix prepended to each output filename. For parameter ``P``, the file
        is saved as ``{prefix}{P}.fits``. Default is ``None`` (no prefix).
    header : dict, optional
        Extra header cards to add. If a key matching ``"{param}-{line}"`` exists,
        that nested dict is used for that page; otherwise ``header`` is treated
        as a global header for all pages of a parameter file.
    wcs : astropy.wcs.WCS, optional
        WCS used to populate spatial coordinate keywords in each ImageHDU header.
        See `Astropy WCS <https://docs.astropy.org/en/stable/wcs/index.html>`_.

    Returns
    -------
    None
        Writes one FITS file per parameter to ``output_folder``. Each file
        contains an ImageHDU per line in ``line_list``.

    Notes
    -----
    - **Spaxel HDU naming:** The function expects pages in the ``lines_log_file`` to
      be named exactly ``"{j}-{i}{log_ext_suffix}"`` where ``j`` and ``i`` are
      integer **(row, column)** indices of the cube spaxel.
    - **Mask handling:** When ``mask_file`` includes multiple mask extensions,
      the selected masks are combined (logical OR) to form the spaxel set.
    - **Headers:** Each page includes ``LINE`` (line label) and ``PARAM`` (parameter
      name). WCS metadata are added if ``wcs`` is provided. Custom header cards
      from ``header`` are merged afterward.

    Examples
    --------
    Create maps for flux and velocity dispersion of two lines, using all masks:

    >>> save_parameter_maps(
    ...     lines_log_file="linelog.fits",
    ...     output_folder="maps/",
    ...     param_list=["flux", "sigma"],
    ...     line_list=["O3_5007A", "H1_6563A"],
    ...     mask_file="spatial_masks.fits",
    ...     mask_list="all",
    ...     log_ext_suffix="_LINELOG",
    ...     output_file_prefix="galaxy_"
    ... )

    Build maps without a mask file (provide image shape explicitly):

    >>> save_parameter_maps(
    ...     lines_log_file="linelog.fits",
    ...     output_folder="maps/",
    ...     param_list=["EW"],
    ...     line_list=["H1_4861A"],
    ...     image_shape=(74, 76)
    ... )
    """

    assert Path(lines_log_file).is_file(), f'- ERROR: lines log at {lines_log_file} not found'
    assert Path(output_folder).is_dir(), f'- ERROR: Output parameter maps folder {output_folder} not found'

    # Compile the list of voxels to recover the provided masks
    if mask_file is not None:

        assert Path(mask_file).is_file(), f'- ERROR: mask file at {mask_file} not found'

        with fits.open(mask_file) as maskHDUs:

            # Get the list of mask extensions
            if mask_list == 'all':
                if ('PRIMARY' in maskHDUs) and (len(maskHDUs) > 1):
                    mask_list = []
                    for i, HDU in enumerate(maskHDUs):
                        mask_name = HDU.name
                        if mask_name != 'PRIMARY':
                            mask_list.append(mask_name)
                    mask_list = np.array(mask_list)
                else:
                    mask_list = np.array(['PRIMARY'])
            else:
                mask_list = np.array(mask_list, ndmin=1)

            # Combine all the mask voxels into one
            for i, mask_name in enumerate(mask_list):
                if i == 0:
                    mask_array = maskHDUs[mask_name].data
                    image_shape = mask_array.shape
                else:
                    assert image_shape == maskHDUs[mask_name].data.shape, '- ERROR: Input masks do not have the same dimensions'
                    mask_array += maskHDUs[mask_name].data

            # Convert to boolean
            mask_array = mask_array.astype(bool)

            # List of spaxels in list [(idx_j, idx_i), ...] format
            spaxel_list = np.argwhere(mask_array)

    # No mask file is provided and the user just defines an image size tupple (nY, nX)
    else:
        mask_array = np.ones(image_shape).astype(bool)
        spaxel_list = np.argwhere(mask_array)

    # Generate containers for the data:
    images_dict = {}
    for param in param_list:

        # Make sure is an array and loop throuh them
        for line in line_list:
            images_dict[f'{param}-{line}'] = np.full(image_shape, spaxel_fill_value)

    # Loop through the spaxels and fill the parameter images
    n_spaxels = spaxel_list.shape[0]
    spaxel_range = np.arange(n_spaxels)
    pbar = ProgressBar('bar', f'spaxels from file')

    with fits.open(lines_log_file) as logHDUs:

        for i_spaxel in spaxel_range:
            idx_j, idx_i = spaxel_list[i_spaxel]
            spaxel_ref = f'{idx_j}-{idx_i}{log_ext_suffix}'

            post_text = f'"{lines_log_file}" read ({n_spaxels} total)'
            pbar.output_message(i_spaxel, n_spaxels, pre_text="", post_text=post_text)

            # progress_bar(i_spaxel, n_spaxels, post_text=f'of spaxels from file ({lines_log_file}) read ({n_spaxels} total spaxels)')

            # Confirm log extension exists
            if spaxel_ref in logHDUs:

                # Recover extension data
                log_data = logHDUs[spaxel_ref].data
                log_lines = log_data['index']

                # Loop through the parameters and the lines:
                for param in param_list:
                    idcs_log = np.argwhere(np.isin(log_lines, line_list))
                    for i_line in idcs_log:
                        images_dict[f'{param}-{log_lines[i_line][0]}'][idx_j, idx_i] = log_data[param][i_line][0]

    # New line after the rustic progress bar
    print()

    # Recover coordinates from the wcs to store in the headers:
    hdr_coords = extract_wcs_header(wcs, drop_axis='spectral')

    # Save the parameter maps as individual fits files with one line per page
    output_file_prefix = '' if output_file_prefix is None else output_file_prefix
    for param in param_list:

        # Primary header
        paramHDUs = fits.HDUList()
        paramHDUs.append(fits.PrimaryHDU())

        # ImageHDU for the parameter maps
        for line in line_list:

            # Create page header with the default data
            hdr_i = fits.Header()
            hdr_i['LINE'] = (line, 'Line label')
            hdr_i['PARAM'] = (param, 'LiMe parameter label')

            # Add WCS information
            if hdr_coords is not None:
                hdr_i.update(hdr_coords)

            # Add user information
            if header is not None:
                page_hdr = header.get(f'{param}-{line}', None)
                page_hdr = header if page_hdr is None else page_hdr
                hdr_i.update(page_hdr)

            # Create page HDU entry
            HDU_i = fits.ImageHDU(name=line, data=images_dict[f'{param}-{line}'], header=hdr_i, ver=1)
            paramHDUs.append(HDU_i)

        # Write to new file
        output_file = Path(output_folder)/f'{output_file_prefix}{param}.fits'
        paramHDUs.writeto(output_file, overwrite=True, output_verify='fix')

    return


def extract_wcs_header(wcs, drop_axis=None):

    if wcs is not None:

        # Remove 3rd dimensional axis if present
        if drop_axis is not None:
            if drop_axis == 'spectral':
                input_wcs = wcs.dropaxis(2) if wcs.naxis == 3 else wcs
            elif drop_axis == 'spatial':
                if wcs.naxis == 3:
                    input_wcs = wcs.dropaxis(1)
                    input_wcs = wcs.dropaxis(0)
            else:
                raise LiMe_Error(f'Fits coordinates axis: "{drop_axis}" not recognized. Please use: "spectral" or'
                                 f' "spatial"')

        else:
            input_wcs = wcs

        # Convert to HDU header
        hdr_coords = input_wcs.to_fits()[0].header

    else:
        hdr_coords = None

    return hdr_coords



def empty_frame(kind='flux'):
    frame = pd.DataFrame(np.empty(0, dtype=_FRAME_DTYPES[kind]))
    frame.attrs['kind'] = kind
    return frame


def check_file_dataframe(df_variable, ext='LINEFRAME', sample_levels=['id', 'line'], copy_input=True, review_df=True, units_wave=None):

    if isinstance(df_variable, pd.DataFrame):
        if copy_input:
            df_out = df_variable.copy()
        else:
            df_out = df_variable

    elif isinstance(df_variable, (str, Path)):
        input_path = Path(df_variable)
        if input_path.is_file():
            df_out = load_frame(df_variable, page=ext, levels=sample_levels)
        else:
            _logger.warning(f'Lines bands file not found at {df_variable}')
            df_out = None
    else:
        df_out = df_variable

    if review_df and isinstance(df_out, pd.DataFrame):

        # Infer the type if missing
        kind = assign_frame_kind(df_out)

        if df_out.index.size == 0:
            _logger.info('Lines frame with 0 entries')

        else:
            # Check the units
            if units_wave is not None:
                from lime.transitions import Line
                labels = df_out.index.get_level_values('line') if 'line' in df_out.index.names else df_out.index
                line_0 = Line.from_transition(labels[0], data_frame=df_out)
                if line_0.units_wave != units_wave:
                    _logger.critical(f'Different dispersion units in the spectrum dispersion ({units_wave}) '
                                     f'and lines frame {line_0.units_wave}')

            # Review the type
            match kind:

                case 'flux' | 'opacity' | 'bands':
                    if _kind_span(df_out, kind) is None:
                        first, last = _KIND_COLUMNS[kind]
                        _logger.critical(f'Input lines frame is labeled as a "{kind}" type but it does not have '
                                         f'the expected "{first}" to "{last}" columns')

                case None:
                    pass                    # unrecognized columns, left unlabeled

                case other:
                    _logger.warning(f'Unrecognized lines frame kind "{other}"')

    return df_out


def is_luminosity_unit(units):
    units = au.Unit(units)
    return units.is_equivalent(au.Unit('LLAM')) or units.is_equivalent(au.Unit('LNU'))


def flux_to_luminosity(flux, err_flux, flux_units, distance):

    d = distance if isinstance(distance, au.Quantity) else distance * au.Mpc
    flux_units = au.Unit(flux_units)

    if flux_units.is_equivalent(au.Unit('FLAM')):
        lum_units = au.Unit('LLAM')
    elif flux_units.is_equivalent(au.Unit('FNU')):
        lum_units = au.Unit('LNU')
    else:
        raise ValueError(f'Cannot convert "{flux_units}" to luminosity: only energy flux densities '
                         f'(FLAM, FNU, Jy, ...) are supported.')

    factor = (4 * np.pi * d**2 * flux_units).to(lum_units).value

    return flux * factor, err_flux * factor, lum_units


class ProgressBar:

    def __init__(self, message_type=None, count_type='bar'):

        self.output_message = None
        self.count_type = count_type

        if message_type is None:
            self.output_message = self.no_output

        if message_type == 'bar':
            self.output_message = self.progress_bar

        if message_type == 'counter':
            self.output_message = self.counter

        return

    def progress_bar(self, i, i_max, pre_text, post_text, n_bar=10):

        post_text = "" if post_text is None else post_text

        j = (i + 1) / i_max
        stdout.write('\r')
        message = f'[{"=" * int(n_bar * j):{n_bar}s}] {int(100 * j)}% of {self.count_type} {post_text}'
        stdout.write(message)
        stdout.flush()

        return

    def no_output(self, i, i_max, pre_text, post_text, n_bar=10):

        return

    def counter(self, i, i_max, pre_text, post_text, n_bar=10):

        print(post_text)

        return


def cropping_spectrum(crop_waves, crop_flux, input_wave, input_flux, input_err, pixel_mask, exclude_mask=True):

    if crop_waves is not None:
        # TODO warning message
        idx_min = np.searchsorted(input_wave, crop_waves[0]) if crop_waves[0] != 0 else 0
        idx_max = np.searchsorted(input_wave, crop_waves[1]) if crop_waves[1] != -1 else None

        idcs_crop = (idx_min, idx_max)
        input_wave = input_wave[idcs_crop[0]:idcs_crop[1]]

        # Spectrum
        if len(input_flux.shape) == 1:
            input_flux = input_flux[idcs_crop[0]:idcs_crop[1]]
            if input_err is not None:
                input_err = input_err[idcs_crop[0]:idcs_crop[1]]

        # Cube
        elif len(input_flux.shape) == 3:
            input_flux = input_flux[idcs_crop[0]:idcs_crop[1], :, :]
            if input_err is not None:
                input_err = input_err[idcs_crop[0]:idcs_crop[1], :, :]

        # Not recognized
        else:
            raise LiMe_Error(f'The dimensions of the input flux are {input_flux.shape}. LiMe only recognized flux 1D '
                             f'arrays for Spectrum objects and 3D arrays for Cube objects')

        if pixel_mask is not None:
            pixel_mask = pixel_mask[idcs_crop[0]:idcs_crop[1]]

    if crop_flux is not None:

        # Validate percentiles
        for perctl, name in zip(crop_flux, ("Min percentile", "Max percentile")):
            if not np.isscalar(perctl):
                raise TypeError(f"{name} must be a scalar.")
            if not (0.0 <= perctl <= 100):
                raise ValueError(f"{name} must be in the range [0, 100].")

        if crop_flux[0] >= crop_flux[1]:
            raise ValueError(f"The lower percentile limit ({crop_flux[0]}) must be  must be smaller than upper limit "
                             f"({crop_flux[1]}).")

        # Clip the flux to the limits
        if exclude_mask:
            lo, hi = np.percentile(input_flux[~pixel_mask], crop_flux)
            input_flux[~pixel_mask] = np.clip(input_flux[~pixel_mask], lo, hi)
        else:
            lo, hi = np.nanpercentile(input_flux, crop_flux)
            input_flux = np.clip(input_flux, lo, hi)

    return input_wave, input_flux, input_err, pixel_mask



_C_KMS = 299792.458
_GAUSS_LSF_KEYS = ('R', 'fwhm', 'sigma')


def check_lsf_type(lsf, lsf_nsub=None, wave=None):

    """
    Convert the user LSF input into a lime LSF object:

    - ``None``: no LSF.
    - ``LSF`` object: used as it is (a new ``lsf_nsub`` overwrites the one stored).
    - ``str`` or ``Path``: HST/COS style table file.
    - ``float`` or ``int``: Gaussian LSF with this resolving power R = c/FWHM.
    - ``dict``: Gaussian LSF with one of the keys ``"R"``, ``"fwhm"`` (km/s) or ``"sigma"`` (km/s).

    The Gaussian LSF is tabulated on the input ``wave`` array (the spectrum wavelengths in Angstroms).
    """

    # No LSF
    if lsf is None:
        return None

    # LiMe LSF object (a new nsub overwrites the one stored)
    if isinstance(lsf, LSF):
        return lsf if lsf_nsub is None else lsf.copy(nsub=lsf_nsub)

    # HST/COS style table file
    if isinstance(lsf, (str, Path)):
        return LSF.from_file(lsf, 1 if lsf_nsub is None else lsf_nsub)

    # Gaussian LSF: resolving power or {"R"|"fwhm"|"sigma"}
    if isinstance(lsf, (int, float, dict)) and not isinstance(lsf, bool):
        if wave is None:
            raise LiMe_Error('A Gaussian LSF requires the spectrum wavelength array')

        gauss_kwargs = lsf if isinstance(lsf, dict) else {'R': lsf}
        if (len(gauss_kwargs) != 1) or (next(iter(gauss_kwargs)) not in _GAUSS_LSF_KEYS):
            raise LiMe_Error(f'The Gaussian LSF dictionary must have one of the keys: {", ".join(_GAUSS_LSF_KEYS)} '
                             f'(input: {gauss_kwargs})')

        return LSF.from_resolution(wave, nsub=1 if lsf_nsub is None else lsf_nsub, **gauss_kwargs)

    raise LiMe_Error(f'The input LSF must be the address of an HST/COS style table, a lime LSF object, a resolving '
                     f'power or a dictionary with "R", "fwhm" or "sigma" (input type: {type(lsf)})')



class LSF:

    """
    Instrument line spread function (LSF) from an HST/COS style table.

    The first row of the table has the wavelengths (in Angstroms) where the LSF is tabulated and each column below
    has the kernel at that wavelength in pixel space. The kernel has ``nsub`` samples per spectrum pixel (VoigtFit
    ``nsub``). The kernels are normalized to unit area and a linear interpolator for the whole table provides the kernel
    at any wavelength (VoigtFit ``load_lsf``). Beyond the table limits the kernel at the closest table wavelength is used.

    Parameters
    ----------
    wave : numpy.ndarray
        Table wavelengths in Angstroms.
    kernel : numpy.ndarray
        Kernel table with shape ``(n_samples, wave.size)``. The number of samples must be odd.
    nsub : int, optional
        Number of kernel samples per spectrum pixel. Default is 1.
    fname : str, optional
        Address of the LSF table file.

    Examples
    --------
    Load an LSF table whose kernels are sampled at the native pixels of a spectrum rebinned by 6 pixels:

    >>> lsf = LSF.from_file("aa_LSFTable_G130M_1291_LP4_cn.dat", nsub=6)
    >>> kernel_arr = lsf(np.array([1250.0, 1300.0]))
    """

    def __init__(self, wave, kernel, nsub=1, fname=None):

        # Table data
        self.wave = np.atleast_1d(np.asarray(wave, dtype=float))
        self.kernel = np.asarray(kernel, dtype=float)
        self.kernel = self.kernel[:, None] if self.kernel.ndim == 1 else self.kernel
        self.nsub = nsub
        self.fname = None if fname is None else str(fname)
        self._interp = None

        # Check the table format
        if self.kernel.shape[1] != self.wave.size:
            raise LiMe_Error(f'The LSF table has {self.wave.size} wavelengths but {self.kernel.shape[1]} kernel columns')

        if self.kernel.shape[0] % 2 == 0:
            raise LiMe_Error(f'The LSF kernels must have an odd number of samples (input table: {self.kernel.shape[0]})')

        if (not float(nsub).is_integer()) or (nsub < 1):
            raise LiMe_Error(f'The LSF "nsub" must be a positive integer (input value: {nsub})')
        self.nsub = int(nsub)

        # Sort the table by wavelength and normalize the kernels to unit area
        idcs_sort = np.argsort(self.wave)
        self.wave, self.kernel = self.wave[idcs_sort], self.kernel[:, idcs_sort]
        self.kernel = self.kernel / self.kernel.sum(axis=0)

        # Linear interpolator for the whole table along the wavelength axis
        if self.wave.size > 1:
            self._interp = make_interp_spline(self.wave, self.kernel, k=1, axis=1)

        return

    @classmethod
    def from_file(cls, fname, nsub=1):

        """
        Load an LSF table in the HST/COS format: the first row has the table wavelengths in Angstroms and each column
        below has the kernel at that wavelength.
        """

        # Check the file
        fname = Path(fname)
        if not fname.is_file():
            raise LiMe_Error(f'The LSF table file was not found at: {fname}')

        # Read the table
        table = np.loadtxt(fname)

        return cls(table[0], table[1:], nsub, fname)

    @classmethod
    def from_resolution(cls, wave_arr, R=None, fwhm=None, sigma=None, nsub=1, n_sigma=5, n_table=25):

        """
        Gaussian LSF with a constant velocity width tabulated on the pixels of the input wavelength array.

        The kernel at each table wavelength is a Gaussian whose width in pixels is computed from the local pixel
        velocity width (VoigtFit float ``res`` kernel) and sampled with ``nsub`` samples per pixel.

        Parameters
        ----------
        wave_arr : numpy.ndarray
            Spectrum wavelength array in Angstroms.
        R : float, optional
            Resolving power R = c/FWHM.
        fwhm : float, optional
            Kernel FWHM in km/s.
        sigma : float, optional
            Kernel standard deviation in km/s.
        nsub : int, optional
            Number of kernel samples per spectrum pixel. Default is 1.
        n_sigma : float, optional
            Half-width of the kernel in units of its standard deviation. Default is 5 (VoigtFit).
        n_table : int, optional
            Number of table wavelengths across the spectrum. Default is 25.

        Examples
        --------
        >>> lsf = LSF.from_resolution(spec.wave.data, R=20000)
        >>> lsf = LSF.from_resolution(spec.wave.data, sigma=105 / 2.355, nsub=3)
        """

        # Check the width input
        if sum(item is not None for item in (R, fwhm, sigma)) != 1:
            raise LiMe_Error('Please provide one (and only one) of the Gaussian LSF widths: "R", "fwhm" or "sigma"')

        if sigma is None:
            fwhm = _C_KMS / R if fwhm is None else fwhm
            sigma = fwhm / 2.35482

        # Table wavelengths from the spectrum pixels
        wave_arr = np.asarray(wave_arr, dtype=float)
        width_arr = np.gradient(wave_arr)
        idcs = np.unique(np.linspace(0, wave_arr.size - 1, n_table).astype(int))

        # Kernel sigma in kernel samples (nsub per pixel) from the local pixel velocity width
        sigma_arr = sigma / (_C_KMS * width_arr[idcs] / wave_arr[idcs]) * nsub
        if sigma_arr.min() < 0.5:
            _logger.warning(f'The Gaussian LSF (sigma = {sigma:0.2f} km/s) is narrower than the spectrum sampling '
                            f'({sigma_arr.min():0.2f} kernel samples). Please increase the "nsub" sampling')

        # Odd number of samples covering n_sigma of the widest kernel
        half = int(np.ceil(n_sigma * sigma_arr.max()))
        x = np.arange(-half, half + 1)
        kernel = np.exp(-0.5 * np.square(x[:, None] / sigma_arr[None, :]))

        return cls(wave_arr[idcs], kernel, nsub)

    def __call__(self, wave_arr):

        """Normalized kernels at the input wavelengths (Angstroms) with shape ``(wave_arr.size, n_samples)``"""

        wave_arr = np.atleast_1d(np.asarray(wave_arr, dtype=float))

        # Single kernel table
        if self._interp is None:
            kernel_arr = np.repeat(self.kernel.T, wave_arr.size, axis=0)

        # Interpolate the table (constant beyond the limits)
        else:
            kernel_arr = self._interp(np.clip(wave_arr, self.wave[0], self.wave[-1])).T

        return kernel_arr / kernel_arr.sum(axis=1, keepdims=True)

    def copy(self, nsub=None, wave_factor=1):

        """LSF copy with a new sampling and/or the table wavelengths scaled (e.g. for a redshift correction)"""

        return LSF(self.wave * wave_factor, self.kernel, self.nsub if nsub is None else nsub, self.fname)

    def rebin(self, pixel_factor):

        """LSF for a spectrum whose pixels are ``pixel_factor`` times wider (None if the sampling cannot be matched)"""

        nsub_new = self.nsub * pixel_factor
        if (nsub_new < 1) or (np.abs(nsub_new - np.round(nsub_new)) > 0.01 * nsub_new):
            _logger.warning(f'The new pixels are {pixel_factor:0.3f} times wider than the original ones. This does not '
                            f'match the LSF sampling (nsub = {self.nsub}): the output spectrum does not include an LSF.')
            return None

        return self.copy(nsub=int(np.round(nsub_new)))

    def __repr__(self):

        file_str = 'table' if self.fname is None else Path(self.fname).name

        return (f'LSF({file_str}: {self.wave.size} wavelengths [{self.wave[0]:0.1f}, {self.wave[-1]:0.1f}] Angstrom, '
                f'{self.kernel.shape[0]} samples, nsub={self.nsub})')