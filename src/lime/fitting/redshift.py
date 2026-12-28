import logging

_logger = logging.getLogger('LiMe')

import numpy as np

from pathlib import Path
from lime.fitting.lines import gaussian_model
from lime.plotting.plots import redshift_key_evaluation
from lime.tools import res_power_approx

try:
    import aspect
    from aspect.zkey import redshift_key
    aspect_check = True
except ImportError:
    aspect_check = False


c_KMpS = 299792.458
k_gFWHM = 2 * np.sqrt(2 * np.log(2))


def comp_counter(arr_mask: np.ndarray) -> int:
    return np.sum(~arr_mask[:-1] & arr_mask[1:]) + arr_mask[0]


def compute_gaussian_ridges_orig(redshift, lines_lambda, wave_matrix, amp_arr, band_vsigma, resol_arr):

    # Compute the observed line wavelengths
    obs_lambda = lines_lambda * (1 + redshift)
    obs_lambda = obs_lambda[(obs_lambda > wave_matrix[0, 0]) & (obs_lambda < wave_matrix[0, -1])]

    if obs_lambda.size > 1:

        # Compute Gaussian centroids
        idcs_obs = np.searchsorted(wave_matrix[0, :], obs_lambda)
        mu_lines = wave_matrix[0, :][idcs_obs]

        # Compute Gaussian sigmas
        sigma_lines = mu_lines * (band_vsigma / c_KMpS) + mu_lines / (resol_arr[idcs_obs] * k_gFWHM)

        # Compute the Gaussian bands
        x_matrix = wave_matrix[:idcs_obs.size, :]
        gauss_matrix = gaussian_model(x_matrix, amp_arr, mu_lines[:, None], sigma_lines[:, None])
        gauss_arr = gauss_matrix.sum(axis=0)

        # Set maximum to 1:
        idcs_one = gauss_arr > 1
        gauss_arr[idcs_one] = 1

    else:
        gauss_arr = None

    return gauss_arr


def compute_gaussian_ridges(redshift, lines_lambda, wave_matrix, amp_arr, band_vsigma, resol_arr, Rmin_arr=None):

    # Compute the observed line wavelengths
    obs_lambda = lines_lambda * (1 + redshift)
    idcs_range = (obs_lambda > wave_matrix[0, 0]) & (obs_lambda < wave_matrix[0, -1])
    obs_lambda = obs_lambda[idcs_range]

    # Compute the line pixel locations
    idcs_obs = np.searchsorted(wave_matrix[0, :], obs_lambda)

    # Exclude lines whose observed resolving power is below their minimum requirement
    if Rmin_arr is not None:
        idcs_res = resol_arr[idcs_obs] >= Rmin_arr[idcs_range]
        idcs_obs = idcs_obs[idcs_res]

    if idcs_obs.size > 1:

        # Compute Gaussian centroids
        mu_lines = wave_matrix[0, :][idcs_obs]

        # Compute Gaussian sigmas
        sigma_lines = mu_lines * (band_vsigma / c_KMpS) + mu_lines / (resol_arr[idcs_obs] * k_gFWHM)

        # Compute the Gaussian bands
        x_matrix = wave_matrix[:idcs_obs.size, :]
        gauss_matrix = gaussian_model(x_matrix, amp_arr, mu_lines[:, None], sigma_lines[:, None])
        gauss_arr = gauss_matrix.sum(axis=0)

        # Set maximum to 1:
        idcs_one = gauss_arr > 1
        gauss_arr[idcs_one] = 1

    else:
        gauss_arr = None

    return gauss_arr


def compile_Rmin_arr(bands, map_bands_Rname=None):

    # No resolution constraints
    if map_bands_Rname is None:
        return None

    # Default entry (0) means no minimum resolving power requirement for that line
    Rmin_arr = np.zeros(bands.index.size)

    for R_min, name_list in map_bands_Rname.items():

        # Locate the named lines as row positions in the bands table
        idcs_lines = bands.index.get_indexer(name_list)

        # Check the constrained lines are present in the bands table
        idcs_missing = idcs_lines == -1
        if idcs_missing.any():
            missing = np.asarray(name_list)[idcs_missing]
            raise ValueError(f'map_bands_Rname lines {missing} not found in bands table')

        # Keep the strictest minimum if a line appears in several entries
        Rmin_arr[idcs_lines] = np.maximum(Rmin_arr[idcs_lines], R_min)

    return Rmin_arr


def redshift_key_method(spec, bands, z_min, z_max, delta_z, pred_arr, comps_list, band_vsigma, map_band_R=None,
                        sig_digits=2, plot_results=False, fig_cfg=None):

    """
    Redshift key measurement with aspect.zkey.redshift_key. Returns z_flux, z_pixel and z_flag, where the flag is
    0 (no lines), 1 (one line or no match), 2 (the two techniques disagree) or 3 (they agree).
    """

    # No detection array: the measurement is not possible
    if pred_arr is None:
        _logger.warning('The input spectrum does not have a components array from a previuos detection')
        return None, None, 0

    # Check the resolving power constraints lines are in the bands table (raises ValueError otherwise)
    compile_Rmin_arr(bands, map_band_R)

    # Inputs for the measurement
    wave_arr = spec.wave.data
    flux_mask = np.ma.getmaskarray(spec.flux)
    theo_lambda = bands.wavelength.to_numpy()
    line_labels = bands.index.to_numpy()

    # Run the measurement
    z_flux, z_pixel, z_flag, z_arr, flux_sum, pixel_count = redshift_key(wave_arr, spec.flux.data, pred_arr,
                                                                         theo_lambda, z_min=z_min, z_max=z_max,
                                                                         delta_z=delta_z, comps_list=comps_list,
                                                                         band_vsigma=band_vsigma,
                                                                         res_power=spec.res_power,
                                                                         line_labels=line_labels,
                                                                         map_band_R=map_band_R,
                                                                         sig_digits=sig_digits,
                                                                         flux_mask=flux_mask, return_curves=True)

    # Plot the redshift key for a measurement with two or more lines
    if plot_results and (z_flag >= 2):
        res_power = spec.res_power if spec.res_power is not None else res_power_approx(wave_arr)
        res_power = np.full(wave_arr.size, res_power) if np.isscalar(res_power) else res_power
        wave_matrix = np.tile(wave_arr, (theo_lambda.size, 1))
        Rmin_arr = compile_Rmin_arr(bands, map_band_R)
        flux_bands = compute_gaussian_ridges(z_flux, theo_lambda, wave_matrix, 1, band_vsigma, res_power,
                                             Rmin_arr=Rmin_arr)
        pixel_bands = compute_gaussian_ridges(z_pixel, theo_lambda, wave_matrix, 1, band_vsigma, res_power,
                                              Rmin_arr=Rmin_arr)
        components_number = np.array([aspect.cfg['shape_number'][comp] for comp in comps_list])
        mask = ~flux_mask & np.isin(pred_arr, components_number)
        redshift_key_evaluation(spec, z_arr, mask, z_flux, z_pixel, flux_bands, pixel_bands, flux_sum, pixel_count,
                                fname=plot_results if isinstance(plot_results, (str, Path)) else None, fig_cfg=fig_cfg)

    return z_flux, z_pixel, int(z_flag)


class RedshiftFitting:

    def __init__(self):

        return

    def redshift(self, bands, z_min=0, z_max=12, delta_z=None,  mode='key', comps_list=['emission', 'doublet-em'],
                 detection_only=True, band_vsigma=70, map_min_R=None, sig_digits=2, plot_results=False,
                 fig_cfg=None, return_flag=False):

        """
        Blind redshift measurement from the ASPECT components detection (aspect.zkey.redshift_key).

        Returns z_flux and z_pixel (the flux-sum and pixel-count redshifts). With return_flag=True it also returns
        z_flag: 0 no lines, 1 one line or no match, 2 the two techniques disagree, 3 they agree (relative tolerance
        0.05). The redshifts are np.nan for flags 0 and 1, and None if there is no components detection array.
        """

        # Check that ASPECT is available
        pred_arr = None
        if not aspect_check:
            _logger.warning("ASPECT has not been installed: the redshift key measurement is not available")

        # Get the features array
        elif self._spec.infer.pred_arr is None:
            _logger.warning("The observation does not have a components detection array please run ASPECT")

        else:
            pred_arr = self._spec.infer.pred_arr

        # Set the type of fitting and the components to use
        match mode:
            case 'key':
                z_flux, z_pixel, z_flag = redshift_key_method(self._spec, bands, z_min, z_max, delta_z, pred_arr,
                                                              comps_list, band_vsigma, map_band_R=map_min_R,
                                                              sig_digits=sig_digits, plot_results=plot_results,
                                                              fig_cfg=fig_cfg)

            case _:
                raise KeyError(f'Input redshift fitting technique "{mode}" is not recognized, please use: "key"')

        return (z_flux, z_pixel, z_flag) if return_flag else (z_flux, z_pixel)
