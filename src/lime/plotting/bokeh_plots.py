import logging
import numpy as np

from pathlib import Path
from pandas import isnull
from lime.transitions import label_decomposition, Line
from lime.plotting.format import theme
from lime.plotting.plots import frame_mask_switch, line_profile_generator
from lime.plotting.utils import color_selector, _NO_FIG
from lime.io import LiMe_Error
from lime.tools import check_file_dataframe
from lime.plotting.utils import parse_bands_arguments
from lime.fitting.lines import profiles_computation, linear_continuum_computation

try:
    from bokeh import plotting, palettes
    from bokeh.plotting import figure, output_file, save, show
    from bokeh.core.properties import value

    from bokeh import models
    from bokeh.models import ColumnDataSource, Legend, LegendItem, LogScale, Range1d, Label, GridPlot
    from bokeh.models import BoxAnnotation
    from bokeh.models import WheelZoomTool, PanTool, HoverTool, BoxSelectTool
    from bokeh.events import SelectionGeometry, DoubleTap
    from bokeh.io import curdoc
    from bokeh.io.state import curstate

    bokeh_check = True
except ImportError:
    bokeh_check = False

try:
    import aspect
    aspect_check = True
except:
    aspect_check = False



_logger = logging.getLogger('LiMe')

category_conf_styles = {0: 'dotted',
                        1: 'dashed',
                        2: 'solid'}



def ensure_list(x):
    return x if isinstance(x, list) else [x]


def extract_figures(figure_obj):
    # Normalize input (figure, list of figures, GridPlot, or nested layout) to a flat list of figures
    fig_list = []
    for item_obj in ensure_list(figure_obj):
        if item_obj is None:
            continue
        if isinstance(item_obj, GridPlot):
            fig_list += list(item_obj.select(dict(type=figure)))
        else:
            fig_list.append(item_obj)
    return fig_list


def select_tool(figure_obj, tool_name):
    tool_cls = getattr(models, tool_name)
    tools = [tool for tool in figure_obj.toolbar.tools if isinstance(tool, tool_cls)]
    return tools[0] if tools else None


def update_bokeh_figure(figure_obj, config_dict):

    if isinstance(figure_obj, GridPlot):
        figure_obj = extract_figures(figure_obj)

    # Set general figure properties
    for key, value in config_dict.items():

        # Dictionary based entries
        if isinstance(value, dict):
            match key:
                case "xaxis":
                    for item_obj in ensure_list(figure_obj):
                        if item_obj is not None:
                            for axis in item_obj.xaxis:  # Update all x-axes
                                for attr, val in value.items():
                                    setattr(axis, attr, val)

                case "yaxis":
                    for item_obj in ensure_list(figure_obj):
                        if item_obj is not None:
                            for axis in item_obj.yaxis:  # Update all y-axes
                                for attr, val in value.items():
                                    setattr(axis, attr, val)

                case "title":
                    for attr, val in value.items():
                        for item_obj in ensure_list(figure_obj):
                            if item_obj is not None:
                                setattr(item_obj.title, attr, val)

                case "xgrid":
                    for item_obj in ensure_list(figure_obj):
                        if item_obj is not None:
                            for grid in item_obj.xgrid:  # Update all x-grids
                                for attr, val in value.items():
                                    val = None if val == 'None' else val
                                    setattr(grid, attr, val)

                case "ygrid":
                    for item_obj in ensure_list(figure_obj):
                        if item_obj is not None:
                            for grid in item_obj.ygrid:  # Update all y-grids
                                for attr, val in value.items():
                                    val = None if val == 'None' else val
                                    setattr(grid, attr, val)

        # Single value entries
        else:
            if value is not None:
                match key:
                    case 'tools':
                        pass
                    case 'active_scroll':
                        figure_obj.toolbar.active_scroll = select_tool(figure_obj, value)
                    case 'active_drag':
                        figure_obj.toolbar.active_drag = select_tool(figure_obj, value)
                    case 'active_tap':
                        figure_obj.toolbar.active_tap = select_tool(figure_obj, value)
                    case _ :
                        if isinstance(figure_obj, list):
                            for ax in figure_obj:
                                if ax is not None:
                                    setattr(ax, key, value)
                        else:
                         setattr(figure_obj, key, value)

    return figure_obj


def save_close_fig_swicth(file_path, fig_obj, display_check):

    # Automatic display/saving
    if display_check:

        # Display
        if file_path is None:
            show(fig_obj)

        elif isinstance(file_path, (Path, str)):
            save(fig_obj, filename=file_path)

            # Close the figure in the case of printing
            if fig_obj is not None:
                show(fig_obj)

        # Keep the image on the memory
        else:
            _logger.info(f'Output file address is not recognized: {file_path} ({type(file_path)})')
            return

    # # Save or display the plot
    # if return_fig:
    #     return self.fig
    #
    # elif output_address is not None:
    #     save(self.fig, filename=output_address)
    #
    # else:
    #     # output_notebook()
    #     show(self.fig)

    return


def bokeh_bands(fig, bands, x, y, z_corr, redshift):

    # Open the bands file the bands
    match_log = check_file_dataframe(bands)

    # Crop the selection for the observation wavelength range
    w3_obs = match_log.w3.to_numpy() * (1 + redshift)
    w4_obs = match_log.w4.to_numpy() * (1 + redshift)
    idcs_valid = (w3_obs > x[0]) & (w4_obs < x[-1])

    # Plot the detected line peaks
    if 'signal_peak' in match_log.columns:
        idcs_peaks = match_log.loc[idcs_valid, 'signal_peak'].values.astype(int)
        fig.scatter(x[idcs_peaks] / z_corr, y[idcs_peaks] * z_corr, size=5, line_color=theme.colors['peak'], fill_color=None)

    # Get the line labels and the bands labels for the lines
    wave_array, latex = label_decomposition(match_log.index.values, params_list=('wavelength', 'latex_label'))
    idcs_band_limits = np.searchsorted(x, np.array([w3_obs / z_corr, w4_obs / z_corr]))

    # Loop through the detections and plot the names
    for i in np.arange(latex.size):
        fig.add_layout(BoxAnnotation(left=w3_obs[i]/z_corr, right=w4_obs[i]/z_corr, fill_alpha=0.3, fill_color=theme.colors['match_line']))

    return


def bands_filling_bokeh(fig, x, y, z_corr, idcs_mask, label, exclude_continua=False, color_dict=theme.colors):

    # Security check for low selection
    if len(y[idcs_mask[0]:idcs_mask[5]]) > 1:

        # Lower limit for the filled region
        low_lim = np.min(y[idcs_mask[0]:idcs_mask[5]])
        low_lim = 0 if np.isnan(low_lim) else low_lim

        # Central bands
        print('1',x[idcs_mask[2]:idcs_mask[3]]/z_corr)
        print('1',y[idcs_mask[2]:idcs_mask[3]]*z_corr)
        print('1',low_lim*z_corr)
        fig.varea_step(x=x[idcs_mask[2]:idcs_mask[3]]/z_corr, y1=low_lim*z_corr, y2=y[idcs_mask[2]:idcs_mask[3]]*z_corr,
                        step_mode="center", fill_alpha=0.25, color=color_dict['line_band'])

        # Continua bands exclusion
        if exclude_continua is False:
            print('2', x[idcs_mask[0]:idcs_mask[1]]/z_corr)
            print('2', low_lim*z_corr)
            print('2', y[idcs_mask[0]:idcs_mask[1]]*z_corr)
            fig.varea_step(x=x[idcs_mask[0]:idcs_mask[1]]/z_corr,
                           y1=low_lim*z_corr,
                           y2=y[idcs_mask[0]:idcs_mask[1]]*z_corr,
                           step_mode="center", fill_alpha=0.25, color=color_dict['cont_band'])

            print('3', x[idcs_mask[4]:idcs_mask[5]]/z_corr)
            print('3', low_lim*z_corr)
            print('3', y[idcs_mask[4]:idcs_mask[5]]*z_corr)
            fig.varea_step(x=x[idcs_mask[4]:idcs_mask[5]]/z_corr,
                           y1=low_lim*z_corr,
                           y2=y[idcs_mask[4]:idcs_mask[5]]*z_corr,
                           step_mode="center", fill_alpha=0.25, color=color_dict['cont_band'])
    else:
        _logger.warning(f'The {label} band plot interval contains less than 1 pixel')

    return


def spec_profile_bokeh(fig, spec, line_i, z_corr):

    # Compute the profile arrays
    wave_array = np.linspace(line_i.mask[2], line_i.mask[3], 100) * (1 + spec.redshift)
    cont_array = line_i.measurements.m_cont * wave_array + line_i.measurements.n_cont
    flux_array = line_profile_generator(line_i, wave_array)

    # Plot Continuum
    cont_format = dict(line_color=theme.colors['cont'], line_dash="dashed", line_width=2)
    fig.line(wave_array/z_corr, cont_array * z_corr / spec.norm_flux, **cont_format)
    # ax.plot(wave_array/z_corr, cont_array * z_corr / spec.norm_flux, color=theme.colors['cont'], linestyle='--', linewidth=0.5)

    # Combined component
    comb_array = (flux_array.sum(axis=0) + cont_array) * z_corr / spec.norm_flux
    line_format = color_selector(None, line_i.measurements.observations, idx_line=0, n_comps=1, scale_dict=theme.plt,
                                 colors_dict=theme.colors, library='bokeh')
    fig.line(wave_array / z_corr, comb_array, **line_format)

    # Merged components
    if line_i.group == 'b':

        for j, y_arr in enumerate(flux_array):
            single_array = (cont_array + y_arr) * z_corr / spec.norm_flux
            line_format = color_selector(line_i.list_comps[j].label, line_i.measurements.observations, j, n_comps=flux_array.shape[0],
                                         scale_dict=theme.plt, colors_dict=theme.colors, library='bokeh')
            # ax.plot(wave_array/z_corr, single_array, **line_format)
            fig.line(wave_array/z_corr, single_array, **line_format)

    return


def spec_lines_bokeh(fig, line_list, line_waves, x, y, z_corr, orig_arr, color_dict=None):

    # Loop through the lines and plot the markers
    idcs_lines = np.searchsorted(x, line_waves)
    y0 = y[idcs_lines]
    dy = 0.01 * (np.nanmax(y) - np.nanmin(y))
    # global_ymax = -np.inf  # <-- track highest ymax

    # By default all the indexes are None
    orig_arr = np.array(["none" if x is None else x for x in orig_arr])
    val, idcs_unique = np.unique(orig_arr, return_index=True)

    color_cycle = list(getattr(palettes, theme.colors['palette_bokeh'])[10])
    color_index = 0

    for i, line in enumerate(line_list):

        ymin = np.max(y[max(idcs_lines[i] - 5, 0): min(idcs_lines[i] + 5, y.size - 1)]) + (5 * dy)
        ymax = ymin + dy
        # global_ymax = max(global_ymax, 1.15 * ymax)  # <-- update

        if (orig_arr[i] is None) or (orig_arr[i] == 'none'):
            color = color_dict['fg']
            legend_entry = None
        else:
            color = color_dict['origin'].get(orig_arr[i])
            if color is None:
                color = color_cycle[color_index % len(color_cycle)]
                color_index += 1
                color_dict['origin'][orig_arr[i]] = color
            legend_entry = orig_arr[i]

        # Add the legend entry if available
        segment_params = dict(color=color, line_width=1)
        if legend_entry is not None:
            segment_params['legend_label'] =  legend_entry

        x_coord = x[idcs_lines[i]] / z_corr
        fig.segment(x0=x_coord, y0=ymin, x1=x_coord, y1=ymax, **segment_params)
        fig.segment(x0=x_coord, y0=y0[i], x1=x_coord, y1=ymin, color=color, line_width=0.5, line_dash='dotted')
        fig.text(x=x_coord, y=ymax, text=[str(line)], x_offset=0, y_offset=-5, color=color,
                 text_baseline='middle', text_align='left', angle=90, angle_units='deg', text_font=value("dejavu sans"))

    # Estimate text height in data space and pad y range
    # fig.y_range.end = global_ymax

    return


def profile_bokeh(fig, line, z_cor, log, redshift, norm_flux):

    # Check if blended line or Single/merged
    if line.group == 'b':
        if line.list_comps:
            idx_line = line.list_comps.index(line.label)
            n_comps = len(line.list_comps)
    else:
        idx_line = 0
        n_comps = 1

    # Compute the profile(s)
    wave_array, flux_array = profiles_computation(line.list_comps, log, (1 + redshift), line._p_shape)
    wave_array, cont_array = linear_continuum_computation(line.list_comps, log, (1 + redshift))

    wave_i = wave_array[:, 0]
    cont_i = cont_array[:, 0]
    flux_i = flux_array[:, idx_line]

    # Plot a continuum (only one per line)
    if idx_line == 0:
        cont_format = dict(line_color=theme.colors['cont'], line_dash="dashed", line_width=2)
        fig.line(wave_array[:, 0]/z_cor, cont_array[:, 0] * z_cor/norm_flux, **cont_format)

    # Plot combined gaussian profile if blended
    if (idx_line == 0) and (n_comps > 1):
        comb_array = (flux_array.sum(axis=1) + cont_i) * z_cor / norm_flux
        line_format = color_selector(None, line.observations, 0, 1, scale_dict=theme.plt, colors_dict=theme.colors,
                                     library='bokeh')
        fig.line(wave_i/z_cor, comb_array, **line_format)

    # Gaussian component plot
    single_array = (flux_i + cont_i) * z_cor / norm_flux
    line_format = color_selector(line.label, line.observations, idx_line, n_comps, scale_dict=theme.plt, colors_dict=theme.colors,
                                 library='bokeh')
    line_single = fig.line(wave_i/z_cor, single_array, **line_format)

    return line_single


def redshift_fit_evaluation_bokeh(spectrum, z_infered, data_mask, gauss_arr, z_arr, flux_sum_arr, rest_frame=True):

    # gauss_arr_max = compute_z_key(z_infer, theo_lambda, wave_matrix, 1, sigma_arr)

    wave_plot, flux_plot, z_corr, idcs_mask = frame_mask_switch(spectrum.wave, spectrum.flux, z_infered, rest_frame)
    wave_corr = wave_plot / z_corr
    flux_corr = flux_plot * z_corr

    # Masked flux (red overlay)
    y_mask = np.full(flux_plot.size, np.nan)
    y_mask[data_mask] = flux_corr[data_mask]

    # --- Top panel: spectrum ---
    p1 = figure(width=800, height=300,
                x_axis_label=str(spectrum.units_wave),
                y_axis_label=str(spectrum.units_flux),
                tools="xpan,xwheel_zoom,reset,save")

    # Full spectrum
    p1.step(wave_corr, flux_corr, color='white', line_width=1, mode='center', legend_label='Spectrum')

    # Masked region
    p1.step(wave_corr, y_mask, color='red', line_width=1, mode='center', legend_label='Mask')

    p1.legend.location = "top_right"
    p1.legend.click_policy = "hide"

    # --- Twin axis equivalent: gauss_arr on secondary y ---
    # Bokeh doesn't have true twinx, so we normalize gauss_arr to flux scale for overlay
    flux_max = np.nanmax(flux_corr)
    gauss_scaled = gauss_arr * flux_max  # scale to flux range

    p1.step(wave_corr, gauss_scaled, color='yellow', line_width=1, mode='center', legend_label='Bands')

    # --- Bottom panel: redshift search ---
    title = f'z_prediction = {z_infered:.3f}'
    p2 = figure(width=800, height=200, title=title,
                x_axis_label='Redshift range',
                y_axis_label='F_sum / max(F_sum)',
                tools="xpan,xwheel_zoom,reset,save")

    flux_sum_norm = flux_sum_arr / np.max(flux_sum_arr)

    p2.step(z_arr, flux_sum_norm, color='white', line_width=1, mode='center')

    # Peak marker
    p2.scatter([z_infered], [1], marker='circle', color='red', size=10)

    # y ticks
    p2.yaxis.ticker = [0, 1]

    # Link x ranges if rest_frame shares a common axis (optional)
    # p2.x_range = p1.x_range  # uncomment if x axes are the same

    # streamlit_bokeh(column(p1, p2), use_container_width=True)


# # Sentinel object for non input figures
# _NO_FIG = object()


def spec_mask_bokeh(fig, idcs_mask, x, y, z_corr):

    # Plot the masked pixels (True entries) as crosses
    if idcs_mask is None:
        return

    idcs_mask = np.asarray(idcs_mask)
    if idcs_mask.dtype == bool and idcs_mask.shape == np.shape(x) and idcs_mask.any():
        fig.scatter(np.asarray(x)[idcs_mask] / z_corr, np.asarray(y)[idcs_mask] * z_corr, marker='x', size=6,
                    color=theme.colors['mask_marker'] if 'mask_marker' in theme.colors else 'red')

    return


class BokehMaskSelection:

    """
    Interactive Bokeh editor to define wavelength masks on a 1D spectrum.

    Bokeh version of :class:`MaskSelection`. It is accessed via ``Spectrum.bokeh.masks`` and runs a Bokeh server
    application, so every change in the browser is written immediately to the output file by the Python callbacks.

    Mouse controls
    --------------
    - **Left-click and drag** on an empty area (with the "Add mask region" tool active, the default): create a span.
    - **Drag** a span edge: resize the span.
    - **Drag** the interior of a span: move the span.
    - **Double-click** on a span: delete it.
    - Use the toolbar to switch to pan/zoom, and select the "Add mask region" tool again to keep adding spans.

    Notes
    -----
    - The output file has the same format as :meth:`MaskSelection.masks`: two columns (``w_low``, ``w_high``),
      sorted by ``w_low``. If the last region is deleted, the file is removed.
    - Depending on the context, :meth:`masks` will:
        * add the figure to the current document if it is called within a ``bokeh serve`` application,
        * display it in the notebook if ``bokeh.io.output_notebook()`` has been called,
        * otherwise, launch a local Bokeh server, open the browser and block until the tab is closed
          (or ``Ctrl+C``).
    - Each browser session reloads the regions from ``fname``, hence reloading the page keeps the edits.
    """

    def __init__(self):

        # Interactive state (prefixed to avoid collisions in the BokehFigures mixin)
        self._mask_regions = []     # list of BoxAnnotation in the DISPLAY frame
        self._mask_fname = None
        self._mask_rest_frame = False
        self._mask_match_frame = True
        self._mask_z_corr = 1.0
        self._mask_wave_min, self._mask_wave_max = None, None
        self._mask_click_tol_px = 3

        return

    def masks(self, fname=None, intvls=None, match_obs_frame=True, label=None, line_list=None, log_scale=False,
              rest_frame=False, show_err=False, show_masks=True, fig_cfg=None, ax_cfg=None, port=5006,
              notebook_url='localhost:8888', doc=None):

        """
        Interactive Bokeh editor to select wavelength spans over a 1D spectrum.

        Left-click and drag to create a span. Double-click on a span to delete it.
        Drag a span edge to resize it, or its interior to move it.
        Every change is written immediately to ``fname``.

        Parameters
        ----------
        fname : str or pathlib.Path, optional
            Output text file for the selected regions. Its parent directory must exist, otherwise
            a :class:`~lime.LiMe_Error` is raised. If ``None``, the regions are not saved.
        intvls : str, pathlib.Path or array-like, optional
            Initial regions: a path to a text file or an ``(N, 2)`` array of ``(w_low, w_high)``
            pairs. Ignored if ``fname`` already exists.
        match_obs_frame : bool, optional
            If ``True`` (default), the stored wavelengths (``fname`` and ``intvls``) are kept in the
            rest frame and converted to the displayed frame using the spectrum redshift. If
            ``False``, they are used as they appear in the figure.
        label : str, optional
            Legend label for the spectrum.
        line_list : pandas.DataFrame or list, optional
            Lines to overplot on the spectrum. Lines without redshift use the spectrum redshift.
        log_scale : bool, optional
            If ``True``, the flux axis uses a logarithmic scale. Default is ``False``.
        rest_frame : bool, optional
            If ``True``, the spectrum is displayed in the rest frame. Default is ``False``
            (observed frame).
        show_err : bool, optional
            If ``True`` and the spectrum has uncertainties, the 1σ flux band is plotted.
        show_masks : bool, optional
            If ``True`` (default), the spectrum masked pixels are plotted.
        fig_cfg : dict, optional
            Bokeh figure configuration overrides (see ``theme.fig_defaults``).
        ax_cfg : dict, optional
            Axes labels overrides.
        port : int, optional
            Port for the local Bokeh server. Default is 5006.
        notebook_url : str, optional
            Jupyter server URL, used if the editor is displayed in a notebook. Default is ``"localhost:8888"``.
        doc : bokeh.document.Document, optional
            Session document to build the editor into (e.g. from a ``BokehASGI`` or ``Server`` application
            function). If provided, no server is launched.

        Returns
        -------
        None
            The selected regions are written to ``fname``.

        Raises
        ------
        LiMe_Error
            If Bokeh is not installed or the directory of ``fname`` does not exist.

        Examples
        --------
        >>> spec.bokeh.masks("masks.txt", rest_frame=True, show_err=True)
        """

        if not bokeh_check:
            raise LiMe_Error(f'Bokeh is not installed')

        self._mask_rest_frame = rest_frame
        self._mask_match_frame = match_obs_frame

        # Resolve the output file
        if fname is not None:
            self._mask_fname = Path(fname)
            if not self._mask_fname.parent.is_dir():
                raise LiMe_Error(f'Output regions directory does not exist ({self._mask_fname.parent.as_posix()})')
        else:
            self._mask_fname = None

        # Application building the figure for each browser session
        def mask_app(doc):
            self._mask_build_doc(doc, intvls, label, line_list, log_scale, rest_frame, show_err, show_masks,
                                 fig_cfg, ax_cfg)

        # Input session document (e.g. BokehASGI or Server application function)
        if doc is not None:
            mask_app(doc)

        # Inside a "bokeh serve" application
        elif curdoc().session_context is not None:
            mask_app(curdoc())

        # Inside a notebook
        elif curstate().notebook:
            show(mask_app, notebook_url=notebook_url)

        # Python script/console: launch a local server
        else:
            self._mask_serve(mask_app, port)

        return

    def _mask_build_doc(self, doc, intvls, label, line_list, log_scale, rest_frame, show_err, show_masks, fig_cfg,
                        ax_cfg):

        # Reset the regions for the new session
        self._mask_regions = []

        # Base figure: same plot as Spectrum.bokeh.spectrum, kept in memory (in_fig=None: not displayed)
        self.spectrum(label=label, line_list=line_list, rest_frame=rest_frame, log_scale=log_scale,
                      include_fits=False, show_masks=show_masks, show_err=show_err, in_fig=None,
                      fig_cfg=fig_cfg, ax_cfg=ax_cfg)

        # Frame correction and wavelength range for loading/saving the regions
        wave_plot, _, _, self._mask_z_corr, _ = frame_mask_switch(self._spec, rest_frame)
        self._mask_wave_min = float(wave_plot.min() / self._mask_z_corr)
        self._mask_wave_max = float(wave_plot.max() / self._mask_z_corr)

        # Tool to draw new regions (bound to an empty renderer to avoid hit-testing the spectrum)
        dummy = self.fig.scatter(x=[], y=[], visible=False)
        select_tool = BoxSelectTool(dimensions='width', renderers=[dummy], description='Add mask region')
        self.fig.add_tools(select_tool)
        self.fig.toolbar.active_drag = select_tool

        # Draw the input regions
        self._mask_load_and_draw(intvls)

        # Interaction callbacks
        self.fig.on_event(SelectionGeometry, self._mask_on_select)
        self.fig.on_event(DoubleTap, self._mask_on_double_tap)

        doc.add_root(self.fig)
        doc.title = 'LiMe mask selection'

        return

    def _mask_serve(self, app, port):

        from bokeh.server.server import Server

        def app_with_exit(doc):
            app(doc)
            doc.on_session_destroyed(_on_destroyed)

        # Stop the server when no browser session remains (a page reload opens a new one)
        def _on_destroyed(session_context):
            def _check():
                if len(server.get_sessions('/')) == 0:
                    server.io_loop.stop()
            server.io_loop.call_later(2, _check)

        server = Server({'/': app_with_exit}, port=port, num_procs=1,
                        check_unused_sessions_milliseconds=1000, unused_session_lifetime_milliseconds=1000)
        server.start()
        _logger.info(f'Mask selection running at http://localhost:{port}/ (close the tab or press Ctrl+C to finish)')

        server.io_loop.add_callback(server.show, '/')
        try:
            server.io_loop.start()
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
            server.unlisten()

        return

    # ------------------------------------------------------------------ #
    #  Frame conversions  (display <-> stored)
    # ------------------------------------------------------------------ #
    def _mask_store_to_display(self, arr):
        if self._mask_match_frame:
            return arr * (1 + self._spec.redshift) / self._mask_z_corr
        return arr

    def _mask_display_to_store(self, arr):
        if self._mask_match_frame:
            return arr * self._mask_z_corr / (1 + self._spec.redshift)
        return arr

    def _mask_load_and_draw(self, intervals):

        src = None
        load_failed = False

        if self._mask_fname is not None and self._mask_fname.is_file():
            try:
                data = np.loadtxt(self._mask_fname, ndmin=2)
                src = data[:, :2] if data.size > 0 else np.empty((0, 2))
            except (ValueError, OSError) as e:
                load_failed = True
                _logger.warning(f'Could not parse existing regions file ({self._mask_fname}): {e}. '
                                f'Leaving it untouched; no regions will be loaded or saved this session.')

        if load_failed:
            self._mask_regions = []
            self._mask_fname = None
            return

        if src is None and intervals is not None:
            if isinstance(intervals, (str, Path)):
                src = np.loadtxt(intervals, ndmin=2)[:, :2]
            else:
                src = np.atleast_2d(np.asarray(intervals, dtype=float))[:, :2]

        skip_save = False

        if src is not None and src.size > 0:
            disp = self._mask_store_to_display(src)

            # Keep only intervals overlapping the spectrum wavelength range
            in_range = (disp[:, 1] >= self._mask_wave_min) & (disp[:, 0] <= self._mask_wave_max)
            n_total, n_kept = disp.shape[0], int(in_range.sum())

            if n_kept == 0:
                _logger.warning(f'All {n_total} input interval(s) fall outside the spectrum wavelength range '
                                f'({self._mask_wave_min:.2f}-{self._mask_wave_max:.2f}). None were loaded; the '
                                f'existing file (if any) was left untouched.')
                skip_save = True
            else:
                for low, high in disp[in_range]:
                    low, high = sorted((float(low), float(high)))
                    self._mask_add_region(low, high)

        if not skip_save:
            self._mask_save_regions()

        return

    def _mask_save_regions(self):

        if self._mask_fname is None:
            return

        if len(self._mask_regions) == 0:
            if self._mask_fname.is_file():
                self._mask_fname.unlink()
            return

        arr = np.sort(np.array([[b.left, b.right] for b in self._mask_regions], dtype=float), axis=1)
        arr = self._mask_display_to_store(arr)
        arr = arr[np.argsort(arr[:, 0])]
        np.savetxt(self._mask_fname, arr, fmt='%.8f', header='w_low w_high')

        return

    def _mask_add_region(self, low, high):

        box = BoxAnnotation(left=low, right=high, editable=True, movable='x', resizable='x',
                            fill_color=theme.colors['line_band'], fill_alpha=0.3,
                            line_color=theme.colors['line_band'], line_width=1.4)

        # Save on every edge change from the browser
        box.on_change('left', self._mask_on_edit)
        box.on_change('right', self._mask_on_edit)

        self.fig.add_layout(box)
        self._mask_regions.append(box)

        return box

    def _mask_region_at(self, x):
        for box in reversed(self._mask_regions):
            if min(box.left, box.right) <= x <= max(box.left, box.right):
                return box
        return None

    def _mask_on_select(self, event):

        # Only act on the final selection (mouse release)
        if not event.final or event.geometry is None:
            return

        geom = event.geometry
        x0, x1 = geom.get('x0'), geom.get('x1')
        if x0 is None or x1 is None:
            return

        # Discard clicks without dragging
        sx0, sx1 = geom.get('sx0'), geom.get('sx1')
        if sx0 is not None and sx1 is not None and abs(sx1 - sx0) < self._mask_click_tol_px:
            return

        low, high = sorted((float(x0), float(x1)))
        self._mask_add_region(low, high)
        self._mask_save_regions()

        return

    def _mask_on_double_tap(self, event):

        if event.x is None:
            return

        box = self._mask_region_at(event.x)
        if box is not None:
            self._mask_regions.remove(box)
            self.fig.center = [r for r in self.fig.center if r is not box]
            self._mask_save_regions()

        return

    def _mask_on_edit(self, attr, old, new):
        self._mask_save_regions()


class BokehFigures(BokehMaskSelection):

    def __init__(self, spectrum):

        # Lime spectrum object with the scientific data
        self._spec = spectrum

        # Container for the bokeh
        self.fig = None

        # Mask selection state
        BokehMaskSelection.__init__(self)

        return

    def bands(self, label, output_address=None, bands=None, include_fits=True, rest_frame=False, log_scale=True,
              exclude_continua=True, fig_cfg=None, ax_cfg=None, return_fig=False):


        # Unpack variables
        log, norm_flux, redshift = self._spec.frame, self._spec.norm_flux, self._spec.redshift
        units_wave, units_flux = self._spec.units_wave, self._spec.units_flux

        # Set figure format with the user inputs overwriting the default conf
        legend_check = True if label is not None else False

        # Check which line should be plotted
        line = parse_bands_arguments(label, log, bands, norm_flux)

        # Proceed to plot
        if line is not None:

            # Guess whether we need both lines
            include_fits = include_fits and (line.profile_flux is not None)

            # Adjust the default theme
            PLT_CONF = theme.fig_defaults(fig_cfg, plot_lib='bokeh')
            AXES_CONF = theme.ax_defaults(ax_cfg, self._spec.units_wave, self._spec.units_flux, self._spec.norm_flux,
                                          plotting_library='bokeh')

            # Reference _frame for the plot
            wave_plot, flux_plot, z_corr, idcs_mask = frame_mask_switch(self._spec.wave, self._spec.flux,
                                                                        redshift, rest_frame)
            err_plot = self._spec.err_flux

            # Establish the limits for the line spectrum plot
            idcs_bands = line.index_bands(self._spec.wave, self._spec.redshift, just_band_edges=True)

            # Set the scale
            scale_str = 'log' if log_scale and (PLT_CONF.get('y_axis_type') is None) else 'linear'

            # Create figure with default utils if not provided
            fig = figure(tools=PLT_CONF.get('tools', "pan,wheel_zoom,box_zoom,reset,save"), y_axis_type=scale_str)

            # Spectrum data source
            source = ColumnDataSource(data={"x": wave_plot[idcs_bands[0]:idcs_bands[5]] / z_corr,
                                            "y": flux_plot[idcs_bands[0]:idcs_bands[5]] * z_corr})
            fig.step("x", "y", source=source, color=theme.colors['fg'], line_width=1, mode='center')

            # Fille the bands
            bands_filling_bokeh(fig, wave_plot, flux_plot, z_corr, idcs_bands, line, exclude_continua=exclude_continua)

            # Plot labels
            fig.xaxis.axis_label = AXES_CONF['xlabel']
            fig.yaxis.axis_label = AXES_CONF['ylabel']

            # Adjust the format of the plot
            update_bokeh_figure(fig, PLT_CONF)

            # Hide the legend if there are line profiles
            fig.legend.visible = legend_check

            # Save or display the plot
            if return_fig:
                return fig

            elif output_address is not None:
                save(fig, filename=output_address)

            else:
                show(fig)

        else:
            _logger.info(f'The input line {label} could not be found')

        return


    def grid(self, output_address=None, rest_frame=True, log_scale=False, n_cols=6, n_rows=None, col_row_scale=(2, 1.5),
             include_fits=True, in_fig=None, fig_cfg=None, ax_cfg=None, maximize=False):

        return

    def spectrum(self, fname=None, label=None, bands=None, line_list=None, rest_frame=False, log_scale=False,
                 include_fits=True, show_cont=False, show_comps=False, show_masks=True, in_fig=_NO_FIG, fig_cfg=None,
                 ax_cfg=None, show_err=False):

        # Check bokeh has been installed
        if bokeh_check:

            # Display check for input figures
            display_check = True if in_fig is _NO_FIG else False

            # Set figure format with the user inputs overwriting the default conf
            legend_check = True if label is not None else False

            # Adjust the default theme
            PLT_CONF = theme.fig_defaults(fig_cfg, plot_lib='bokeh')
            AXES_CONF = theme.ax_defaults(ax_cfg, self._spec, plotting_library='bokeh')

            # Set the scale
            scale_str = 'log' if log_scale and (PLT_CONF.get('y_axis_type') is None) else 'linear'

            # Establish figure
            if (in_fig is None) or (in_fig is _NO_FIG):
                self.fig = figure(tools=PLT_CONF.get('tools', "pan,wheel_zoom,box_zoom,reset,save"), y_axis_type=scale_str)
            else:
                self.fig = in_fig

            # Data to plot
            wave_plot, flux_plot, err_plot, z_corr, idcs_mask = frame_mask_switch(self._spec, rest_frame)

            # Spectrum data source
            self.fig.step( wave_plot / z_corr, flux_plot * z_corr, mode="center", line_width=1, color=theme.colors['fg'])

            # Plot the bands if provided
            if bands is not None:
                bokeh_bands(self.fig, bands, wave_plot, flux_plot, z_corr, self._spec.redshift)

            # Show uncertainty
            if show_err and (self._spec.err_flux is not None):
                self.fig.varea_step(x=wave_plot / z_corr,
                               y1=(flux_plot - err_plot) * z_corr,
                               y2=(flux_plot + err_plot) * z_corr,
                               step_mode="center", fill_alpha=0.2, color=theme.colors['err_area'])

            if line_list is not None:

                label_arr, lambda_arr, orig_arr, z_arr = label_decomposition(line_list, params_list=['label', 'wavelength',
                                                                                                     'origin', 'redshift'])
                # Apply redshift correction and crop selection
                z_arr[isnull(z_arr)] = self._spec.redshift
                lambda_arr = lambda_arr * (1 + z_arr)

                idcs = (lambda_arr > wave_plot[0]) & (lambda_arr < wave_plot[-1])
                label_arr, lambda_arr = label_arr[idcs], lambda_arr[idcs]
                orig_arr, z_arr = orig_arr[idcs], z_arr[idcs]

                # Plot the components
                spec_lines_bokeh(self.fig, np.array(line_list)[idcs], lambda_arr, wave_plot, flux_plot, z_corr, orig_arr, theme.colors.copy())

                legend_check = True

            # Include the continuum
            if show_cont and self._spec.cont is not None:
                self.fig.line(wave_plot/z_corr, self._spec.cont*z_corr, legend_label="Continuum.",
                         line_color=theme.colors['cont'], line_dash="dashed", line_width=2)

                low_limit, high_limit = self._spec.cont - self._spec.cont_std, self._spec.cont + self._spec.cont_std
                self.fig.varea(x=wave_plot/z_corr, y1=low_limit*z_corr, y2=high_limit*z_corr, fill_alpha=0.2,
                          color=theme.colors['inspection_uncertainty'])

            # Plot the fittings
            if include_fits and self._spec.frame is not None:

                # Do not include the legend as the labels are necessary for mplcursors
                legend_check = False

                # Loop through the lines and plot them
                line_list = self._spec.frame.index.values
                for i, line_label in enumerate(line_list):
                    line_i = Line.from_transition(line_label, data_frame=self._spec.frame)
                    spec_profile_bokeh(self.fig, self._spec, line_i, z_corr)

            if show_comps:
                # Define the bins you want
                bins = [40, 60, 80, 100]

                # Use np.histogram to get the counts in each bin
                if aspect_check:

                    if self._spec.infer.pred_arr is not None:
                        categories = np.sort(np.unique(self._spec.infer.pred_arr))
                        # legend_scatter = []

                        color_list, feature_list = [], []
                        for category in categories:
                            if category != 0:

                                # Get category properties
                                feature_name = self._spec.infer.model_mgr.medium.number_feature_dict[category]
                                feature_color = aspect.cfg['colors'][feature_name]
                                idcs_feature = self._spec.infer.pred_arr == category
                                # legend_scatter.append(mlines.Line2D([], [], marker='o', color='w',
                                #                                     markerfacecolor=feature_color, markersize=8,
                                #                                     label=feature_name))
                                color_list.append(feature_color)
                                feature_list.append(feature_name)

                                # Count the pixels for each category
                                counts, _ = np.histogram(self._spec.infer.conf_arr[idcs_feature], bins=bins)
                                for idx_conf, count_conf in enumerate(counts):
                                    if count_conf > 0:
                                        # Get indeces matching the detections
                                        idcs_count = np.where((bins[idx_conf] < self._spec.infer.conf_arr[idcs_feature]) &
                                                              (self._spec.infer.conf_arr[idcs_feature] <= bins[
                                                                  idx_conf + 1]))[0]
                                        idcs_nonnan = np.where(idcs_feature)[0][
                                            idcs_count]  # Returns indices where mask is True

                                        # Generate nan arrays with the data to avoid filling non detections
                                        wave_nan, flux_nan = np.full(wave_plot.size, np.nan), np.full(flux_plot.size,
                                                                                                      np.nan)
                                        wave_nan[idcs_nonnan] = wave_plot[idcs_nonnan] / z_corr
                                        flux_nan[idcs_nonnan] = flux_plot[idcs_nonnan] * z_corr

                                        # Plot with the corresponding colors and linestyle
                                        self.fig.step(wave_nan, flux_nan, mode="center", color=feature_color,
                                                      line_dash=category_conf_styles[idx_conf])

                        # Add intensity label
                        rlines = []
                        for dash in category_conf_styles.values():
                            rl = self.fig.line(x=wave_plot[0], y=wave_plot[0], line_color="black", line_dash=dash, line_width=2)
                            rl.visible = False
                            rlines.append(rl)

                        # Create invisible scatter glyphs for the legend
                        dots = []
                        for color in color_list:
                            r = self.fig.scatter(x=wave_plot[0], y=wave_plot[0], size=5, fill_color=color, line_color=None)
                            r.visible = False  # hide from plot
                            dots.append(r)

                        dot_legend = Legend(items=[LegendItem(label=label, renderers=[r]) for label, r in
                                                     zip(feature_list, dots)],
                                              orientation="vertical", location="top_right")
                        self.fig.add_layout(dot_legend)


                        labels_int = ["> 40% conf.", "> 60% conf.", "> 80% conf."]
                        style_legend = Legend(items=[LegendItem(label=label, renderers=[r]) for label, r in
                                                     zip(labels_int, rlines)],
                                              orientation="horizontal", location="center")

                        # Add legend *below* the plot
                        self.fig.add_layout(style_legend, 'below')

            # Masked pixels
            if show_masks:
                spec_mask_bokeh(self.fig, idcs_mask, wave_plot, flux_plot, z_corr)

            # Plot labels
            self.fig.xaxis.axis_label = AXES_CONF['xlabel']
            self.fig.yaxis.axis_label = AXES_CONF['ylabel']

            # Adjust the format of the plot
            update_bokeh_figure(self.fig, PLT_CONF)

            # Hide the legend if there are line profiles
            if self.fig.legend:
                self.fig.legend.visible = legend_check

            # Save, display or keep
            save_close_fig_swicth(fname, self.fig, display_check)

        else:
            raise LiMe_Error(f'Bokeh is not installed')

        return



# from bokeh.plotting import figure, output_file, save, show
# from bokeh.models import HoverTool, ColumnDataSource, Legend, LegendItem, LogScale
# from bokeh.io import output_notebook
# import numpy as np
# import pandas as pd
#
# def spectrum_bokeh(self, output_address=None, label="Observed spectrum", bands=None, rest_frame=False, log_scale=False,
#                    include_fits=True, include_cont=False, detection_band=None, show_masks=True, show_categories=False):
#
#     """
#     This function plots the spectrum flux versus wavelength using Bokeh.
#     """
#
#     # Prepare wavelength and flux values
#     wave_plot, flux_plot, z_corr, idcs_mask = frame_mask_switch(self._spec.wave, self._spec.flux,
#                                                                 self._spec.redshift, rest_frame)
#
#     # Create a Bokeh figure
#     p = figure(title="Spectrum Flux vs. Wavelength", width=900, height=500,
#                x_axis_label=f"Wavelength ({self._spec.units_wave})",
#                y_axis_label=f"Flux ({self._spec.units_flux})",
#                utils="pan,wheel_zoom,box_zoom,reset,save",
#                tooltips=[("Wavelength", "@x"), ("Flux", "@y")])
#
#     # Log scale if requested
#     if log_scale:
#         p.y_range = LogScale()
#
#     # Spectrum data source
#     source = ColumnDataSource(data={"x": wave_plot / z_corr, "y": flux_plot * z_corr})
#     p.step("x", "y", source=source, legend_label=label, color="black", line_width=1.5)
#
#     # Add bands (if provided)
#     if bands is not None:
#         bands = check_file_dataframe(bands)
#         w3_obs, w4_obs = bands.w3.to_numpy() * (1 + self._spec.redshift), bands.w4.to_numpy() * (1 + self._spec.redshift)
#         idcs_valid = (w3_obs > wave_plot[0]) & (w4_obs < wave_plot[-1])
#
#         for _, row in bands.loc[idcs_valid].iterrows():
#             p.line([row.w3 / z_corr, row.w4 / z_corr], [np.median(flux_plot), np.median(flux_plot)],
#                    line_color="blue", line_width=2, legend_label="Bands")
#
#     # Plot fitted profiles (if requested)
#     if include_fits and self._spec.frame is not None:
#         for line_label in self._spec.frame.index.values:
#             line_i = Line.from_log(line_label, self._spec.frame)
#             fit_source = ColumnDataSource(data={"x": line_i.wave / z_corr, "y": line_i.flux * z_corr})
#             p.line("x", "y", source=fit_source, legend_label=line_label, line_color="red", line_dash="dashed")
#
#     # Plot continuum (if requested)
#     if include_cont and self._spec.cont is not None:
#         cont_source = ColumnDataSource(data={"x": wave_plot / z_corr, "y": self._spec.cont * z_corr})
#         p.line("x", "y", source=cont_source, legend_label="Continuum", line_color="green", line_dash="dotdash")
#
#     # Show masks (if requested)
#     if show_masks:
#         mask_source = ColumnDataSource(data={"x": wave_plot[idcs_mask] / z_corr, "y": flux_plot[idcs_mask] * z_corr})
#         p.scatter("x", "y", source=mask_source, legend_label="Masked pixels", color="red", marker="x")
#
#     # Show detection bands (if requested)
#     if detection_band is not None:
#         detec_obj = getattr(self._spec.inference, detection_band)
#         if detec_obj.confidence is not None:
#             for conf_level in np.arange(0.3, 1.1, 0.1):
#                 idcs = detec_obj(conf_level * 100)
#                 conf_source = ColumnDataSource(data={"x": wave_plot[idcs] / z_corr, "y": flux_plot[idcs] * z_corr})
#                 p.step("x", "y", source=conf_source, legend_label=f"> {int(conf_level*100)}% confidence",
#                        line_width=1, line_color="purple")
#
#     # Show category-based plotting (if requested)
#     if show_categories and self._spec.features.pred_arr is not None:
#         categories = np.sort(np.unique(self._spec.features.pred_arr))
#         for category in categories:
#             if category != 0:
#                 feature_name = self._spec.features.model.number_feature_dict[category]
#                 idcs_feature = self._spec.features.pred_arr == category
#                 category_source = ColumnDataSource(data={"x": wave_plot[idcs_feature] / z_corr,
#                                                          "y": flux_plot[idcs_feature] * z_corr})
#                 p.step("x", "y", source=category_source, legend_label=feature_name, line_color="orange")
#
#     # Save or display the plot
#     if output_address:
#         output_file(output_address)
#         save(p)
#     else:
#         output_notebook()
#         show(p)
#
#     return p