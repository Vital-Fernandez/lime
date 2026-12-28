from pathlib import Path
import lime

# State the data files
data_folder = Path('../doc_notebooks/0_resources/')
cfgFile = f'{data_folder}/long_slit.toml'

# Load configuration
obs_cfg = lime.load_cfg(cfgFile)

# Instrument - file dictionary
files_dict = {'osiris': 'gp121903_osiris.fits',
              'isis': 'IZW18_isis.fits',
              'nirspec':'hlsp_ceers_jwst_nirspec_nirspec10-001027_comb-mgrat_v0.7_x1d-masked.fits',
              'sdss':'SHOC579_SDSS_dr18.fits'}

# Instrument - object dictionary
object_dict = {'osiris':'gp121903', 'nirspec':'ceers1027', 'isis':'Izw18', 'sdss':'SHOC579'}

# Loop through the observations
for inst, obj in object_dict.items():

    file_path = f'{data_folder}/spectra/{files_dict[inst]}'
    redshift = obs_cfg[inst][obj]['z']
    print('\n', obj, inst, redshift)

    # Create the observation object
    spec = lime.Spectrum.from_file(file_path, inst, redshift=redshift)

    # Unit conversion for NIRSPEC object
    if spec.units_wave != 'AA':
        spec.unit_conversion('AA', 'FLAM')

    # aspect requires the flux uncertainty
    if spec.err_flux is None:
        print(f'- Skipping {obj}: the observation does not have an error spectrum')
        continue

    # Detect the spectral components with aspect
    spec.infer.components()

    # Plot the spectrum with the detected components
    spec.plot.spectrum(show_components=True)

    # Save the spectrum with the detected components to a text file
    spec.save_spectrum(f'{obj}_{inst}_components.txt', include_comps=True)
