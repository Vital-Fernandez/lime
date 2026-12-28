from pathlib import Path
import lime

# State the data files
data_folder = Path('../doc_notebooks/0_resources/')
obsFitsFile = f'{data_folder}/spectra/NGC4861_rebinned_LymanAlphaCorrected_norm.txt'
lineBandsFile = f'{data_folder}/bands/NGC4861_bands.txt'
lsfFile = f'{data_folder}/spectra/NGC4861_hasp_lsf.txt'
cfgFile = f'{data_folder}/long_slit.toml'

# Observation information
obj = 'NGC4861'
lsf_nsub = 6  # Spectrum rebinned x6 with respect to the LSF table pixels

# Load configuration
cfg = lime.load_cfg(cfgFile)
ionic_cfg = cfg['ionic_opacity'][obj]

# Declare LiMe spectrum
spec = lime.Spectrum.from_file(obsFitsFile, instrument='text')
bands = lime.load_frame(lineBandsFile)
spec.plot.spectrum(bands=bands)
# spec.fit.frame()

# Fit the ionic absorptions including the LSF
spec.fit.ionic_opacity(bands, fit_cfg=ionic_cfg['LiMeAbs']['fit_cfg'], lsf_treatment=lsfFile, lsf_nsub=lsf_nsub)
spec.fit.ionic_report()

# Opacity profiles in the different plots
spec.plot.spectrum(bands=bands, show_profiles=True)
spec.plot.grid(show_profiles=True)
spec.plot.bands('C2_1335A', show_profile=True)


