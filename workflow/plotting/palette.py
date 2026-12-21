"""One color per halide for atoms, salt labels and spectra."""
HALIDES = {"Cl": "#008260", "Br": "#C45B09", "I": "#265BC4"}
COLORS = dict(O="#eb1018", H="#ffffff", D="#b6def4", Na="#a072ab", **HALIDES)

# Display radii in angstroms. Figures 2 and 3 use different Na sizes.
UNIT_CELL_RADII = dict(O=.60, H=.40, Na=.45, **dict.fromkeys(HALIDES, .45))
CLUSTER_RADII = dict(O=.60, H=.40, D=.40, Na=.27, **dict.fromkeys(HALIDES, .45))
