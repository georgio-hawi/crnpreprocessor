# Model: Phillips2003 - Ras/NF1 signaling pathway
from crnpreprocessor import reaction, reversible

def build_rxns_BIOMD0000000692():
    """
    Constructs the reaction network for the Phillips2003 model.
    """
    rxns = []

    # R1: Reversible cleavage of Ras-bound GTP
    # RasGTP_minus_NF1_star_ <-> RasGDP_minus_NF1_Pi
    rxns += reversible("RasGTP_minus_NF1_star_ <-> RasGDP_minus_NF1_Pi", kf="k1", kr="km1", labels=("R1f", "R1r"))

    # R2: Reversible dissociation of phosphate
    # RasGDP_minus_NF1_Pi <-> Pi + RasGDP_NF1
    rxns += reversible("RasGDP_minus_NF1_Pi <-> Pi + RasGDP_NF1", kf="k2", kr="km2", labels=("R2f", "R2r"))

    # R3: Reversible isomerisation of the NF1 complex
    # RasGTP_minus_NF1 <-> RasGTP_minus_NF1_star_
    rxns += reversible("RasGTP_minus_NF1 <-> RasGTP_minus_NF1_star_", kf="k3", kr="km3", labels=("R3f", "R3r"))

    # R4: Reversible dissociation of NF1 and RasGDP
    # RasGDP_NF1 <-> NF1 + RasGDP
    rxns += reversible("RasGDP_NF1 <-> NF1 + RasGDP", kf="k4", kr="km4", labels=("R4f", "R4r"))

    # R5: Reversible association of NF1 and RasGTP
    # NF1 + RasGTP <-> RasGTP_minus_NF1
    rxns += reversible("NF1 + RasGTP <-> RasGTP_minus_NF1", kf="k5", kr="km5", labels=("R5f", "R5r"))

    return rxns

BIOMD0000000692_system = [{
    # Metadata
    "crn_name": "BIOMD0000000692",
    "model_name": "Phillips2003",
    "reactions": build_rxns_BIOMD0000000692(),

    # Species names (LaTeX)
    "species_latex_names": {
        'Pi': r'\mathrm{Pi}',
        'RasGTP': r'\mathrm{RasGTP}',
        'RasGTP_minus_NF1': r'\mathrm{RasGTP\_minus\_NF1}',
        'RasGTP_minus_NF1_star_': r'\mathrm{RasGTP\_minus\_NF1\_star\_}',
        'RasGDP_minus_NF1_Pi': r'\mathrm{RasGDP\_minus\_NF1\_Pi}',
        'RasGDP_NF1': r'\mathrm{RasGDP\_NF1}',
        'RasGDP': r'\mathrm{RasGDP}',
        'NF1': r'\mathrm{NF1}'
    },

    # Text descriptions of species
    "species_descriptions": {
        r'\mathrm{Pi}': 'Inorganic phosphate',
        r'\mathrm{RasGTP}': 'Active Ras protein',
        r'\mathrm{RasGTP\_minus\_NF1}' : 'RasGTP-NF1 complex',
        r'\mathrm{RasGTP\_minus\_NF1\_star\_}': 'Isomerised RasGTP-NF1 complex',
        r'\mathrm{RasGDP\_minus\_NF1\_Pi}': 'RasGDP-NF1-Pi complex',
        r'\mathrm{RasGDP\_NF1}': 'RasGDP-NF1 complex',
        r'\mathrm{RasGDP}': 'Inactive Ras protein',
        r'\mathrm{NF1}': 'Neurofibromin'
    },

    "keep_species": None, # do not force any species to be unreduced.

    # Rate constant names (LaTeX)
    "rate_constants_latex": {
        'k1': r'k_{1}', 'km1': r'k_{-1}',
        'k2': r'k_{2}', 'km2': r'k_{-2}',
        'k3': r'k_{3}', 'km3': r'k_{-3}',
        'k4': r'k_{4}', 'km4': r'k_{-4}',
        'k5': r'k_{5}', 'km5': r'k_{-5}'
    },

    # Rate constant numeric values
    "rate_constant_values": {
        'k1': 19.5, 'km1': 0.22, # R1
        'k2': 40,  'km2': 1.08e-4, # R2
        'k3': 418, 'km3': 5.5,  # R3
        'k4': 46.5, 'km4': 1.2, # R4
        'k5': 1.2, 'km5': 6.36   # R5
    },

    # Rate constant units
    "rate_constant_units": {
        'k1':  r"$\mathrm{sec^{-1}}$",
        'km1': r"$\mathrm{sec^{-1}}$",
        'k2':  r"$\mathrm{sec^{-1}}$",
        'km2': r"$\mathrm{(\mu M)^{-1}\,sec^{-1}}$",
        'k3':  r"$\mathrm{sec^{-1}}$",
        'km3': r"$\mathrm{sec^{-1}}$",
        'k4':  r"$\mathrm{sec^{-1}}$",
        'km4': r"$\mathrm{(\mu M)^{-1}\,sec^{-1}}$",
        'k5':  r"$\mathrm{(\mu M)^{-1}\,sec^{-1}}$",
        'km5': r"$\mathrm{sec^{-1}}$",
    },

    # Initial conditions
    "initial_condition_values": {
        'Pi': 1,
        'RasGTP': 1,
        'RasGTP_minus_NF1': 0,
        'RasGTP_minus_NF1_star_': 0,
        'RasGDP_minus_NF1_Pi': 0,
        'RasGDP_NF1': 0,
        'RasGDP': 0,
        'NF1': 10
    },

    # Initial condition units
    "initial_condition_units": {
        'Pi': r"$\mathrm{\mu M}$",
        'RasGTP': r"$\mathrm{\mu M}$",
        'RasGTP_minus_NF1': r"$\mathrm{\mu M}$",
        'RasGTP_minus_NF1_star_': r"$\mathrm{\mu M}$",
        'RasGDP_minus_NF1_Pi': r"$\mathrm{\mu M}$",
        'RasGDP_NF1': r"$\mathrm{\mu M}$",
        'RasGDP': r"$\mathrm{\mu M}$",
        'NF1': r"$\mathrm{\mu M}$",
    },

    # Minimum time and unit to optimise non-dimensionalisation over
    "T_min": (0.1, "sec"),
    # Maximum time and unit to optimise non-dimensionalisation over
    "T_max": (0.6, "sec")
}]