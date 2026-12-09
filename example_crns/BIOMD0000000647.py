# Model: Kwang2003 - RKIP regulation of the ERK pathway
from crnpreprocessor import reaction, reversible

def build_rxns_BIOMD0000000647():
    """
    Constructs the reaction network for the Kwang2003 model.
    """
    rxns = []

    # R1: Reversible association of RKIP and Raf1
    # RKIP + Raf1 <-> Raf1_RKIP
    rxns += reversible("RKIP + Raf1 <-> Raf1_RKIP", kf="k1", kr="km1", labels=("R1f", "R1r"))

    # R2: Irreversible phosphorylation of RKIP by ERKPP within the Raf1_RKIP_ERKPP complex (releases ERK)
    # Raf1_RKIP_ERKPP -> ERK + RKIPP + Raf1
    rxns += [reaction("Raf1_RKIP_ERKPP -> ERK + RKIPP + Raf1", k="k2", label=("R2"))]

    # R3: Reversible binding of ERKPP to Raf1_RKIP complex
    # ERKPP + Raf1_RKIP <-> Raf1_RKIP_ERKPP
    rxns += reversible("ERKPP + Raf1_RKIP <-> Raf1_RKIP_ERKPP", kf="k3", kr="km3", labels=("R3f", "R3r"))

    # R4: Irreversible dissociation of MEKPP_ERK complex
    # MEKPP_ERK -> ERKPP + MEKPP
    rxns += [reaction("MEKPP_ERK -> ERKPP + MEKPP", k="k4", label=("R4"))]

    # R5: Reversible association of ERK and MEKPP
    # ERK + MEKPP <-> MEKPP_ERK
    rxns += reversible("ERK + MEKPP <-> MEKPP_ERK", kf="k5", kr="km5", labels=("R5f", "R5r"))

    # R6: Irreversible dephosphorylation of RKIP
    # RKIPP_RP -> RKIP + RP
    rxns += [reaction("RKIPP_RP -> RKIP + RP", k="k6", label=("R6"))]

    # R7: Reversible association of Phosphorylated RKIP and RP
    # RKIPP + RP <-> RKIPP_RP
    rxns += reversible("RKIPP + RP <-> RKIPP_RP", kf="k7", kr="km7", labels=("R7f", "R7r"))

    return rxns

BIOMD0000000647_system = [{
    # Metadata
    "crn_name": "BIOMD0000000647",
    "model_name": "Kwang2003",
    "reactions": build_rxns_BIOMD0000000647(),

    # Species names (LaTeX)
    "species_latex_names": {
        'Raf1': r'\mathrm{Raf1}',
        'RKIP': r'\mathrm{RKIP}',
        'Raf1_RKIP': r'\mathrm{Raf1\_RKIP}',
        'Raf1_RKIP_ERKPP': r'\mathrm{Raf1\_RKIP\_ERKPP}',
        'ERK': r'\mathrm{ERK}',
        'RKIPP': r'\mathrm{RKIPP}',
        'MEKPP': r'\mathrm{MEKPP}',
        'MEKPP_ERK': r'\mathrm{MEKPP\_ERK}',
        'ERKPP': r'\mathrm{ERKPP}',
        'RP': r'\mathrm{RP}',
        'RKIPP_RP': r'\mathrm{RKIPP\_RP}'
    },

    # Text descriptions of species
    "species_descriptions": {
        r'\mathrm{Raf1}': 'Raf-1 kinase',
        r'\mathrm{RKIP}': 'Raf kinase inhibitor protein',
        r'\mathrm{Raf1\_RKIP}': 'Raf-1-RKIP complex',
        r'\mathrm{Raf1\_RKIP\_ERKPP}': 'Raf-1-RKIP-ERKPP complex',
        r'\mathrm{ERK}': 'Extracellular signal-regulated kinase',
        r'\mathrm{RKIPP}': 'Phosphorylated RKIP',
        r'\mathrm{MEKPP}': 'Doubly phosphorylated MAPK/ERK kinase',
        r'\mathrm{MEKPP\_ERK}': 'MEKPP-ERK complex',
        r'\mathrm{ERKPP}': 'Doubly phosphorylated ERK',
        r'\mathrm{RP}': 'RKIP phosphatase',
        r'\mathrm{RKIPP\_RP}': 'RKIPP-RP complex',
    },

    "keep_species": None, # do not force any species to be unreduced.

    # Rate constant names (LaTeX)
    "rate_constants_latex": {
        'k1': r'k_{1}', 'km1': r'k_{-1}',
        'k2': r'k_{2}',
        'k3': r'k_{3}', 'km3': r'k_{-3}',
        'k4': r'k_{4}',
        'k5': r'k_{5}', 'km5': r'k_{-5}',
        'k6': r'k_{6}',
        'k7': r'k_{7}', 'km7': r'k_{-7}',
    },

    # Rate constant numeric values
    "rate_constant_values": {
        'k1': 0.53,     'km1': 0.0072,  # R1
        'k2': 0.0315,                   # R2
        'k3': 0.625,    'km3': 0.00245, # R3
        'k4': 0.071,                    # R4
        'k5': 0.8,      'km5': 0.0075,  # R5
        'k6': 0.87,                     # R6
        'k7': 0.92,     'km7': 0.00122, # R7
    },

    # Rate constant units
    "rate_constant_units": {
        'k1':  r"$\mathrm{(\mu M)^{-1}\,sec^{-1}}$",
        'km1': r"$\mathrm{sec^{-1}}$",
        'k2':  r"$\mathrm{sec^{-1}}$",
        'k3':  r"$\mathrm{(\mu M)^{-1}\,sec^{-1}}$",
        'km3': r"$\mathrm{sec^{-1}}$",
        'k4':  r"$\mathrm{sec^{-1}}$",
        'k5':  r"$\mathrm{(\mu M)^{-1}\,sec^{-1}}$",
        'km5': r"$\mathrm{sec^{-1}}$",
        'k6':  r"$\mathrm{sec^{-1}}$",
        'k7':  r"$\mathrm{(\mu M)^{-1}\,sec^{-1}}$",
        'km7': r"$\mathrm{sec^{-1}}$",
    },

    # Initial conditions
    "initial_condition_values": {
        'Raf1': 2.0,
        'RKIP': 2.5,
        'Raf1_RKIP': 0.0,
        'Raf1_RKIP_ERKPP': 0.0,
        'ERK': 0.0,
        'RKIPP': 0.0,
        'MEKPP': 2.5,
        'MEKPP_ERK': 0.0,
        'ERKPP': 2.5,
        'RP': 3.0,
        'RKIPP_RP': 0.0,
    },
    
    # Initial condition units
    "initial_condition_units": {
        'Raf1': r"$\mathrm{\mu M}$",
        'RKIP': r"$\mathrm{\mu M}$",
        'Raf1_RKIP': r"$\mathrm{\mu M}$",
        'Raf1_RKIP_ERKPP': r"$\mathrm{\mu M}$",
        'ERK': r"$\mathrm{\mu M}$",
        'RKIPP': r"$\mathrm{\mu M}$",
        'MEKPP': r"$\mathrm{\mu M}$",
        'MEKPP_ERK': r"$\mathrm{\mu M}$",
        'ERKPP': r"$\mathrm{\mu M}$",
        'RP': r"$\mathrm{\mu M}$",
        'RKIPP_RP': r"$\mathrm{\mu M}$",
    },
    # Minimum time and unit to optimise non-dimensionalisation over
    "T_min": (2, "sec"),
    # Maximum time and unit to optimise non-dimensionalisation over
    "T_max": (10, "sec"),
}]