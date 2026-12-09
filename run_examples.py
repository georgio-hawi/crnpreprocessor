from pathlib import Path
import re
from crnpreprocessor import preprocess_crns

# Import example CRNs
from example_crns.BIOMD0000000647 import BIOMD0000000647_system
from example_crns.BIOMD0000000692 import BIOMD0000000692_system

# Create a list of systems to analyse
systems = []
systems.extend(BIOMD0000000647_system)
systems.extend(BIOMD0000000692_system)

# Scipy ODE solver options
solver_opts = dict(method="Radau", atol=1e-12, rtol=1e-9)

# Output directory for .pkl files of CRNNondim non-dimensionalisations.
cache_directory = "cache"

# Run all packaged examples over the supported basis types, nondim metrics, and methods.
basis_types = ["Polynomial", "Laurent"]
nondim_metrics = ["deviation", "maximum"]
methods = ["Magnitude", "Monomial"]

for system in systems:
    crn_name = system.get("crn_name")
    for nondim_metric in nondim_metrics:
        for basis_type in basis_types:
            basis_type = basis_type.lower()
            cached_file = f"{cache_directory}/{crn_name}_{nondim_metric}_{basis_type}_nondim.pkl"
            for method in methods:
                method = method.lower()
                outdir = f"out/{crn_name}/{nondim_metric}/{basis_type}/{method}"
                preprocess_crns(
                    system,
                    document_title=f'{system.get("model_name")} Non-dimensionalisation and Preprocessing',
                    outdir=outdir,
                    verbose=True,
                    solver_opts=solver_opts,
                    n_jobs = None, # Number of CPU cores to use. Set to None for automatic selection.
                    nondim_metric=nondim_metric,
                    basis_type=basis_type,
                    method=method,
                    cached_files=cached_file,
                    cache_directory=cache_directory,
                )