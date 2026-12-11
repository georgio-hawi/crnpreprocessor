# CRNPreprocessor
CRNPreprocessor is a Python library for automating the preprocessing of mass-action chemical reaction networks (CRNs). It was developed by Georgio Hawi and Martin Wechselberger, with an accompanying paper, [Automated Preprocessing of Chemical Reaction Networks with CRNPreprocessor](https://arxiv.org/abs/2612.15902), available on arXiv. Please direct all enquiries to georgio.hawi (at) sydney.edu.au.

Given a mass-action CRN, CRNPreprocessor automates the non-dimensionalisation, via [CRNNondim](https://github.com/georgio-hawi/crnnondim/), and exact model reduction via stoichiometric compatibility class analysis, producing a comprehensive LaTeX report along with accompanying Python code to simulate both the full and reduced CRNs.

## Installation

From PyPI (recommended):

```bash
pip install crnpreprocessor
```

From source with uv:

```bash
git clone https://github.com/georgio-hawi/crnpreprocessor.git
cd crnpreprocessor
uv sync
```

**Note:** CRNPreprocessor requires [CRNNondim](https://github.com/georgio-hawi/crnnondim/) for non-dimensionalisation.

## Quick start

After setting up the project with uv, run the full end-to-end example:

```bash
cd crnpreprocessor
uv run python run_examples.py
```

Or use the library directly:

```python
from crnpreprocessor import reversible, preprocess_crns

# Define the chemical reaction network.
system = {
    # Name of the network, used to identify the generated outputs.
    "crn_name": "reversible_pair",

    # Reversible reaction A <-> B, with forward and reverse rate constants.
    "reactions": reversible("A <-> B", kf="kf", kr="kr"),

    # Numerical values of the forward and reverse rate constants.
    "rate_constant_values": {"kf": 2.0, "kr": 1.0},

    # Initial concentrations of the chemical species.
    "initial_condition_values": {"A": 2.0, "B": 1.0},

    # Beginning of the time interval used for trajectory-based analysis.
    "T_min": 0.1,

    # End of the time interval used for trajectory-based analysis.
    "T_max": 1.0,
}

# Preprocess the network and generate the corresponding outputs.
preprocess_crns(
    system,                      # Dictionary defining the chemical reaction network.
    outdir="out",                # Directory for generated models, scripts, and reports.
    cache_directory="cache",    # Directory for storing and reusing cached computations.
    method="Monomial",          # Select eliminated species using the monomial-based criterion.
    basis_type="Laurent",       # Use Laurent-basis nondimensionalisation.
    n_jobs=1,                   # Number of parallel jobs used during preprocessing.
)
```

## Project layout

```text
crnpreprocessor/
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── cache/
│   ├── BIOMD0000000647_deviation_laurent_nondim.pkl
│   ├── BIOMD0000000647_deviation_polynomial_nondim.pkl
│   ├── BIOMD0000000647_maximum_laurent_nondim.pkl
│   ├── BIOMD0000000647_maximum_polynomial_nondim.pkl
│   ├── BIOMD0000000692_deviation_laurent_nondim.pkl
│   ├── BIOMD0000000692_deviation_polynomial_nondim.pkl
│   ├── BIOMD0000000692_maximum_laurent_nondim.pkl
│   └── BIOMD0000000692_maximum_polynomial_nondim.pkl
├── example_crns/
│   ├── BIOMD0000000647.py
│   ├── BIOMD0000000692.py
│   └── __init__.py
├── out/
│   ├── BIOMD0000000647/
│   │   ├── deviation/
│   │   │   ├── laurent/
│   │   │   │   ├── magnitude/
│   │   │   │   │   ├── BIOMD0000000647_deviation_laurent_magnitude_preprocessed.pkl
│   │   │   │   │   ├── BIOMD0000000647_deviation_laurent_magnitude_preprocessed_code.py
│   │   │   │   │   └── BIOMD0000000647_deviation_laurent_magnitude.tex
│   │   │   │   └── monomial/
│   │   │   │       ├── BIOMD0000000647_deviation_laurent_monomial_preprocessed.pkl
│   │   │   │       ├── BIOMD0000000647_deviation_laurent_monomial_preprocessed_code.py
│   │   │   │       └── BIOMD0000000647_deviation_laurent_monomial.tex
│   │   │   └── polynomial/
│   │   │       ├── magnitude/
│   │   │       │   ├── BIOMD0000000647_deviation_polynomial_magnitude_preprocessed.pkl
│   │   │       │   ├── BIOMD0000000647_deviation_polynomial_magnitude_preprocessed_code.py
│   │   │       │   └── BIOMD0000000647_deviation_polynomial_magnitude.tex
│   │   │       └── monomial/
│   │   │           ├── BIOMD0000000647_deviation_polynomial_monomial_preprocessed.pkl
│   │   │           ├── BIOMD0000000647_deviation_polynomial_monomial_preprocessed_code.py
│   │   │           └── BIOMD0000000647_deviation_polynomial_monomial.tex
│   │   └── maximum/
│   │       ├── laurent/
│   │       │   ├── magnitude/
│   │       │   │   ├── BIOMD0000000647_maximum_laurent_magnitude_preprocessed.pkl
│   │       │   │   ├── BIOMD0000000647_maximum_laurent_magnitude_preprocessed_code.py
│   │       │   │   └── BIOMD0000000647_maximum_laurent_magnitude.tex
│   │       │   └── monomial/
│   │       │       ├── BIOMD0000000647_maximum_laurent_monomial_preprocessed.pkl
│   │       │       ├── BIOMD0000000647_maximum_laurent_monomial_preprocessed_code.py
│   │       │       └── BIOMD0000000647_maximum_laurent_monomial.tex
│   │       └── polynomial/
│   │           ├── magnitude/
│   │           │   ├── BIOMD0000000647_maximum_polynomial_magnitude_preprocessed.pkl
│   │           │   ├── BIOMD0000000647_maximum_polynomial_magnitude_preprocessed_code.py
│   │           │   └── BIOMD0000000647_maximum_polynomial_magnitude.tex
│   │           └── monomial/
│   │               ├── BIOMD0000000647_maximum_polynomial_monomial_preprocessed.pkl
│   │               ├── BIOMD0000000647_maximum_polynomial_monomial_preprocessed_code.py
│   │               └── BIOMD0000000647_maximum_polynomial_monomial.tex
│   └── BIOMD0000000692/
│       ├── deviation/
│       │   ├── laurent/
│       │   │   ├── magnitude/
│       │   │   │   ├── BIOMD0000000692_deviation_laurent_magnitude_preprocessed.pkl
│       │   │   │   ├── BIOMD0000000692_deviation_laurent_magnitude_preprocessed_code.py
│       │   │   │   └── BIOMD0000000692_deviation_laurent_magnitude.tex
│       │   │   └── monomial/
│       │   │       ├── BIOMD0000000692_deviation_laurent_monomial_preprocessed.pkl
│       │   │       ├── BIOMD0000000692_deviation_laurent_monomial_preprocessed_code.py
│       │   │       └── BIOMD0000000692_deviation_laurent_monomial.tex
│       │   └── polynomial/
│       │       ├── magnitude/
│       │       │   ├── BIOMD0000000692_deviation_polynomial_magnitude_preprocessed.pkl
│       │       │   ├── BIOMD0000000692_deviation_polynomial_magnitude_preprocessed_code.py
│       │       │   └── BIOMD0000000692_deviation_polynomial_magnitude.tex
│       │       └── monomial/
│       │           ├── BIOMD0000000692_deviation_polynomial_monomial_preprocessed.pkl
│       │           ├── BIOMD0000000692_deviation_polynomial_monomial_preprocessed_code.py
│       │           └── BIOMD0000000692_deviation_polynomial_monomial.tex
│       └── maximum/
│           ├── laurent/
│           │   ├── magnitude/
│           │   │   ├── BIOMD0000000692_maximum_laurent_magnitude_preprocessed.pkl
│           │   │   ├── BIOMD0000000692_maximum_laurent_magnitude_preprocessed_code.py
│           │   │   └── BIOMD0000000692_maximum_laurent_magnitude.tex
│           │   └── monomial/
│           │       ├── BIOMD0000000692_maximum_laurent_monomial_preprocessed.pkl
│           │       ├── BIOMD0000000692_maximum_laurent_monomial_preprocessed_code.py
│           │       └── BIOMD0000000692_maximum_laurent_monomial.tex
│           └── polynomial/
│               ├── magnitude/
│               │   ├── BIOMD0000000692_maximum_polynomial_magnitude_preprocessed.pkl
│               │   ├── BIOMD0000000692_maximum_polynomial_magnitude_preprocessed_code.py
│               │   └── BIOMD0000000692_maximum_polynomial_magnitude.tex
│               └── monomial/
│                   ├── BIOMD0000000692_maximum_polynomial_monomial_preprocessed.pkl
│                   ├── BIOMD0000000692_maximum_polynomial_monomial_preprocessed_code.py
│                   └── BIOMD0000000692_maximum_polynomial_monomial.tex
├── pyproject.toml
├── run_examples.py
├── src/
│   └── crnpreprocessor/
│       ├── __init__.py
│       ├── analyser.py
│       ├── analysis_sections.py
│       ├── codegen.py
│       ├── latex_generator.py
│       ├── pipeline.py
│       ├── reactions.py
│       └── reduction_core.py
└── uv.lock
```

## Citation

If you use this software in your research, please cite it as follows:

> Georgio Hawi and Martin Wechselberger. **Automated Preprocessing of Chemical Reaction Networks with CRNPreprocessor**. [arXiv:2612.15902](https://arxiv.org/abs/2612.15902), 2026.

```bibtex
@misc{Hawi2026,
  title = {Automated Preprocessing of Chemical Reaction Networks with {CRNPreprocessor}},
  author = {Georgio Hawi and Martin Wechselberger},
  year = {2026},
  eprint = {2612.15902},
  archivePrefix = {arXiv},
  primaryClass = {math.DS},
  doi = {10.48550/arXiv.2612.15902},
  url = {https://arxiv.org/abs/2612.15902}
}
```

## Licence

This project is licensed under the terms of the MIT licence.