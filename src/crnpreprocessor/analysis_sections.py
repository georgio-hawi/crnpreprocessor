from typing import List, Sequence, Optional, Any
from collections.abc import Mapping
import sympy as sp
import math
from .reactions import Reaction, Rate
# --------------------------------------------------------------------------- #

def build_mass_action_system(reactions: Sequence[Reaction]):
    r"""Build a symbolic mass-action CRN representation.

    This constructs the stoichiometric matrix S, the reaction-rate vector
    V(\mathbf{X}), and the symbolic right-hand side S V(\mathbf{X})
    for a list of mass-action reactions.

    Parameters
    ----------
    reactions : sequence of Reaction
        Reaction list describing reactants, products and rate parameters.

    Returns
    -------
    dict
        Dictionary with keys:

        - "species" : list of str
            Sorted species names.
        - "species_idx" : dict of str to int
            Mapping from species name to index in species.
        - "S" : sympy.Matrix
            Stoichiometric matrix of shape (n_species, n_reactions).
        - "x_syms" : list of sympy.Symbol
            State symbols (one per species), declared nonnegative.
        - "V" : sympy.Matrix
            Reaction-rate vector of length n_reactions.
        - "params" : tuple of sympy.Symbol
            Unique rate-parameter symbols.
        - "rhs_sym" : sympy.Matrix
            Symbolic right-hand side S*V.

    Raises
    ------
    ValueError
        If reactions is empty or the resulting stoichiometry has an all-zero row or
        column.
    TypeError
        If reactions is not a sequence of Reaction objects.
    """
    if reactions is None or not isinstance(reactions, Sequence) or isinstance(reactions, (str, bytes)) or len(reactions) == 0:
        raise ValueError("reactions must be a non-empty sequence of Reaction objects.")
    if not all(isinstance(r, Reaction) for r in reactions):
        raise TypeError("reactions must be a sequence of Reaction objects.")

    species_set = set()
    for r in reactions:
        species_set.update(r.reactants.keys())
        species_set.update(r.products.keys())
    species = sorted(list(species_set))
    if not species:
        raise ValueError("At least one species is required to build the CRN system.")
    idx = {s: i for i, s in enumerate(species)}
    n, m = len(species), len(reactions)

    S = sp.zeros(n, m)
    for j, r in enumerate(reactions):
        for s, c in r.products.items(): S[idx[s], j] += c
        for s, c in r.reactants.items(): S[idx[s], j] -= c

    # Mirror CRNNondim structural checks on S
    from crnnondim.utils import ensure_constant_stoichiometry, has_all_zero_row_or_col
    S = ensure_constant_stoichiometry(sp.Matrix(S))
    if has_all_zero_row_or_col(S):
        raise ValueError("All rows and all columns of the stoichiometric matrix, S, must be non-zero.")

    x_syms = [sp.symbols(s, nonnegative=True) for s in species]

    # helper: allow either Rate constant objects or strings/numbers
    def _as_rate_symbol(k: Any, j: int) -> sp.Expr:
        """Preserve a fixed numeric rate or create a positive rate symbol.

        Parameters
        ----------
        k : object
            Rate specification attached to a reaction. Common inputs include an
            existing SymPy symbol, a string name, or a lightweight wrapper holding
            a name attribute.
        j : int
            Zero-based reaction index. Used to generate a fallback name when k
            does not provide one.

        Returns
        -------
        sympy.Expr
            Fixed numeric rate or positive symbol for reaction j.
        """
        if isinstance(k, (int, float, sp.Number)):
            return sp.sympify(k)
        if isinstance(k, sp.Symbol):
            kname = k.name
        elif isinstance(k, str):
            kname = k
        else:
            kname = f"k{j+1}"
        return sp.Symbol(kname, positive=True)

    V_entries: List[sp.Expr] = []
    params_set = set()
    for j, r in enumerate(reactions):
        kj = _as_rate_symbol(r.k, j)
        params_set.update(kj.free_symbols)
        monomial = sp.Integer(1)
        for s, coeff in r.reactants.items():
            monomial *= x_syms[idx[s]] ** coeff
        V_entries.append(kj * monomial)
    V = sp.Matrix(V_entries)

    params = tuple(sorted(list(params_set), key=lambda s: s.name))
    rhs_sym = S * V

    return {"species": species, "S": sp.Matrix(S), "x_syms": x_syms, "V": V, "params": params, "rhs_sym": rhs_sym, "species_idx": idx}

def find_conserved_quantities(sys, integer_basis: bool = True):
    r"""Compute linear conservation laws for a CRN.

    Conservation laws correspond to the left nullspace of the stoichiometric matrix
    S, i.e. vectors \ell such that \ell^T S = 0. Each such
    vector yields an invariant \ell^T \mathbf{X}.

    Parameters
    ----------
    sys : dict
        System dictionary produced by build_mass_action_system.
    integer_basis : bool, optional
        If True, attempt to convert each nullspace basis vector to an integer vector
        by clearing denominators and dividing by the gcd.

    Returns
    -------
    dict
        Dictionary containing the stoichiometry rank and a basis for the conserved
        quantities. Keys include "basis_vectors", "integer_vectors", and
        "expressions" (the invariant linear forms in the state variables).

    Notes
    -----
    The integer conversion is heuristic: it uses rational approximation via
    sympy.nsimplify and then clears denominators.
    """
    S: sp.Matrix = sys["S"]
    left_null = S.T.nullspace()
    
    def _to_integer_vector(v: sp.Matrix) -> sp.Matrix:
        # Use nsimplify to get rational approximations, then clear denominators
        """Convert a nullspace basis vector to an integer vector.

        Parameters
        ----------
        v : sympy.Matrix
            Column vector (typically from S.T.nullspace()).

        Returns
        -------
        sympy.Matrix
            Column vector with integer entries obtained by rational approximation,
            clearing denominators, and dividing by the gcd of coefficients.
        """
        coeffs = [sp.nsimplify(ci) for ci in list(v)]
        denoms = [c.q if isinstance(c, sp.Rational) else 1 for c in coeffs]
        lcm = 1
        for d in denoms: lcm = sp.ilcm(lcm, d)
        ints = [int(c * lcm) for c in coeffs]
        
        # Simplify by dividing by GCD
        nz = [abs(k) for k in ints if k != 0]
        if not nz: return sp.Matrix(ints)
        g = nz[0]
        for k in nz[1:]: g = math.gcd(g, k)
        ints = [k // g for k in ints]
        
        # Normalise sign to make first non-zero element positive
        for k in ints:
            if k != 0:
                if k < 0: ints = [-kk for kk in ints]
                break
        return sp.Matrix(ints)

    basis_vectors = [sp.Matrix(v) for v in left_null]
    integer_vectors = [_to_integer_vector(v) for v in basis_vectors] if integer_basis else basis_vectors
    
    expressions = [sum(c * x for c, x in zip(v, sys["x_syms"])) for v in integer_vectors]

    # Rank-nullity for S.T gives rank(S) = number of species - nullity(S.T).
    # Reuse the nullspace result above instead of running a second elimination.
    rank = S.rows - len(left_null)

    return {
        "rank": int(rank), "num_conserved": len(left_null),
        "basis_vectors": basis_vectors, "integer_vectors": integer_vectors,
        "expressions": expressions
    }

def solve_conserved_expressions(sys, cq, dependent_species: Optional[Sequence[str]] = None):
    r"""Solve conservation laws for a chosen set of dependent species.

    Given a conservation-law matrix C and constants \mathbf{c},
    this routine selects a set of dependent species \mathbf{X}_E and solves
    C_E X_E + C_F X_F = c to express eliminated variables in terms of free
    variables and conservation constants.

    Parameters
    ----------
    sys : dict
        System dictionary produced by build_mass_action_system.
    cq : dict
        Output from find_conserved_quantities, providing integer conservation
        vectors.
    dependent_species : sequence of str, optional
        Species names to treat as dependent/eliminated. If omitted, a pivot set from
        the RREF of the conservation matrix is used.

    Returns
    -------
    dict
        Dictionary with keys:

        - "dependent" : list of str
        - "free" : list of str
        - "exprs" : dict of str to sympy.Expr
            Expressions for dependent species.
        - "subs" : dict of sympy.Symbol to sympy.Expr
            Substitution map for dependent state symbols.
        - "C" : sympy.Matrix
            Conservation matrix.
        - "constants_syms" : sympy.Matrix
            Symbol vector (c_1, ..., c_q).

    Raises
    ------
    ValueError
        If the provided dependent_species do not yield an invertible conservation
        submatrix.
    RuntimeError
        If a full pivot set cannot be determined automatically.
    """
    species, x_syms = sys["species"], sys["x_syms"]
    r = len(species)
    vecs = cq["integer_vectors"]
    rows = [sp.Matrix(v).T for v in vecs]
    C = sp.Matrix.vstack(*rows) if rows else sp.zeros(0, r)
    n = C.rows

    if n == 0:
        return {"dependent": [], "free": species[:], "exprs": {}, "subs": {}, "C": C, "constants_syms": sp.Matrix([])}

    Csyms = sp.Matrix([sp.Symbol(f"c_{i+1}", real=True) for i in range(n)])

    if dependent_species is None:
        _, pivots = C.rref()
        if len(pivots) != n: raise RuntimeError("Could not find a full set of pivot columns for C.")
        dep_idx = list(pivots)
    else:
        dep_idx = [species.index(s) for s in dependent_species]
        if len(dep_idx) != n or len(set(dep_idx)) != n or (C.rows > 0 and sp.Matrix(C[:, dep_idx]).rank() != n):
            raise ValueError("Chosen dependent_species do not yield an invertible submatrix of C.")
    
    free_idx = [j for j in range(r) if j not in dep_idx]
    
    C_dep, C_free = C[:, dep_idx], C[:, free_idx]
    x_dep_syms, x_free_syms = sp.Matrix([x_syms[j] for j in dep_idx]), sp.Matrix([x_syms[j] for j in free_idx])

    rhs = Csyms - C_free * x_free_syms
    x_dep_expr = sp.simplify(C_dep.LUsolve(rhs))
    
    dep_names, free_names = [species[j] for j in dep_idx], [species[j] for j in free_idx]
    exprs = {name: expr for name, expr in zip(dep_names, list(x_dep_expr))}
    subs = {sym: expr for sym, expr in zip(list(x_dep_syms), list(x_dep_expr))}

    return {"dependent": dep_names, "free": free_names, "exprs": exprs, "subs": subs, "C": C, "constants_syms": Csyms}

def nondimensionalise_system(sys, k_T, species_scalings):
    """Apply time and species scalings to obtain a dimensionless system.

    Given the dimensional system dX/dT = rhs_sym with time scaling
    T = k_T * t and species scalings X_i = K_i * x_i, the resulting
    dimensionless dynamics are:

    dx_i/dt = (k_T / K_i) * rhs_sym_i(K * x).

    Parameters
    ----------
    sys : dict
        System dictionary produced by build_mass_action_system.
    k_T : sympy.Expr or float
        Time scaling constant/expression.
    species_scalings : Mapping[str, sympy.Expr or float]
        Mapping from species name to its scaling factor K_i.

    Returns
    -------
    dict
        Dictionary with keys:

        - "rhs_nd_sym" : sympy.Matrix
            Dimensionless right-hand side in variables x_i.
        - "k_T" : sympy.Expr
            Normalised time scaling expression.
        - "k_species_map" : dict of str to sympy.Expr
            Species scaling factors keyed by species name.
        - "subs_dim_to_nd" : dict of sympy.Symbol to sympy.Expr
            Substitution mapping dimensional symbols to K_i * x_i.
        - "x_nd_syms" : list of sympy.Symbol
            Dimensionless state symbols.
    """
    species, x_syms, rhs_dim = sys["species"], sys["x_syms"], sys["rhs_sym"]
    kT_obj = sp.sympify(k_T)
    K_map = {s: sp.sympify(v) for s, v in species_scalings.items()}
    for scale in [kT_obj, *K_map.values()]:
        if scale.is_positive is False or (scale.is_number and (scale.is_finite is not True or scale.is_positive is not True)):
            raise ValueError("Time and species scalings must be positive and finite.")

    x_nd_syms = [sp.Symbol(f"x_{i+1}", nonnegative=True) for i in range(len(species))]
    subs_dim_to_nd = {X: K_map[name] * x_nd for name, X, x_nd in zip(species, x_syms, x_nd_syms)}
    rhs_sub = rhs_dim.xreplace(subs_dim_to_nd)

    rhs_nd_sym = sp.Matrix([(kT_obj / K_map[name]) * rhs_i for name, rhs_i in zip(species, rhs_sub)])
    
    return {"rhs_nd_sym": rhs_nd_sym, "k_T": kT_obj, "k_species_map": K_map, "subs_dim_to_nd": subs_dim_to_nd, "x_nd_syms": x_nd_syms}

def extract_V_structure(sys):
    """Extract kinetic orders and parameter factors from the reaction-rate vector.

    Each mass-action rate is written as V_j = coeff_j * prod_i X_i**nu_{ij}.
    The routine returns the exponent matrix Nu (kinetic orders) and the
    corresponding coefficient factors coeff_j (typically products of rate
    parameters).

    Parameters
    ----------
    sys : dict
        System dictionary produced by build_mass_action_system.

    Returns
    -------
    Nu : sympy.Matrix
        Integer matrix of kinetic orders with shape (n_reactions, n_species).
    coeffs : list of sympy.Expr
        Coefficient factors extracted from each entry of V.
    """
    V, x_syms, params = sys["V"], sys["x_syms"], sys["params"]
    Nu_rows, coeffs = [], []
    
    # Create a set of param symbols for quick checking
    params_set = set(params)

    for expr in V:
        # Separate coefficients from variables
        c, m = expr.as_coeff_mul(*x_syms)
        
        # Identify which part of the coefficient are the rate constants
        coeff_term = c
        
        coeffs.append(coeff_term)
        mono = expr / coeff_term
        
        pdict = mono.as_powers_dict()
        nu_vec = [int(pdict.get(s, 0)) for s in x_syms]
        Nu_rows.append(nu_vec)
        
    return sp.Matrix(Nu_rows), coeffs

def auto_nondimensionalise(
    sys,
    pinned,
    rate_constant_values=None,
    initial_condition_values=None,
    T_min: float | None = None,
    T_max: float | None = None,
    solver_opts: Optional[dict] = None,
    basis_type: str = "Polynomial",
    nondim_metric: str = "deviation",
    dimensionally_consistent_sets=None,
    n_jobs: Optional[int] = None,
):
    """Run CRNNondim to produce a nondimensionalisation, optionally using numeric values.

    This is a convenience wrapper around CRNNondim that prepares inputs from the
    symbolic system dictionary and optional user constraints.

    Parameters
    ----------
    sys : dict
        System dictionary produced by build_mass_action_system.
    pinned : Mapping[str, sympy.Expr]
        Mapping from species name to a fixed scaling symbol/expression. Pinned
        entries are passed to CRNNondim as fixed K values.
    rate_constant_values : Mapping[str, float], optional
        Numeric values for rate constants, keyed by parameter name. If provided
        together with initial_condition_values and T_max, the numeric optimiser
        find_optimal_nondim is used.
    initial_condition_values : Mapping[str, float], optional
        Numeric initial conditions, keyed by species name.
    T_min : float or None, optional
        Start time (in dimensional units) used by the numeric optimiser when
        applicable. If omitted/None, defaults to T_max (i.e. the O(1) deviation
        penalty is evaluated at the final time only).
    T_max : float or None, optional
        End time required by the numeric optimiser. If None, an example symbolic
        nondimensionalisation family is selected instead.
    solver_opts : dict, optional
        Options forwarded to SciPy's solve_ivp inside CRNNondim (numeric path).
    basis_type : str, optional
        Basis type string forwarded to CRNNondim.
    nondim_metric : str, optional
        Metric forwarded to CRNNondim when the numeric optimiser is used.
        Allowed values are "deviation" and "maximum".
    dimensionally_consistent_sets : list of sets, optional
        Partition of the state variables into sets with the same dimensions.
        If None, all state variables are assumed to have the same dimensions.
    n_jobs : int or None, optional
        Maximum assignment workers passed to CRNNondim on the numeric path.
        None selects automatically; 1 runs serially. The symbolic-only path
        is unchanged.

    Returns
    -------
    dict
        Dictionary with keys:

        - "crnnondim_result" : dict
            Raw CRNNondim output.
        - "nd" : dict
            Dimensionless system data (scalings, symbols, etc.).
        - "opt" : dict
            Selected/optimal scaling choices, including K_map, kT and
            parameter groupings alpha.

    Raises
    ------
    TypeError
        If mappings are not dict-like.
    ValueError
        If pinned species do not exist in the system, or if numeric values are
        incomplete.
    """
    import sympy as sp
    from crnnondim.find_optimal_nondim import find_optimal_nondim as _find_optimal_nondim

    if not isinstance(basis_type, str):
        raise TypeError("basis_type must be a string ('Laurent' or 'Polynomial').")
    _basis_type_lookup = {"laurent": "Laurent", "polynomial": "Polynomial"}
    basis_type = _basis_type_lookup.get(basis_type.strip().lower(), basis_type)
    if basis_type not in ("Laurent", "Polynomial"):
        raise ValueError("basis_type must be either 'Laurent' or 'Polynomial'.")

    species = sys["species"]
    S = sys["S"]
    V = list(sys["V"])
    X = sp.Matrix(sys["x_syms"])

    dimensional_sets = None
    if dimensionally_consistent_sets is not None:
        symbol_by_name = {str(name): Xsym for name, Xsym in zip(species, X)}
        dimensional_sets = []
        unknown = set()
        for group in dimensionally_consistent_sets:
            if not isinstance(group, (set, frozenset)):
                raise TypeError("dimensionally_consistent_sets must be a list of sets.")
            mapped_group = set()
            for state_var in group:
                name = str(state_var)
                if name not in symbol_by_name:
                    unknown.add(name)
                else:
                    mapped_group.add(symbol_by_name[name])
            dimensional_sets.append(mapped_group)
        if unknown:
            raise ValueError(
                "dimensionally_consistent_sets contains state variables not found in the system: "
                f"{sorted(unknown)}"
            )

    if pinned is None:
        pinned = {}
    if not isinstance(pinned, Mapping):
        raise TypeError("pinned must be a dict-like mapping of species name -> scale symbol.")
    extra_pinned = set(pinned.keys()) - set(species)
    if extra_pinned:
        raise ValueError(f"Pinned species not found in system species list: {sorted(extra_pinned)}")

    # Build fixed_K mapping for CRNNondim (keys are X symbols)
    fixed_K = {}
    for name, Xsym in zip(species, X):
        if name in pinned:
            fixed_K[Xsym] = sp.sympify(pinned[name])

    # Normalise time bounds
    T_max_s = float(T_max) if T_max is not None else None
    if T_min is None or (isinstance(T_min, str) and T_min.strip() == ""):
        T_min_s = float(T_max_s) if T_max_s is not None else 0.0
    else:
        T_min_s = float(T_min)
    if T_max_s is not None and T_max_s < T_min_s:
        raise ValueError("T_max must be >= T_min.")

    # Determine whether we are running the numeric optimiser
    numeric_requested = (
        T_max_s is not None
        and ((rate_constant_values is not None and len(rate_constant_values) > 0)
             or (initial_condition_values is not None and len(initial_condition_values) > 0))
    )

    # Prepare numeric maps when required (CRNNondim requires complete mappings)
    k_numeric = None
    x0_numeric = None
    if numeric_requested:
        if rate_constant_values is None or initial_condition_values is None:
            raise ValueError(
                "Numerical values for all initial conditions, rate constants and a final time T_max need to be provided to find the optimal nondim."
            )
        if not isinstance(rate_constant_values, Mapping) or not isinstance(initial_condition_values, Mapping):
            raise TypeError("rate_constant_values and initial_condition_values must be dict-like mappings.")

        k_numeric = {}
        missing_k = []
        for p in sys["params"]:
            if p.name not in rate_constant_values:
                missing_k.append(p.name)
                continue
            k_numeric[p] = float(rate_constant_values[p.name])
        if missing_k:
            raise ValueError(f"Missing numeric values for rate constants: {missing_k}")

        x0_numeric = {}
        missing_x0 = []
        for name, Xsym in zip(species, X):
            if name not in initial_condition_values:
                missing_x0.append(name)
                continue
            x0_numeric[Xsym] = float(initial_condition_values[name])
        if missing_x0:
            raise ValueError(f"Missing numeric values for initial conditions: {missing_x0}")

        # Numeric optimiser
        res = _find_optimal_nondim(
            S=S, V=V, X=X, fixed_K=fixed_K,
            k_numeric=k_numeric, x0_numeric=x0_numeric,
            T_min=T_min_s,
            T_max=T_max_s,
            basis_type=basis_type,
            nondim_metric=nondim_metric,
            solver_opts=solver_opts,
            dimensionally_consistent_sets=dimensional_sets,
            n_jobs=n_jobs,
        )
    else:
        # Symbolic preprocessing (example family)
        from crnnondim.process_CRN import process_CRN as _process_CRN
        res = _process_CRN(
            S=S, V=V, X=X, fixed_K=fixed_K,
            find_example_nondim=True,
            verbose=False,
            basis_type=basis_type,
            dimensionally_consistent_sets=dimensional_sets,
        )

    # Choose the first (optimal / example) family
    fam = res["families"][0] if res.get("families") else None
    if fam is None or fam.get("K_family") is None:
        raise ValueError("CRNNondim did not return any non-dimensionalisation families.")

    # Extract per-species scales and time scale from the chosen family
    K_species = fam["K_family"].get("K_species")
    if K_species is None:
        raise ValueError("Chosen CRNNondim family does not contain K_species.")
    if isinstance(K_species, sp.MatrixBase):
        K_species_list = [sp.sympify(K_species[i]) for i in range(K_species.rows)]
    else:
        K_species_list = [sp.sympify(v) for v in list(K_species)]
    if len(K_species_list) != len(species):
        raise ValueError("Length mismatch between species list and K_species in selected family.")
    K_map = {name: expr for name, expr in zip(species, K_species_list)}

    kT_expr = sp.sympify(fam["K_family"].get("K_T", sp.Symbol("K_T", positive=True)))

    # Compute nd system with these scalings
    nd = nondimensionalise_system(sys, k_T=kT_expr, species_scalings=K_map)

    # Use nu from CRNNondim to define the alpha factors
    Nu = res.get("nu", None)

    # Extract rate-constant coefficient per reaction as before
    params_set = set(sys["params"])
    coeffs = []
    for expr in sys["V"]:
        c, _ = expr.as_coeff_mul(*sys["x_syms"])
        coeff_term = c
        coeffs.append(coeff_term)

    # If Nu missing, fall back to the structural extractor
    if Nu is None:
        Nu, _ = extract_V_structure(sys)
        Nu = Nu.T  # ensure species×reactions

    alpha = []
    n = len(species)
    m = len(sys["V"])
    for j in range(m):
        prodK = sp.Integer(1)
        for i in range(n):
            exp = int(Nu[i, j]) if hasattr(Nu, "__getitem__") else int(Nu[i][j])
            if exp != 0:
                prodK *= K_map[species[i]] ** exp
        alpha.append(sp.simplify(kT_expr * coeffs[j] * prodK))

    normalised_block = fam.get("normalised_block_index", None)
    opt = {
        "K_map": K_map,
        "kT": kT_expr,
        "alpha": alpha,
        "normalised_idx": ([normalised_block] if normalised_block is not None else []),
    }
    return {"opt": opt, "nd": nd, "crnnondim_result": res}