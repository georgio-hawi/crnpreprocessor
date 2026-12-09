from dataclasses import dataclass
from operator import index
from typing import Iterable, List, Dict, Optional, Sequence, Tuple, Set, Union

import numpy as np
import sympy as sp


@dataclass
class ReductionResult:
    """Container for the results of conservation-law based CRN reduction.

    The reduction eliminates a subset of state variables using linear conservation
    laws of the form L x = c and produces substitution expressions for the
    eliminated variables. When the original reaction vector and/or stoichiometry
    are provided, the reduced right-hand side can also be constructed.

    Attributes
    ----------
    kept_indices : list of int
        Sorted indices of variables kept in the reduced system.
    eliminated_indices : list of int
        Sorted indices of variables eliminated using conservation laws.
    kept_symbols : list of sympy.Symbol
        Symbols corresponding to kept_indices.
    eliminated_symbols : list of sympy.Symbol
        Symbols corresponding to eliminated_indices.
    invariants_constants : list of sympy.Expr
        Conserved-quantity constants c in L x = c.
    xE_exprs : list of sympy.Expr
        Expressions for eliminated variables in terms of kept variables and
        invariants.
    substitution_map : dict of sympy.Symbol to sympy.Expr
        Mapping from each eliminated variable symbol to its expression.
    reduced_rhs : list of sympy.Expr or None
        Reduced right-hand side expressions for the kept variables, if constructed.
    L_E : sympy.Matrix
        Square submatrix of L corresponding to eliminated variables.
    L_K : sympy.Matrix
        Submatrix of L corresponding to kept variables.
    det_LE : sympy.Expr or None
        Determinant of L_E (exact, possibly symbolic).
    is_unimodular : bool
        True if det(L_E) is exactly ±1.
    cond_LE : float or None
        Numeric 2-norm condition number of L_E when evaluable.

    Other Attributes
    ----------------
    L_block : sympy.Matrix, optional
        Block matrix [L_E | L_K] in elimination/kept column order.
    L_full : sympy.Matrix, optional
        Conservation matrix with columns restored to original variable order.
    conservation_laws_lhs, conservation_laws_rhs : list of sympy.Expr, optional
        Left- and right-hand sides for formatted conservation equations.
    S_reduced : sympy.Matrix, optional
        Stoichiometry restricted to kept variables (if constructed).
    V_sub_full, V_sub_reduced : sympy.Matrix, optional
        Reaction vectors after substitution (full and reduced views).
    num_eliminated : int, optional
        Number of eliminated variables.
    num_substitutions : int, optional
        Count of eliminated-symbol occurrences in V (used by heuristics).
    v_L1_final, subst_L1_final : float, optional
        Structural L1 metrics for substituted V and substitution expressions.
    """
    kept_indices: List[int]
    eliminated_indices: List[int]
    kept_symbols: List[sp.Symbol]
    eliminated_symbols: List[sp.Symbol]
    invariants_constants: List[sp.Expr]
    xE_exprs: List[sp.Expr]
    substitution_map: Dict[sp.Symbol, sp.Expr]
    reduced_rhs: Optional[List[sp.Expr]]
    L_E: sp.Matrix
    L_K: sp.Matrix
    det_LE: Optional[Union[sp.Integer, sp.Expr]]
    is_unimodular: bool
    cond_LE: Optional[float]
    L_block: Optional[sp.Matrix] = None        # [L_E | L_K]
    L_full: Optional[sp.Matrix] = None         # columns in original x order
    conservation_laws_lhs: Optional[List[sp.Expr]] = None
    conservation_laws_rhs: Optional[List[sp.Expr]] = None
    S_reduced: Optional[sp.Matrix] = None
    V_sub_full: Optional[sp.Matrix] = None
    V_sub_reduced: Optional[sp.Matrix] = None  # currently same as V_sub_full
    num_eliminated: Optional[int] = None
    num_substitutions: Optional[int] = None
    v_L1_final: Optional[float] = None
    subst_L1_final: Optional[float] = None

# ---------------------------------------------------------------------------
# Helpers: monomial analysis, ranks, etc.
# ---------------------------------------------------------------------------

def _normalise_keep_indices(keep: Optional[Iterable[int]], n: int) -> List[int]:
    """Normalise a list of indices that must be kept.

    Parameters
    ----------
    keep : iterable of int or None
        Indices requested to be kept (not eliminated). If None, no indices are
        forced.
    n : int
        Total number of variables (valid indices are 0 to n-1).

    Returns
    -------
    list of int
        Sorted, de-duplicated indices.

    Raises
    ------
    IndexError
        If any requested index is outside [0, n).
    """
    if keep is None:
        return []
    keep_set: Set[int] = set()
    for idx in keep:
        idx = index(idx)
        if idx < 0 or idx >= n:
            raise IndexError(f"keep index {idx} is out of range [0, {n})")
        keep_set.add(int(idx))
    return sorted(keep_set)


def analyse_v_monomials(
    v_expressions: Sequence[sp.Expr],
    x_symbols: Sequence[sp.Symbol],
) -> Tuple[np.ndarray, np.ndarray]:
    """Analyse monomial usage in a reaction-rate vector.

    Parameters
    ----------
    v_expressions : sequence of sympy.Expr
        Entries of the reaction-rate vector V(x).
    x_symbols : sequence of sympy.Symbol
        State symbols used as monomial variables.

    Returns
    -------
    counts : numpy.ndarray
        Integer array where counts[i] is the number of monomials across all
        V entries in which x_symbols[i] appears with positive exponent.
    max_degrees : numpy.ndarray
        Integer array where max_degrees[i] is the maximum exponent of
        x_symbols[i] across all monomials in V.
    """
    n = len(x_symbols)
    counts = np.zeros(n, dtype=int)
    max_degrees = np.zeros(n, dtype=int)
    if not v_expressions:
        return counts, max_degrees

    for v in v_expressions:
        if v == 0:
            continue
        poly = sp.Poly(v, *x_symbols)
        monoms = poly.monoms()
        for exps in monoms:
            for j, exp in enumerate(exps):
                if exp > 0:
                    counts[j] += 1
                    if exp > max_degrees[j]:
                        max_degrees[j] = exp
    return counts, max_degrees


def _count_substitution_occurrences_in_v(
    v_expressions: Sequence[sp.Expr],
    eliminated_syms: Sequence[sp.Symbol],
) -> int:
    """Count occurrences of eliminated symbols in the reaction-rate vector.

    Parameters
    ----------
    v_expressions : sequence of sympy.Expr
        Reaction-rate expressions. For best results, these should be expanded so
        that additive terms are explicit.
    eliminated_syms : sequence of sympy.Symbol
        Symbols that would be substituted/eliminated.

    Returns
    -------
    int
        Total count of eliminated symbols appearing across additive terms of
        v_expressions.
    """
    elim_set = set(eliminated_syms)
    total = 0
    
    for v in v_expressions:
        if v.is_Add:
            terms = v.args
        else:
            terms = (v,)
            
        for term in terms:
            present = term.free_symbols.intersection(elim_set)
            total += len(present)
            
    return int(total)

def _compute_state_window_ranges(
    rhs_expressions: Sequence[sp.Expr],
    x_symbols: Sequence[sp.Symbol],
    param_values: Dict[sp.Symbol, float],
    initial_conditions: Dict[sp.Symbol, sp.Expr],
    t_span: Tuple[float, float],
    t_window: Tuple[float, float],
    solver_opts: Optional[Dict[str, object]] = None,
) -> Optional[Dict[int, Dict[str, float]]]:
    """Return per-state extrema sampled at solver nodes on the requested window."""
    try:
        import numpy as np
        from scipy.integrate import solve_ivp
    except Exception:
        return None

    x0 = []
    for xs in x_symbols:
        if xs not in initial_conditions:
            return None
        try:
            x0.append(float(sp.N(sp.sympify(initial_conditions[xs]).subs(param_values))))
        except Exception:
            return None
    x0 = np.array(x0, dtype=float)

    try:
        rhs_sub = [sp.simplify(expr.subs(param_values)) for expr in rhs_expressions]
        f = sp.lambdify([sp.Symbol("t")] + list(x_symbols), rhs_sub, modules="numpy")
    except Exception:
        return None

    def ode(t, y):
        return np.array(f(t, *list(y)), dtype=float)

    t0, tf = t_span
    tmin, tmax = t_window
    if tf is None or tmax is None:
        return None
    try:
        t0 = float(t0)
        tf = float(tf)
        tmin = float(tmin)
        tmax = float(tmax)
    except Exception:
        return None
    if tmax < t0:
        return None

    t_start = max(t0, tmin)
    t_end = min(tf, tmax)
    if t_end < t_start:
        return None

    opts = dict(rtol=1e-8, atol=1e-10)
    if solver_opts:
        for k in ("rtol", "atol", "method", "max_step", "first_step"):
            if k in solver_opts:
                opts[k] = solver_opts[k]

    try:
        if t_start > t0:
            sol_burn = solve_ivp(ode, (t0, t_start), x0, **opts)
            if sol_burn.status != 0 or sol_burn.y is None:
                return None
            y_start = sol_burn.y[:, -1]
        else:
            y_start = x0

        if t_end == t_start:
            Y = y_start.reshape((-1, 1))
        else:
            sol = solve_ivp(ode, (t_start, t_end), y_start, **opts)
            if sol.status != 0 or sol.y is None:
                return None
            Y = sol.y
    except Exception:
        return None
    metrics: Dict[int, Dict[str, float]] = {}
    for i in range(Y.shape[0]):
        yi = Y[i, :]
        if yi.size == 0 or not np.all(np.isfinite(yi)):
            return None
        mn = float(np.min(yi))
        mx = float(np.max(yi))
        metrics[i] = {"min_value": mn, "max_value": mx}

    return metrics if metrics else None


def _compute_state_log_deviation_metrics(
    rhs_expressions: Sequence[sp.Expr],
    x_symbols: Sequence[sp.Symbol],
    param_values: Dict[sp.Symbol, float],
    initial_conditions: Dict[sp.Symbol, sp.Expr],
    t_span: Tuple[float, float],
    t_window: Tuple[float, float],
    solver_opts: Optional[Dict[str, object]] = None,
) -> Optional[Dict[int, float]]:
    """Compute sampled log-deviations, requiring strictly positive concentrations."""
    ranges = _compute_state_window_ranges(
        rhs_expressions=rhs_expressions,
        x_symbols=x_symbols,
        param_values=param_values,
        initial_conditions=initial_conditions,
        t_span=t_span,
        t_window=t_window,
        solver_opts=solver_opts,
    )
    if not ranges:
        return None

    metrics: Dict[int, float] = {}
    for i, info in ranges.items():
        try:
            minimum = float(info["min_value"])
            maximum = float(info["max_value"])
            if minimum <= 0.0 or maximum <= 0.0:
                return None
            metrics[i] = float(max(abs(np.log(minimum)), abs(np.log(maximum))))
        except Exception:
            return None
    return metrics if metrics else None


def _compute_state_maximum_metrics(
    rhs_expressions: Sequence[sp.Expr],
    x_symbols: Sequence[sp.Symbol],
    param_values: Dict[sp.Symbol, float],
    initial_conditions: Dict[sp.Symbol, sp.Expr],
    t_span: Tuple[float, float],
    t_window: Tuple[float, float],
    solver_opts: Optional[Dict[str, object]] = None,
) -> Optional[Dict[int, Dict[str, float]]]:
    """Compute per-state min/max values on the nondimensional trajectory window."""
    return _compute_state_window_ranges(
        rhs_expressions=rhs_expressions,
        x_symbols=x_symbols,
        param_values=param_values,
        initial_conditions=initial_conditions,
        t_span=t_span,
        t_window=t_window,
        solver_opts=solver_opts,
    )


def _select_elimination_columns_rank_only(
    L: sp.Matrix,
    keep_indices: Optional[Sequence[int]] = None,
    state_log_metrics: Optional[Dict[int, float]] = None,
    nondim_metric: str = "deviation",
    state_maximum_metrics: Optional[Dict[int, Dict[str, float]]] = None,
) -> List[int]:
    """Select elimination columns by a ranking heuristic.

    For "Magnitude" reduction, we rank candidate state indices by a metric
    (typically derived from trajectory log-deviations) and then choose a set
    of columns that yields an invertible elimination submatrix.

    Parameters
    ----------
    L : sympy.Matrix
        Conservation-law matrix with rows representing conserved quantities.
    keep_indices : sequence of int, optional
        Indices of states that must be kept (not eliminated).
    state_log_metrics : dict, optional
        Mapping index -> ranking metric. Higher means more suitable for elimination.

    Returns
    -------
    list of int
        Chosen elimination indices.
    """
    n_states = int(L.shape[1])
    keep_set = set(int(k) for k in (keep_indices or []))

    candidates = [i for i in range(n_states) if i not in keep_set]

    if nondim_metric == "maximum" and state_maximum_metrics:
        above_one = [i for i in candidates if float(state_maximum_metrics.get(i, {}).get("max_value", -1.0)) >= 1.0]
        below_one = [i for i in candidates if i not in above_one]
        above_one.sort(key=lambda i: (float(state_maximum_metrics.get(i, {}).get("max_value", -1.0)), i), reverse=True)
        below_one.sort(key=lambda i: (float(state_maximum_metrics.get(i, {}).get("min_value", float("inf"))), i))
        candidates = above_one + below_one
    elif state_log_metrics:
        candidates.sort(key=lambda i: float(state_log_metrics.get(i, -1.0)), reverse=True)

    # Choose independent columns in priority order.
    r = int(L.shape[0])
    E = _greedy_independent_columns_symbolic(L, candidates, r)
    return E if E is not None else []

def _greedy_independent_columns_symbolic(
    L: sp.Matrix,
    candidate_order: Sequence[int],
    r: int,
) -> Optional[List[int]]:
    """Select a set of linearly independent columns using symbolic RREF.

    Parameters
    ----------
    L : sympy.Matrix
        Conservation matrix whose columns correspond to state variables.
    candidate_order : sequence of int
        Column indices to consider, in priority order.
    r : int
        Number of columns to select.

    Returns
    -------
    list of int or None
        Sorted list of selected column indices of length r if a full-rank set can
        be formed; otherwise None.
    """
    # 1. Construct the list of column indices to test in order
    priority_list = list(candidate_order)

    # 2. Extract these columns to form a test matrix M
    M = L[:, priority_list]

    # 3. Compute RREF. The pivot indices (in M) tell us which columns
    #    form the linearly independent basis.
    #    rref() returns (reduced_matrix, pivot_tuple)
    _, pivots = M.rref()

    # 4. If we found fewer than r pivots, we cannot form a basis of size r
    #    (This implies the rank of the available columns is < r)
    if len(pivots) < r:
        return None

    # 5. Map pivot indices back to original column indices
    #    We only take the first r pivots if there are more (though there shouldn't be if L has rank r)
    selected_indices = [priority_list[p] for p in pivots[:r]]

    return sorted(selected_indices)

def canonicalise_substitution_expr(expr: sp.Expr) -> sp.Expr:
    """Canonicalise a substitution expression for readability.

    The transformation is a light-weight pretty-printing step used before emitting
    LaTeX/code. It expands the expression, then (when the expression is a sum)
    attempts to factor out a common non-numeric multiplicative factor from all
    non-constant terms.

    Parameters
    ----------
    expr : sympy.Expr
        Expression to canonicalise.

    Returns
    -------
    sympy.Expr
        Canonicalised expression.
    """
    expr = sp.expand(expr)

    # Only interesting if this is a sum of terms
    if not expr.is_Add:
        return expr

    terms = list(expr.args)
    nonconst_terms = [t for t in terms if not t.is_Number]
    const_terms = [t for t in terms if t.is_Number]

    # Need at least two non-constant terms to make factoring worthwhile
    if len(nonconst_terms) < 2:
        return expr

    # Find intersection of multiplicative factors across all non-constant terms
    common_factors = None
    for t in nonconst_terms:
        coeff, factors = t.as_coeff_mul()
        fset = set(factors)  # e.g. {g34, g35, x20, g31**-1}
        if common_factors is None:
            common_factors = fset
        else:
            common_factors &= fset
        if not common_factors:
            break

    # Nothing non-trivial in common
    if not common_factors:
        return expr

    # Build the common factor as a product; sort for determinism
    common_factor = sp.Mul(*sorted(common_factors, key=lambda s: str(s)))

    # Rewrite: factor * (const/factor + sum(nonconst_i/factor))
    nonconst_inside = [t / common_factor for t in nonconst_terms]
    const_sum = sum(const_terms) if const_terms else 0

    inner_terms = []
    if const_sum != 0:
        inner_terms.append(const_sum / common_factor)
    inner_terms.extend(nonconst_inside)

    return common_factor * sum(inner_terms)

# ---------------------------------------------------------------------------
# Solve L_E x_E + L_K x_K = c symbolically
# ---------------------------------------------------------------------------

def _build_symbolic_solution(
    L: sp.Matrix,
    elim_indices: Sequence[int],
    x_symbols: Sequence[sp.Symbol],
    invariants: Optional[Sequence[sp.Expr]] = None,
    compute_det: bool = True
):
    """Solve the conservation-law system for eliminated variables.

    Given a conservation matrix L and an elimination index set defining the
    square submatrix L_E, this function symbolically solves

    L_E x_E + L_K x_K = c

    for x_E and builds a substitution map.

    Parameters
    ----------
    L : sympy.Matrix
        Conservation matrix of shape (r, n).
    elim_indices : sequence of int
        Indices of variables to eliminate (must have length r).
    x_symbols : sequence of sympy.Symbol
        State symbols (length n).
    invariants : sequence of sympy.Expr, optional
        Right-hand side constants c (length r). If omitted, new symbols
        C_1, ..., C_r are created.
    compute_det : boolean
        Whether to compute the determinant of L_E.
    
    Returns
    -------
    tuple
        (kept_indices, elim_indices, kept_syms, elim_syms, c_list, xE_exprs,
        subst_map, L_E, L_K, det_LE, is_unimodular).

    Raises
    ------
    ValueError
        If dimensions are inconsistent or elim_indices does not have length
        r.
    """
    if not isinstance(L, sp.MatrixBase):
        L_sp = sp.Matrix(L)
    else:
        L_sp = L
    r, n = L_sp.shape

    elim_indices = sorted(int(i) for i in elim_indices)
    elim_set = set(elim_indices)
    kept_indices = sorted(j for j in range(n) if j not in elim_set)

    if len(elim_indices) != r:
        raise ValueError(f"elim_indices must have length r={r}, got {len(elim_indices)}")
    if len(x_symbols) != n:
        raise ValueError(
            f"Number of state symbols {len(x_symbols)} must equal number of columns {n} in L."
        )

    if invariants is None:
        c_list: List[sp.Expr] = [sp.Symbol(f"C_{i+1}") for i in range(r)]
    else:
        if len(invariants) != r:
            raise ValueError(
                f"Number of invariants {len(invariants)} must equal number of rows {r} in L."
            )
        c_list = list(invariants)

    # Trivial case: no invariants => no elimination.
    if r == 0:
        kept_syms = [x_symbols[i] for i in kept_indices]
        elim_syms: List[sp.Symbol] = []
        xE_exprs: List[sp.Expr] = []
        subst_map: Dict[sp.Symbol, sp.Expr] = {}
        L_E = sp.Matrix.zeros(0, 0)
        L_K = sp.Matrix.zeros(0, n)
        det_LE = sp.Integer(1)
        is_unimodular = True
        return (
            kept_indices,
            elim_indices,
            kept_syms,
            elim_syms,
            c_list,
            xE_exprs,
            subst_map,
            L_E,
            L_K,
            det_LE,
            is_unimodular,
        )

    L_E = L_sp[:, elim_indices]
    L_K = L_sp[:, kept_indices]
    c_vec = sp.Matrix(c_list)
    xE_syms = [x_symbols[i] for i in elim_indices]
    xK_syms = [x_symbols[i] for i in kept_indices]

    rhs = c_vec - L_K * sp.Matrix(len(xK_syms), 1, xK_syms)
    # Symbolic linear solve
    xE_vec = L_E.LUsolve(rhs)

    det_LE = None
    is_unimodular = False
    # Compute determinant if compute_det is True.   
    if compute_det:
        # Compute determinant. If L contains symbols, this will be an expression.
        det_val = L_E.det()
        
        # Preserve the exact determinant; Integer would truncate rationals.
        det_LE = det_val

        # Check for unimodularity.
        try:
            is_unimodular = bool(det_LE == 1 or det_LE == -1)
        except TypeError:
            is_unimodular = False

    xE_exprs = [canonicalise_substitution_expr(expr) for expr in xE_vec]
    subst_map: Dict[sp.Symbol, sp.Expr] = {
        sym: expr for sym, expr in zip(xE_syms, xE_exprs)
    }
    return (
        kept_indices,
        elim_indices,
        xK_syms,
        xE_syms,
        c_list,
        xE_exprs,
        subst_map,
        L_E,
        L_K,
        det_LE,
        is_unimodular,
    )


# ---------------------------------------------------------------------------
# Metrics: Substitutions and Structural L1 Norms
# ---------------------------------------------------------------------------
def _get_linear_term_counts(
    subst_map: Dict[sp.Symbol, sp.Expr],
    x_symbols: Sequence[sp.Symbol],
) -> Dict[sp.Symbol, int]:
    """Compute additive term counts for linear substitution expressions.

    This utility assigns an L1-like term count to each state symbol:
    - kept variables count as 1;
    - eliminated variables count as the number of additive terms in their (linear)
      substitution expression after coefficient grouping.

    Parameters
    ----------
    subst_map : dict of sympy.Symbol to sympy.Expr
        Substitution expressions for eliminated variables.
    x_symbols : sequence of sympy.Symbol
        Full list of state symbols (kept + eliminated).

    Returns
    -------
    dict of sympy.Symbol to int
        Mapping from each state symbol to its term count.
    """
    counts = {}
    
    for s in x_symbols:
        # Case 1: Kept variable
        if s not in subst_map:
            counts[s] = 1
            continue
            
        # Collect affine coefficients before testing support; apparent state
        # dependencies and the constant coefficient may cancel identically.
        coefficients = sp.Poly(subst_map[s], *x_symbols).coeffs()
        counts[s] = sum(sp.cancel(coefficient) != 0 for coefficient in coefficients)

    return counts


def _l1_norm_substitution_expressions(
    term_counts: Dict[sp.Symbol, int],
    eliminated_symbols: Sequence[sp.Symbol],
) -> float:
    """Compute the structural L1 norm of substitution expressions.

    Parameters
    ----------
    term_counts : dict of sympy.Symbol to int
        Term counts computed by _get_linear_term_counts.
    eliminated_symbols : sequence of sympy.Symbol
        Eliminated variables whose substitution expressions contribute to the norm.

    Returns
    -------
    float
        Sum of term counts over the eliminated variables.
    """
    total = 0.0
    for s in eliminated_symbols:
        total += float(term_counts.get(s, 1))
    return total


def _l1_norm_reaction_vector_structural(
    v_expressions: Sequence[sp.Expr],
    term_counts: Dict[sp.Symbol, int],
) -> float:
    """Compute a structural L1 metric for V after substitution.

    The metric treats each monomial multiplicatively: the contribution of a monomial
    is the product of term counts of the variables appearing in that monomial. The
    overall metric sums these contributions over all monomials in all entries of
    V.

    Parameters
    ----------
    v_expressions : sequence of sympy.Expr
        Reaction-rate expressions (ideally expanded).
    term_counts : dict of sympy.Symbol to int
        Term counts for state variables.

    Returns
    -------
    float
        Structural L1 metric for the substituted reaction-rate vector.
    """
    total = 0.0
    for v in v_expressions:
        if v == 0:
            continue
        
        # Group coefficients by state monomial
        states = list(term_counts)
        terms = [sp.Mul(*(s**e for s, e in zip(states, exps)))
                 for exps in sp.Poly(v, *states).monoms()] if states else (sp.Integer(1),)
            
        for term in terms:
            # Calculate product of term counts for this monomial
            # Exponents are treated as 1 (free_symbols returns unique symbols)
            term_norm = 1.0
            
            # If term is a number, free_symbols is empty, norm is 1
            for s in term.free_symbols:
                # If s is a parameter (not in x_symbols), term_count is not in dict.
                # Parameters count as 1 in the product rule.
                term_norm *= term_counts.get(s, 1)
            
            total += term_norm
            
    return float(total)


def _condition_number_matrix(
    L_E: sp.Matrix,
    param_values: Optional[Dict[sp.Symbol, float]] = None,
) -> float:
    """Compute the numeric 2-norm condition number of a matrix when possible.

    Parameters
    ----------
    L_E : sympy.Matrix
        Square matrix to evaluate.
    param_values : dict of sympy.Symbol to float, optional
        Numeric substitutions applied before evaluation.

    Returns
    -------
    float
        numpy.linalg.cond of the substituted matrix. Returns inf when the
        matrix cannot be evaluated numerically (e.g., symbols remain).
    """
    M = L_E
    if param_values:
        M = M.subs(param_values)
    # If there are still free symbols, we cannot compute a numeric condition number.
    if M.free_symbols:
        return float('inf')

    # Convert to numeric
    try:
        M_eval = M.applyfunc(lambda z: float(sp.N(z)))
        M_np = np.array(M_eval.tolist(), dtype=float)
        return float(np.linalg.cond(M_np))
    except Exception:
        return float("inf")


# ---------------------------------------------------------------------------
# Compute L from S (left nullspace): L S = 0
# ---------------------------------------------------------------------------

def compute_conservation_laws_from_S(
    S: Union[sp.Matrix, Sequence[Sequence[sp.Expr]]],
    x_symbols: Sequence[sp.Symbol],
    param_values: Optional[Dict[sp.Symbol, float]] = None,
) -> sp.Matrix:
    """Compute a conservation-law matrix from a stoichiometric matrix.

    A conservation matrix L satisfies L * S = 0 and encodes linear
    invariants L x = c for the mass-action system dx/dt = S V(x).

    Parameters
    ----------
    S : sympy.Matrix or array-like
        Stoichiometric matrix of shape (n, m).
    x_symbols : sequence of sympy.Symbol
        State symbols (length n). Used for validation only.
    param_values : dict of sympy.Symbol to float, optional
        Numeric substitutions applied when simplifying the nullspace basis.

    Returns
    -------
    sympy.Matrix
        Conservation matrix L of shape (r, n), where r is the dimension
        of the left nullspace.
    """
    if not isinstance(S, sp.MatrixBase):
        S_sp = sp.Matrix(S)
    else:
        S_sp = S

    n, m = S_sp.shape
    if len(x_symbols) != n:
        raise ValueError(
            f"S has {n} rows but {len(x_symbols)} state symbols were provided."
        )

    S_eval = S_sp
    if param_values:
        S_eval = S_eval.subs(param_values)

    # left nullspace: l^T S = 0  <=>  S^T l = 0
    null_basis = S_eval.T.nullspace()
    if not null_basis:
        return sp.Matrix.zeros(0, n)

    processed_rows = []
    for v in null_basis:
        v_vec = sp.Matrix(v)

        # sign heuristic: prefer more positive than negative entries
        # Check symbolic entries via assumptions if possible, otherwise skip.
        
        pos = 0
        neg = 0
        for a in v_vec:
            if a.is_number and a.is_real:
                if a > 0: pos += 1
                elif a < 0: neg += 1
            # If symbolic, we don't guess.

        if neg > pos:
            v_vec = -v_vec

        # Clear denominators without approximate recognition of exact coefficients.
        v_rat = list(v_vec)
        denoms = [sp.denom(a) for a in v_rat]
        int_denoms = [int(d) for d in denoms if isinstance(d, sp.Integer)]

        if int_denoms:
            try:
                lcm_den = int(sp.ilcm(*int_denoms))
            except Exception:
                lcm_den = 1
        else:
            lcm_den = 1

        v_scaled = [sp.simplify(a * lcm_den) for a in v_rat]
        processed_rows.append(sp.Matrix([v_scaled]))

    if not processed_rows:
        return sp.Matrix.zeros(0, n)

    L_rows = [row.reshape(1, n) for row in processed_rows]
    L = sp.Matrix.vstack(*L_rows)
    if not S_eval.has(sp.Float) and any(sp.simplify(value) != 0 for value in L * S_eval):
        raise ValueError("Conservation-law normalization did not preserve L * S = 0.")
    return L


# ---------------------------------------------------------------------------
# Variable elimination selection (V-based) + conditioning
# ---------------------------------------------------------------------------

def _select_elimination_columns_v_based(
    L: sp.Matrix,
    x_symbols: Sequence[sp.Symbol],
    v_expressions: Sequence[sp.Expr],
    invariants: Sequence[sp.Expr],
    keep_indices: Optional[Iterable[int]] = None,
    param_values: Optional[Dict[sp.Symbol, float]] = None,
    rank_tol: float = 1e-9,
):
    """Select elimination variables using heuristics based on V(x).

    This routine ranks candidate eliminated variables to reduce downstream algebraic
    complexity. It combines:
    - user-specified keep indices (never eliminated),
    - monomial-structure statistics for V,
    - an estimate of how many substitutions will be applied,
    - and (optionally) numeric conditioning of the chosen L_E submatrix.

    Parameters
    ----------
    L : sympy.Matrix
        Conservation matrix of shape (r, n).
    x_symbols : sequence of sympy.Symbol
        State symbols.
    v_expressions : sequence of sympy.Expr
        Reaction-rate expressions.
    invariants : sequence of sympy.Expr
        Conservation constants c (length r).
    keep_indices : iterable of int, optional
        Variable indices that must be kept.
    param_values : dict of sympy.Symbol to float, optional
        Numeric substitutions used for conditioning only.
    rank_tol : float, optional
        Retained for API compatibility; rank checks are exact and ignore this value.

    Returns
    -------
    tuple
        (elim_indices, selection_metadata), including candidate and selected scores.
    """
    if not isinstance(L, sp.MatrixBase):
        L_sp = sp.Matrix(L)
    else:
        L_sp = L
    r, n = L_sp.shape

    if len(x_symbols) != n:
        raise ValueError(f"Expected {n} state symbols, got {len(x_symbols)}.")
    
    # Pre-expand V expressions once
    v_expanded = [sp.expand(v) for v in v_expressions]
    
    # monomial analysis of V(X) only - used for sorting greedy candidates
    counts, degrees = analyse_v_monomials(v_expanded, x_symbols)

    if r == 0:
        selection_metadata = {
            "candidates": {},
            "selected_key": (),
            "monomial_counts": counts,
            "max_degrees": degrees,
        }
        return [], selection_metadata

    keep_list = _normalise_keep_indices(keep_indices, n)
    keep_set = set(keep_list)
    cand_indices = [j for j in range(n) if j not in keep_set]
    if len(cand_indices) < r:
        raise ValueError(
            f"Not enough non-kept variables to eliminate: need at least r={r}, "
            f"but only {len(cand_indices)} available."
        )

    # Keep parameter substitution exact for conditioning.
    L_eval = L_sp
    exact_param_values = None
    if param_values:
        exact_param_values = {
            key: sp.Rational(str(value))
            if isinstance(value, (float, np.floating, sp.Float)) else value
            for key, value in param_values.items()
        }

    rank_L = L_eval.rank()
    if rank_L < r:
        raise ValueError(
            f"Row rank(L) = {rank_L} < r={r}. Conservation laws must be independent."
        )

    # Candidate variable order (ascending cost in V)
    # Precompute single-variable substitution counts for speed
    single_var_sub_counts: Dict[int, int] = {j: int(counts[j]) for j in cand_indices}

    cand_sorted = sorted(cand_indices, key=lambda j: (int(single_var_sub_counts[j]), int(counts[j]), int(degrees[j]), j))

    E_candidates: Dict[Tuple[int, ...], Dict[str, object]] = {}

    def register_E(E: List[int]):
        """Register an elimination-index set and compute its substitution metric.

        Parameters
        ----------
        E : list of int
            Candidate elimination indices.

        Returns
        -------
        None
            Updates the surrounding E_candidates mapping in-place.
        """
        key = tuple(sorted(E))
        if key in E_candidates:
            return
                
        # 1. Metric: Number of substitutions
        num_subs = sum(single_var_sub_counts[j] for j in E)
        
        E_candidates[key] = {
            "E": sorted(E),
            "num_substitutions": num_subs,
            "subst_L1": None,
            "v_L1": None,
            "cond": None,
        }

    # -------------------------------------------------------------------
    # Greedy selection supplies the minimum primary cost. Enumerate all
    # independent subsets attaining it, pruning by sorted-cost lower bounds.
    # The number of tied minimum-cost bases can still be exponential.
    # -------------------------------------------------------------------

    # 1) Quick optimal bound by matroid-greedy (minimum-weight basis)
    greedy_set = _greedy_independent_columns_symbolic(L_eval, cand_sorted, r)
    if greedy_set is None:
        raise ValueError("Failed to select any valid elimination set respecting independence (restricted rank).")
    best_sum = sum(int(single_var_sub_counts[j]) for j in greedy_set)

    # 2) Backtracking to enumerate all independent subsets of size r whose
    #    total substitution count equals best_sum.
    costs = [int(single_var_sub_counts[j]) for j in cand_sorted]
    m = len(cand_sorted)

    # prefix-min helper: sum of the next k costs starting at index i
    def min_extra_cost(i: int, need: int) -> int:
        """Compute a lower bound on additional cost for DFS pruning.

        Parameters
        ----------
        i : int
            Current position in the candidate list.
        need : int
            Number of additional indices still required.

        Returns
        -------
        int
            Minimal achievable additional cost from position i (or a large
            sentinel if impossible).
        """
        if need <= 0:
            return 0
        if i + need > m:
            return 10**9  # impossible large sentinel
        # because cand_sorted is sorted by cost, the cheapest 'need' from i are the next 'need'
        return sum(costs[i:i+need])

    minimal_sets: List[Tuple[int, ...]] = []
    indep_cache: Dict[Tuple[int, ...], bool] = {}

    def independent(cols: List[int]) -> bool:
        """Check column independence for a candidate elimination set.

        Parameters
        ----------
        cols : list of int
            Candidate column indices.

        Returns
        -------
        bool
            True if the selected columns have full rank in the evaluated conservation
            matrix.
        """
        key = tuple(cols)
        v = indep_cache.get(key)
        if v is not None:
            return v
        ok = int(L_eval[:, cols].rank()) == len(cols)
        indep_cache[key] = ok
        return ok

    # DFS with pruning by cost bound and independence
    def dfs(i: int, chosen: List[int], cost_so_far: int):
        """Depth-first search over candidate elimination sets.

        Parameters
        ----------
        i : int
            Current position in the ordered candidate list.
        chosen : list of int
            Indices chosen so far.
        cost_so_far : int
            Accumulated cost metric for the chosen set.

        Returns
        -------
        None
            Appends qualifying minimal-cost sets to the surrounding minimal_sets list.
        """
        s = len(chosen)
        need = r - s
        if need == 0:
            # Check independence and exact cost (cost bound should guarantee it already)
            if independent(chosen) and cost_so_far == best_sum:
                minimal_sets.append(tuple(sorted(chosen)))
            return
        # Not enough items left
        if m - i < need:
            return
        # Lower bound on achievable final cost
        lb = cost_so_far + min_extra_cost(i, need)
        if lb > best_sum:
            return

        # Branch: include cand_sorted[i]
        j_idx = cand_sorted[i]
        # Quick independence pre-check: only proceed if adding j_idx keeps independence
        if independent(chosen + [j_idx]):
            dfs(i + 1, chosen + [j_idx], cost_so_far + costs[i])

        # Branch: skip cand_sorted[i]
        dfs(i + 1, chosen, cost_so_far)

    dfs(0, [], 0)

    if not minimal_sets:
        raise ValueError("Failed to select any valid elimination set respecting independence (minimal-sum).")

    for key in minimal_sets:
        register_E(list(key))

    # -----------------------------------------------------------------------
    # Filter 1: Minimise number of substitutions
    # -----------------------------------------------------------------------
    min_subs = min(info["num_substitutions"] for info in E_candidates.values())
    filtered1 = {k: info for k, info in E_candidates.items() if info["num_substitutions"] == min_subs}

    # -----------------------------------------------------------------------
    # Compute Expensive Metrics for Survivors
    # -----------------------------------------------------------------------
    for key, info in filtered1.items():
        E = info["E"]
        res = _build_symbolic_solution(L_sp, E, x_symbols, invariants=invariants, compute_det=False)
        subst_map = res[6]
        elim_syms = res[3]
        
        # 1. Calculate term counts for all variables (grouping coefficients)
        term_counts = _get_linear_term_counts(subst_map, x_symbols)
        
        # 2. Metric: V L1 (Structural Product of term counts)
        v_L1 = _l1_norm_reaction_vector_structural(v_expressions, term_counts)
        
        # 3. Metric: Subst L1 (Sum of term counts of eliminated variables)
        subst_L1 = _l1_norm_substitution_expressions(term_counts, elim_syms)
        
        # 4. Metric: Condition Number
        cond = _condition_number_matrix(L_sp[:, E], param_values=exact_param_values)
        
        info["v_L1"] = v_L1
        info["subst_L1"] = subst_L1
        info["cond"] = cond

    # -----------------------------------------------------------------------
    # Filter 2: Minimise the support-product proxy for the substituted V
    # -----------------------------------------------------------------------
    min_v_L1 = min(info["v_L1"] for info in filtered1.values())
    filtered2 = {k: info for k, info in filtered1.items() if info["v_L1"] == min_v_L1}

    # -----------------------------------------------------------------------
    # Filter 3: Tie-break by minimal substitution L1 norm
    # -----------------------------------------------------------------------
    min_subst_L1 = min(info["subst_L1"] for info in filtered2.values())
    filtered3 = {k: info for k, info in filtered2.items() if info["subst_L1"] == min_subst_L1}

    # -----------------------------------------------------------------------
    # Filter 4: Best (smallest) condition number, then sorted state-index tuple
    # -----------------------------------------------------------------------
    best_key = min(filtered3, key=lambda k: (filtered3[k]["cond"], k))
    best_info = filtered3[best_key]

    selection_metadata = {
        "candidates": E_candidates,
        "selected_key": best_key,
        "monomial_counts": counts,
        "max_degrees": degrees,
        "single_var_sub_counts": single_var_sub_counts,
        "metrics": {
            "num_substitutions": best_info["num_substitutions"],
            "subst_L1": best_info["subst_L1"],
            "v_L1": best_info["v_L1"],
            "cond": best_info["cond"],
            "num_eliminated": len(best_info["E"]),
        },
    }
    return list(best_info["E"]), selection_metadata

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def reduce_crn(
    x_symbols: List[sp.Symbol],
    keep_indices: List[int],
    v_expressions: List[sp.Expr],
    param_values: Dict[sp.Symbol, float],
    mintime_dim: Optional[float] = None,
    maxtime_dim: Optional[float] = None,
    K_T: float = 1.0,
    solver_opts: Optional[Dict[str, object]] = None,
    method: str = "Magnitude",
    nondim_metric: str = "deviation",
    rank_tol: float = 1e-9,
    S: Optional[Sequence[Sequence[sp.Expr]]] = None,
    initial_conditions: Optional[Dict[sp.Symbol, sp.Expr]] = None,
    verbose: bool = False,
) -> ReductionResult:
    """Perform symbolic reduction of a CRN using conservation laws.

    This function supports two reduction-selection strategies:

    - "Monomial": choose elimination variables using the monomial-count
      heuristic.
    - "Magnitude": choose elimination variables by ranking state variables
      using trajectory-based magnitude metrics when numeric information is available.

    Parameters
    ----------
    x_symbols : sequence of sympy.Symbol
        Full list of state variables.
    keep_indices : iterable of int, optional
        Indices of variables that must remain in the reduced system.
    v_expressions : sequence of sympy.Expr
        Required reaction-rate vector entries, used for scoring and the reduced RHS.
    param_values : dict of sympy.Symbol to float, optional
        Numeric parameter values used for conditioning and trajectory evaluation.
    rank_tol : float, optional
        Retained for API compatibility; rank checks are exact and ignore this value.
    S : array-like or sympy.Matrix
        Required stoichiometric matrix. The reduced RHS substitutes eliminated
        variables into S*V and selects the rows for kept variables.
    initial_conditions : dict of sympy.Symbol to sympy.Expr, optional
        Optional initial conditions. For "Magnitude" reduction, these are used (after numeric
        substitution) to compute trajectory-based ranking metrics.
    mintime_dim : float, optional
        Dimensional minimum time used for metric windowing in "Magnitude" reduction.
        If not provided, it defaults to maxtime_dim (i.e. metrics are evaluated at
        the final time only).
    maxtime_dim : float, optional
        Dimensional maximum time used for metric windowing in "Magnitude" reduction.
        Required when the Magnitude strategy must select an elimination set.
    K_T : float, optional
        Time scaling factor used to map dimensional time to the nondimensional time used in
        the ODE system (t_nd = t_dim / K_T). Default is 1.0.
    solver_opts : dict, optional
        The magnitude sampler forwards rtol, atol, method, max_step and first_step.
        Other options are ignored. Defaults are RK45, rtol=1e-8 and atol=1e-10.
    method : str, optional
        Reduction-selection strategy, either "Monomial" or "Magnitude".
        Default is "Magnitude".
    nondim_metric : str, optional
        Metric used by the "Magnitude" strategy. Allowed values are
        "deviation" and "maximum". Default is "deviation".
        "deviation" uses sampled log-deviations with strictly positive extrema;
        "maximum" uses a separate priority rule, not the log-deviation objective.
    verbose : bool, optional
        If True, print diagnostic information about the chosen elimination set.

    Returns
    -------
    ReductionResult
        Structured reduction result including substitution expressions and, when
        requested, the reduced RHS.
    """
    if v_expressions is None or len(v_expressions) == 0:
        raise ValueError("v_expressions (V(X)) must be provided.")

    # -----------------------------------------------------------------------
    # Normalise method name
    # -----------------------------------------------------------------------
    method_str = str(method) if method is not None else "Magnitude"
    method_str_l = method_str.strip().lower()
    if "mono" in method_str_l:
        method = "Monomial"
    elif "mag" in method_str_l:
        method = "Magnitude"
    else:
        raise ValueError(
            f"Unknown reduction method: {method_str!r}. Expected 'Magnitude' or 'Monomial'."
        )

    # Build L as SymPy matrix (either given or computed from S)
    nondim_metric = str(nondim_metric).strip().lower()
    if nondim_metric not in ("deviation", "maximum"):
        raise ValueError("nondim_metric must be either 'deviation' or 'maximum'.")

    if S is None:
        raise ValueError("S must be provided.")
    L_sp = compute_conservation_laws_from_S(S, x_symbols, param_values=None)

    r, n = L_sp.shape

    if len(x_symbols) != n:
        raise ValueError(f"Expected {n} state symbols, got {len(x_symbols)}.")

    # --- FIRST STEP: apply user's "do not eliminate" list ---
    keep_list = _normalise_keep_indices(keep_indices, n)

    # Effective number of conservation laws we can actually use for elimination:
    # Compute restricted rank with columns limited to non-kept candidates
    cand_indices = [j for j in range(n) if j not in set(keep_list)]
    r_eff = sp.Matrix(L_sp[:, cand_indices]).rank() if cand_indices else 0
    r_eff = int(r_eff)
    # Build full RHS as S * V(x) if S is provided
    full_rhs: Optional[List[sp.Expr]] = None
    if S is not None:
        S_sp = sp.Matrix(S)
        if S_sp.rows != n:
            raise ValueError(
                f"S must have {n} rows (one per species), got {S_sp.rows}."
            )
        V_vec = sp.Matrix(v_expressions)
        if S_sp.cols != V_vec.rows:
            raise ValueError(
                f"S has {S_sp.cols} columns but V has {V_vec.rows} components."
            )
        full_rhs = list(S_sp * V_vec)

    if initial_conditions is not None:
        # c = L x(0)
        x0_list: List[sp.Expr] = []
        for sym in x_symbols:
            if sym in initial_conditions:
                x0_list.append(initial_conditions[sym])
            else:
                # default to 0 if not specified
                x0_list.append(sp.Integer(0))
        x0_vec = sp.Matrix(x0_list)
        invariants_vec = list(L_sp * x0_vec)
    else:
        # formal symbols
        invariants_vec = [sp.Symbol(f"C_{i+1}") for i in range(r)]

    # Restrict L and invariants to what we can actually use (r_eff)
    if r_eff == 0:
        # No variables can be eliminated (given user's keep list)
        L_use = sp.Matrix.zeros(0, n)
        invariants_use: List[sp.Expr] = []
    elif r_eff < r:
        # Select r_eff independent rows (conservation laws) w.r.t. candidate columns
        A = L_sp[:, cand_indices]
        # Pivot columns of A.T correspond to independent rows of A
        _, piv = A.T.rref()
        row_idx = list(piv)[:r_eff]
        L_use = L_sp[row_idx, :]
        invariants_use = [invariants_vec[i] for i in row_idx]
    else:
        # Can use all conservation laws
        L_use = L_sp
        invariants_use = invariants_vec

    # choose elimination indices (might be empty if r_eff=0)
    if r_eff == 0:
        elim_indices = []
        metrics = {
            "num_substitutions": 0,
            "v_L1": _l1_norm_reaction_vector_structural(v_expressions, dict.fromkeys(x_symbols, 1)),
            "subst_L1": 0.0,
            "cond": 0.0,
            "num_eliminated": 0
        }
        selection_metadata = {
            "candidates": {},
            "selected_key": (),
            "monomial_counts": None,
            "max_degrees": None,
        }

    elif method == "Monomial":
        # Monomial method: uses V(X) monomial analysis & structural metrics
        elim_indices, selection_metadata = _select_elimination_columns_v_based(
            L_use,
            x_symbols,
            v_expressions,
            invariants=invariants_use,
            keep_indices=keep_list,
            param_values=param_values,
            rank_tol=rank_tol,
        )
        metrics = selection_metadata["metrics"]

    else:
        # Magnitude method: uses trajectory-based ranking (if numeric simulation is possible)
        state_log_metrics = None
        state_maximum_metrics = None
        if full_rhs is not None and initial_conditions is not None and maxtime_dim is not None:
            try:
                KT = float(K_T) if K_T not in (None, 0) else 1.0
                if KT == 0.0:
                    KT = 1.0
                tf = float(maxtime_dim) / KT
                # By default, evaluate metrics at the final time only.
                _mintime_eff = mintime_dim
                if _mintime_eff is None or (isinstance(_mintime_eff, str) and _mintime_eff.strip() == ""):
                    _mintime_eff = maxtime_dim
                tmin = float(_mintime_eff) / KT if _mintime_eff is not None else 0.0

                t_span = (0.0, tf)
                t_window = (tmin, tf)

                if nondim_metric == "maximum":
                    state_maximum_metrics = _compute_state_maximum_metrics(
                        rhs_expressions=full_rhs,
                        x_symbols=x_symbols,
                        param_values=param_values or {},
                        initial_conditions=initial_conditions,
                        t_span=t_span,
                        t_window=t_window,
                        solver_opts=solver_opts,
                    )
                else:
                    state_log_metrics = _compute_state_log_deviation_metrics(
                        rhs_expressions=full_rhs,
                        x_symbols=x_symbols,
                        param_values=param_values or {},
                        initial_conditions=initial_conditions,
                        t_span=t_span,
                        t_window=t_window,
                        solver_opts=solver_opts,
                    )
            except Exception:
                state_log_metrics = None
                state_maximum_metrics = None

        # Do not silently label an index-ordered chart magnitude-optimal.
        missing_priorities = (
            state_maximum_metrics is None if nondim_metric == "maximum"
            else state_log_metrics is None
        )
        if missing_priorities:
            raise RuntimeError(
                "Magnitude priorities could not be computed, so "
                "no magnitude-optimal chart can be selected."
                + (" Log-deviation metrics require strictly positive sampled "
                   "concentrations throughout the observation window."
                   if nondim_metric == "deviation" else "")
            )

        elim_indices = _select_elimination_columns_rank_only(
            L_use,
            keep_indices=keep_list,
            state_log_metrics=state_log_metrics,
            nondim_metric=nondim_metric,
            state_maximum_metrics=state_maximum_metrics,
        )

        # Ensure we found a full set of size r_eff; otherwise fall back to Monomial.
        if not elim_indices or len(elim_indices) != r_eff:
            elim_indices, selection_metadata = _select_elimination_columns_v_based(
                L_use,
                x_symbols,
                v_expressions,
                invariants=invariants_use,
                keep_indices=keep_list,
                param_values=param_values,
                rank_tol=rank_tol,
            )
            selection_metadata["method_fallback"] = "Monomial"
            metrics = selection_metadata["metrics"]
        else:
            # Condition number of L_E (if evaluable)
            try:
                cond = _condition_number_matrix(L_use[:, elim_indices], param_values=param_values)
            except Exception:
                cond = None

            metrics = {
                "num_substitutions": None,
                "v_L1": None,
                "subst_L1": None,
                "cond": cond,
                "num_eliminated": len(elim_indices)
            }

            selection_metadata = {
                "candidates": None,
                "selected_key": tuple(sorted(int(i) for i in elim_indices)),
                "monomial_counts": None,
                "max_degrees": None,
                "metrics": metrics,
                "state_log_metrics": state_log_metrics,
                "state_maximum_metrics": state_maximum_metrics,
            }

    # Check that the symbolic chart is defined at the supplied parameter values.
    if elim_indices and param_values:
        exact_param_values = {
            key: sp.Rational(str(value))
            if isinstance(value, (float, np.floating, sp.Float)) else value
            for key, value in param_values.items()
        }
        evaluated_LE = L_use[:, elim_indices].subs(exact_param_values)
        if not evaluated_LE.free_symbols and (
            evaluated_LE.has(sp.nan, sp.zoo, sp.oo, -sp.oo)
            or sp.simplify(evaluated_LE.det()) == 0
        ):
            raise ValueError(
                "The selected symbolic chart is singular or undefined at the "
                "supplied parameter values. Specialise the model before reduction."
            )

    # build symbolic solution
    (
        kept_indices,
        elim_indices_sorted,
        kept_syms,
        elim_syms,
        c_list,
        xE_exprs,
        subst_map,
        L_E,
        L_K,
        det_LE,
        is_unimodular,
    ) = _build_symbolic_solution(
        L_use,
        elim_indices,
        x_symbols,
        invariants=invariants_use,
        compute_det=True
    )

    # reduced RHS (computed from S * V if available)
    reduced_rhs: Optional[List[sp.Expr]] = None
    if full_rhs is not None:
        if len(kept_indices) == n:
            # no elimination
            reduced_rhs = list(full_rhs)
        else:
            reduced_rhs = []
            for idx in kept_indices:
                expr = full_rhs[idx]
                expr_red = expr.subs(subst_map)
                reduced_rhs.append(sp.simplify(expr_red))

    # Retrieve metrics from the selection process for reporting
    cond_LE = metrics["cond"]
    num_subs = metrics["num_substitutions"]
    subst_L1_final = metrics["subst_L1"]
    v_L1_final = metrics["v_L1"]
    num_eliminated = metrics["num_eliminated"]

    result = ReductionResult(
        kept_indices=kept_indices,
        eliminated_indices=elim_indices_sorted,
        kept_symbols=kept_syms,
        eliminated_symbols=elim_syms,
        invariants_constants=c_list,
        xE_exprs=xE_exprs,
        substitution_map=subst_map,
        reduced_rhs=reduced_rhs,
        L_E=L_E,
        L_K=L_K,
        det_LE=det_LE,
        is_unimodular=is_unimodular,
        cond_LE=cond_LE,
    )

    # Block form [L_E | L_K]
    result.L_block = result.L_E.row_join(result.L_K)

    # Reconstruct L in original variable order
    r_L = result.L_E.rows
    n = len(x_symbols)
    full_L = sp.zeros(r_L, n)

    elim_pos = {idx: k for k, idx in enumerate(result.eliminated_indices)}
    kept_pos = {idx: k for k, idx in enumerate(result.kept_indices)}

    for j in range(n):
        if j in elim_pos:
            full_L[:, j] = result.L_E[:, elim_pos[j]]
        elif j in kept_pos:
            full_L[:, j] = result.L_K[:, kept_pos[j]]

    result.L_full = full_L

    # Conservation laws L x = c (original variable order)
    laws_lhs = []
    for i in range(r_L):
        lhs = sum(full_L[i, j] * x_symbols[j] for j in range(n))
        laws_lhs.append(lhs)
    result.conservation_laws_lhs = laws_lhs
    result.conservation_laws_rhs = list(result.invariants_constants)

    # Reduced stoichiometric matrix and substituted V
    S_reduced = None
    V_sub_full = None
    V_sub_reduced = None
    if S is not None and v_expressions is not None:
        S_mat = sp.Matrix(S)
        V_sub_full = build_substituted_V(result, v_expressions)
        row_keep = result.kept_indices
        S_reduced = S_mat[row_keep, :]
        V_sub_reduced = V_sub_full

    result.S_reduced = S_reduced
    result.V_sub_full = V_sub_full
    result.V_sub_reduced = V_sub_reduced

    # Store heuristic metrics in the result
    result.num_eliminated = num_eliminated
    result.num_substitutions = num_subs
    result.v_L1_final = v_L1_final
    result.subst_L1_final = subst_L1_final

    if verbose:
        print("Computed L (block reconstructed):")
        print(result.L_block)
        print("Kept indices:", result.kept_indices)
        print("Eliminated indices:", result.eliminated_indices)

        print("Conservation laws (L x = c) in original variable order:")
        for lhs, rhs in zip(result.conservation_laws_lhs,
                            result.conservation_laws_rhs):
            print(f"{lhs} = {rhs}")

        print("\nKept variables:", result.kept_symbols)
        print("Eliminated variables:", result.eliminated_symbols)

        print("\nSubstitution map:")
        for s, e in result.substitution_map.items():
            print(f"  {s} = {e}")

        if result.S_reduced is not None and result.V_sub_reduced is not None:
            print("\nReduced stoichiometric matrix S_reduced "
                  "(rows corresponding to kept variables):")
            print(result.S_reduced)

            print("\nReduced substituted rate vector V_sub_reduced(X):")
            print(result.V_sub_reduced)

        print("Heuristic summary for chosen reduction:")
        print(f"  Number of variables eliminated: {result.num_eliminated}")
        print(f"  Number of substitutions "
              f"(eliminated variables occurrences in V): "
              f"{result.num_substitutions}")
        print(f"  L1 norm of reaction vector monomials after "
              f"substitution (V L1): {result.v_L1_final}")
        print(f"  L1 norm of reduced state variable formulae "
              f"(Subst L1): {result.subst_L1_final}")
        print(f"  Condition number of L_E: {result.cond_LE}")

    return result
def build_reduced_rhs_matrix(
    result: ReductionResult,
    S: sp.Matrix,
    v_expressions: Sequence[sp.Expr],
) -> sp.Matrix:
    """Build the reduced RHS vector (S*V)_kept after substitution.

    Parameters
    ----------
    result : ReductionResult
        Reduction result providing substitution_map and kept indices.
    S : sympy.Matrix
        Stoichiometric matrix of shape (n, m).
    v_expressions : sequence of sympy.Expr
        Reaction-rate expressions of length m.

    Returns
    -------
    sympy.Matrix
        Column vector of length len(result.kept_indices) containing the reduced
        right-hand side for kept variables.
    """
    V_sub = [v.subs(result.substitution_map) for v in v_expressions]
    V_sub_vec = sp.Matrix(V_sub)          # m x 1
    full_rhs = S * V_sub_vec              # n x 1
    # Select only the rows corresponding to kept variables
    rhs_kept = full_rhs[result.kept_indices, :]  # (n-r) x 1
    return rhs_kept

def build_substituted_V(
    result: ReductionResult,
    v_expressions: Sequence[sp.Expr],
) -> sp.Matrix:
    """Substitute eliminated variables into the reaction-rate vector.

    Parameters
    ----------
    result : ReductionResult
        Reduction result providing substitution_map.
    v_expressions : sequence of sympy.Expr
        Reaction-rate expressions.

    Returns
    -------
    sympy.Matrix
        Column vector V_sub with substitutions applied.
    """
    V_sub_list = [v.subs(result.substitution_map) for v in v_expressions]
    return sp.Matrix(V_sub_list)