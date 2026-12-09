from typing import Any, Dict, List, Sequence, Optional, Union
from collections.abc import Mapping
import sympy as sp
from sympy.printing.repr import ReprPrinter
import numpy as np
import pickle
import os
import tempfile
import re
from pathlib import Path
from .analysis_sections import (
    build_mass_action_system, find_conserved_quantities, solve_conserved_expressions,
    auto_nondimensionalise
)
from .latex_generator import LatexGenerator as _LatexGenerator
from .reduction_core import ReductionResult, reduce_crn
from .reactions import Reaction


def _latex_escape_text(value: str) -> str:
    """Escape text-mode LaTeX special characters."""
    repl = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "{": r"\{", "}": r"\}", "$": r"\$", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(repl.get(ch, ch) for ch in str(value))


def _canonical_dimensionally_consistent_sets(value):
    if value is None:
        return None
    return frozenset(frozenset(str(state_var) for state_var in group) for group in value)


def _cache_input_value(value):
    """Describe immutable numerical and symbolic inputs without object identity."""
    if callable(value):
        raise TypeError("Stateful callbacks do not have a stable persistent cache identity.")
    if isinstance(value, (sp.Basic, sp.MatrixBase)):
        class _InputReprPrinter(ReprPrinter):
            def _print_Symbol(self, expr):
                assumptions = sorted(expr.assumptions0.items())
                if expr.is_Dummy:
                    assumptions.append(("dummy_index", expr.dummy_index))
                attributes = ["%s=%s" % item for item in assumptions]
                arguments = [self._print(expr.name)] + attributes
                return "%s(%s)" % (expr.__class__.__name__, ", ".join(arguments))
        return ("sympy", _InputReprPrinter().doprint(value))
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            if value.dtype.fields:
                return ("array", value.dtype.descr, value.shape, _cache_input_value(value.tolist()))
            return ("array", value.shape, _cache_input_value(value.tolist()))
        dtype_key = value.dtype.descr if value.dtype.fields else value.dtype.str
        return ("array", dtype_key, value.shape, value.tobytes().hex())
    if isinstance(value, np.generic):
        item = value.item()
        if value.dtype.fields:
            return ("numpy_record", value.dtype.descr, _cache_input_value(item))
        if isinstance(item, np.generic):
            return ("numpy", value.dtype.str, repr(value))
        return _cache_input_value(item)
    if isinstance(value, Mapping):
        return tuple(sorted(((_cache_input_value(k), _cache_input_value(v)) for k, v in value.items()), key=repr))
    if isinstance(value, (list, tuple)):
        return tuple(_cache_input_value(v) for v in value)
    if value is None or isinstance(value, (str, bool, int, float, complex)):
        return value
    raise TypeError("The input does not have a stable persistent cache identity.")

# --- numeric-coercion helper: evaluate expr using name-based replacement, then float() ---
def _eval_numeric_by_name(expr, subs_num):
    """Evaluate an expression numerically using name-based symbol replacement.

    This helper substitutes numeric values into a SymPy expression by matching
    symbols on their .name attribute (rather than strict symbol identity). This
    is useful when expressions contain symbols with differing assumptions or
    distinct objects that share the same printed name.

    Parameters
    ----------
    expr : sympy.Expr or object
        Expression to evaluate. Anything accepted by sympy.sympify is allowed.
    subs_num : Mapping[sympy.Symbol, float]
        Mapping from symbols to numeric values. Matching is performed by symbol
        name; values may be numeric or SymPy expressions that become numeric after
        substitution.

    Returns
    -------
    float
        Numeric value of the substituted expression.

    Raises
    ------
    TypeError
        If the expression cannot be converted to a float after substitution.
    """
    ex = sp.sympify(expr)
    subs_by_name = {str(key): sp.sympify(value) for key, value in subs_num.items()}
    if not ex.free_symbols:
        return float(sp.N(ex))
    for _ in range(len(subs_by_name)):
        mapping = {s: subs_by_name.get(s.name, s) for s in ex.free_symbols}
        ex_new = ex.xreplace(mapping)
        if ex_new == ex:
            break
        ex = ex_new
    return float(sp.N(ex))


def _subs_by_name(expr, subs_map):
    expr = sp.sympify(expr)
    if not subs_map:
        return expr
    name_map = {str(k): sp.sympify(v) for k, v in dict(subs_map).items()}
    for _ in range(len(name_map)):
        xrep = {s: name_map[str(s)] for s in expr.free_symbols if str(s) in name_map}
        if not xrep:
            break
        expr_new = expr.xreplace(xrep)
        if expr_new == expr:
            break
        expr = expr_new
    return expr

def _make_symbol_like(sym: sp.Symbol, new_name: str, *, positive_default: bool = False, nonnegative_default: bool = False) -> sp.Symbol:
    flags: Dict[str, bool] = {}
    for key in ("positive", "nonnegative", "real", "integer"):
        val = getattr(sym, key, None)
        if val in (True, False):
            flags[key] = bool(val)
    if not flags:
        if positive_default:
            flags["positive"] = True
            flags["real"] = True
        elif nonnegative_default:
            flags["nonnegative"] = True
            flags["real"] = True
    return sp.Symbol(new_name, **flags)


def _close_substitution_map_by_name(subs_map: Dict[sp.Symbol, sp.Expr]) -> Dict[sp.Symbol, sp.Expr]:
    closed = {sp.sympify(k): sp.sympify(v) for k, v in dict(subs_map).items()}
    if not closed:
        return closed
    for _ in range(max(1, len(closed))):
        changed = False
        for key, expr in list(closed.items()):
            expr_new = _subs_by_name(expr, {k: v for k, v in closed.items() if k != key})
            expr_new = sp.simplify(expr_new)
            if expr_new != expr:
                closed[key] = expr_new
                changed = True
        if not changed:
            break
    return closed


def _rename_by_name_via_temps(expr, subs_map, *, temp_prefix="__perm_sym_"):
    expr = sp.sympify(expr)
    if not subs_map:
        return expr
    items = list(dict(subs_map).items())
    tmp_syms = [sp.Symbol(f"{temp_prefix}{i+1}") for i in range(len(items))]
    old_to_tmp = {old: tmp_syms[i] for i, (old, _) in enumerate(items)}
    tmp_to_new = {tmp_syms[i]: new for i, (_, new) in enumerate(items)}
    return _subs_by_name(_subs_by_name(expr, old_to_tmp), tmp_to_new)


def _permute_named_symbols(expr, old_syms, new_syms, old_to_new, *, temp_prefix="__perm_x_"):
    expr = sp.sympify(expr)
    if not old_syms:
        return expr
    tmp_syms = [
        _make_symbol_like(new_syms[i], f"{temp_prefix}{i+1}", nonnegative_default=True)
        for i in range(len(new_syms))
    ]
    old_to_tmp = {old_syms[i]: tmp_syms[old_to_new[i]] for i in range(len(old_syms))}
    expr_tmp = _subs_by_name(expr, old_to_tmp)
    tmp_to_new = {tmp_syms[i]: new_syms[i] for i in range(len(new_syms))}
    return _subs_by_name(expr_tmp, tmp_to_new)


def _relabel_generators_by_first_use_with_subs(Stilde: sp.Matrix, Vtilde: sp.Matrix, family: Optional[Dict[str, Any]]):
    family = dict(family or {})
    gens_old_raw = list(family.get("generators", []))
    gens_old = [str(g) for g in gens_old_raw]
    if not gens_old:
        return sp.Matrix(Stilde), sp.Matrix(Vtilde), family, {}

    Stilde = sp.Matrix(Stilde)
    Vtilde = sp.Matrix(Vtilde)
    if Vtilde.cols != 1 and Vtilde.rows == 1:
        Vtilde = Vtilde.T

    sym_by_name: Dict[str, sp.Symbol] = {}
    for s in Vtilde.free_symbols.union(Stilde.free_symbols):
        n = str(s)
        if n in gens_old:
            sym_by_name[n] = s

    first_use_V = {name: None for name in gens_old}
    for row in range(Vtilde.rows):
        expr = Vtilde[row, 0]
        for name, sym in sym_by_name.items():
            if first_use_V[name] is None and expr.has(sym):
                first_use_V[name] = row

    first_use_S = {name: None for name in gens_old}
    for row in range(Stilde.rows):
        for col in range(Stilde.cols):
            expr = Stilde[row, col]
            for name, sym in sym_by_name.items():
                if first_use_S[name] is None and expr.has(sym):
                    first_use_S[name] = (row, col)

    order = sorted(
        range(len(gens_old)),
        key=lambda idx: (
            0 if first_use_V[gens_old[idx]] is not None else 1,
            first_use_V[gens_old[idx]] if first_use_V[gens_old[idx]] is not None else float("inf"),
            first_use_S[gens_old[idx]] if first_use_S[gens_old[idx]] is not None else (float("inf"), float("inf")),
            idx,
        ),
    )
    gens_ordered_old = [gens_old[i] for i in order]

    subs: Dict[sp.Symbol, sp.Symbol] = {}
    gens_new_syms: List[sp.Symbol] = []
    for i, old_name in enumerate(gens_ordered_old, start=1):
        old_sym = sym_by_name.get(old_name, sp.Symbol(old_name, positive=True, real=True))
        new_sym = _make_symbol_like(old_sym, f"g_{i}", positive_default=True)
        gens_new_syms.append(new_sym)
        if old_name in sym_by_name:
            subs[sym_by_name[old_name]] = new_sym

    Stilde_new = Stilde.xreplace(subs)
    Vtilde_new = Vtilde.xreplace(subs)

    expr_map = {str(g): sp.sympify(e) for g, e in zip(gens_old_raw, family.get("generator_expressions", []))}
    gen_exprs_new = [expr_map[g] for g in gens_ordered_old if g in expr_map]

    family_new = dict(family)
    family_new["generators"] = [str(g) for g in gens_new_syms]
    family_new["generator_expressions"] = gen_exprs_new
    return Stilde_new, Vtilde_new, family_new, subs


class CRNAnalyser:
    """Analyse a chemical reaction network and generate report/code artifacts.

    The analyser orchestrates:
    - Construction of the mass-action ODE system from a reaction list.
    - Identification and solving of linear conservation laws.
    - Optional nondimensionalisation via CRNNondim (symbolic or numeric-aware).
    - Optional reduction of the nondimensional system using conservation laws.
    - Generation of LaTeX subsection content and Python code-generation artifacts.

    Notes
    -----
    This class is configured via keyword arguments in __init__ to keep the
    public API flexible. See CRNAnalyser.__init__ for supported keys.
    """
    def __init__(self, **kwargs):
        """Initialise a CRN analysis instance.

        Parameters
        ----------
        crn_name : str
            Human-readable name for the network.
        model_name : str, optional
            Model identifier used in reporting.
        reactions : sequence of Reaction
            Reaction list defining the mass-action network.
        species_latex_names : dict, optional
            Mapping from species name to LaTeX name used in the report.
        species_descriptions : dict, optional
            Mapping from species name to a plain-text description used in tables.
        keep_species : sequence of str, optional
            Species names that must remain explicit in the reduced system.
            Retained variables can still satisfy residual conservation laws.
        rate_constants_latex : dict, optional
            Mapping from rate-parameter name to LaTeX name.
        rate_constant_values : Mapping[str, float], optional
            Numeric values for rate constants (enables numeric CRNNondim path).
        rate_constant_units : Mapping[str, str], optional
            Units for rate constants, used for report formatting.
        initial_condition_values : Mapping[str, float], optional
            Numeric initial conditions (enables numeric CRNNondim path).
        initial_condition_units : Mapping[str, str], optional
            Units for initial conditions, used for report formatting.
        initial_conditions_species : sequence of str, optional
            Species names whose initial-condition symbols should be treated as fixed
            scaling factors during non-dimensionalisation.
        dimensionally_consistent_sets : list of sets, optional
            Partition of the state variables into sets with the same dimensions.
            If None, all state variables are assumed to have the same dimensions.
        T_min, T_max : float or (float, str), optional
            Time window. Each may be provided as a bare number or (value, unit),
            where unit is used for report display and numeric optimiser bounds.
            If T_min is omitted/empty, it defaults to T_max (so the O(1) penalty
            is evaluated at the final time only).
        verbose : bool, optional
            Whether to print progress messages during run_analysis.
        solver_opts : Mapping, optional
            Options passed through to SciPy's solve_ivp by CRNNondim on numeric runs.
            Magnitude chart sampling uses only method, rtol, atol, max_step, and
            first_step. Unpicklable options are omitted from model exports.
        n_jobs : int or None, optional
            Maximum CRNNondim assignment workers for numeric optimisation on a
            cache miss. None selects automatically; 1 runs serially.
        cached_file : str or pathlib.Path, optional
            Explicit pickle path to load/save cached nondimensionalisation output.
        cache_directory : str or pathlib.Path, optional
            Directory used for default caching when cached_file is not provided.

        Notes
        -----
        Most attributes are stored directly on self for downstream report/code
        generation.
        """
        self.crn_name = kwargs.get('crn_name')
        self.model_name = kwargs.get('model_name')
        self.reactions_list = kwargs.get('reactions')
        self.species_latex_names = kwargs.get('species_latex_names')
        if self.species_latex_names is None:
            self.species_latex_names = {}
        self.species_descriptions = kwargs.get('species_descriptions', {})
        self.keep_species = kwargs.get('keep_species')
        self.rate_constants_latex = kwargs.get('rate_constants_latex')
        if self.rate_constants_latex is None:
            self.rate_constants_latex = {}
        self.rate_constant_values = kwargs.get('rate_constant_values')
        self.rate_constant_units = kwargs.get('rate_constant_units')
        self.initial_condition_values = kwargs.get('initial_condition_values')
        self.initial_condition_units = kwargs.get('initial_condition_units')
        self.initial_conditions_species = kwargs.get('initial_conditions_species')
        self.dimensionally_consistent_sets = kwargs.get("dimensionally_consistent_sets")
        self.T_min = kwargs.get("T_min")  # e.g., (100, "min")
        self.T_max = kwargs.get("T_max")  # e.g., (150, "min")

        # Controls user-facing progress messages during run_analysis
        self.verbose = kwargs.get("verbose", True)

        self.solver_opts = kwargs.get("solver_opts")
        self.n_jobs = kwargs.get("n_jobs")
        self.basis_type = kwargs.get("basis_type", "Polynomial")
        if not isinstance(self.basis_type, str):
            raise TypeError("basis_type must be a string ('Laurent' or 'Polynomial').")
        _basis_type_lookup = {"laurent": "Laurent", "polynomial": "Polynomial"}
        self.basis_type = _basis_type_lookup.get(self.basis_type.strip().lower(), self.basis_type)
        if self.basis_type not in ("Laurent", "Polynomial"):
            raise ValueError("basis_type must be either 'Laurent' or 'Polynomial'.")
        self.nondim_metric = kwargs.get("nondim_metric", "deviation")
        if not isinstance(self.nondim_metric, str):
            raise TypeError("nondim_metric must be a string ('deviation' or 'maximum').")
        self.nondim_metric = self.nondim_metric.strip().lower()
        if self.nondim_metric not in ("deviation", "maximum"):
            raise ValueError(f"Unknown nondim_metric={self.nondim_metric!r}. Expected 'deviation' or 'maximum'.")

        # Reduction-selection strategy used during conservation-law reduction.
        # Accepted values are "Magnitude" (default) and "Monomial".
        self.reduction_method = kwargs.get("reduction_method", kwargs.get("method", "Magnitude"))
        if not isinstance(self.reduction_method, str):
            raise TypeError("reduction_method must be a string ('Magnitude' or 'Monomial').")
        _m = self.reduction_method.strip().lower()
        if "mono" in _m:
            self.reduction_method = "Monomial"
        elif "mag" in _m:
            self.reduction_method = "Magnitude"
        else:
            raise ValueError(f"Unknown reduction_method={self.reduction_method!r}. Expected 'Magnitude' or 'Monomial'.")

        # Basic validation (mirrors CRNNondim checks)
        if not isinstance(self.verbose, bool):
            raise TypeError("verbose must be a boolean (True/False).")
        if self.solver_opts is not None and not isinstance(self.solver_opts, Mapping):
            raise TypeError("solver_opts must be a dict-like mapping of scipy.solve_ivp options, or None.")
        # Basic validation for required per-system inputs
        if self.crn_name is None:
            raise ValueError("Each input system must provide a 'crn_name'.")
        if self.reactions_list is None:
            raise ValueError("Each input system must provide a 'reactions' list.")
        if not isinstance(self.crn_name, str):
            raise TypeError("crn_name must be a string.")
        if not isinstance(self.reactions_list, Sequence) or len(self.reactions_list) == 0:
            raise ValueError("reactions must be a non-empty sequence of Reaction objects.")
        for r in self.reactions_list:
            if not isinstance(r, Reaction):
                raise TypeError("reactions must be a sequence of Reaction objects.")
            if not isinstance(r.reactants, Mapping) or not isinstance(r.products, Mapping):
                raise TypeError("Reaction reactants/products must be dict-like mappings.")
            for side in (r.reactants, r.products):
                for name, coeff in side.items():
                    if not isinstance(name, str):
                        raise TypeError("Species names in reactions must be strings.")
                    if not isinstance(coeff, int) or coeff < 0:
                        raise ValueError("Stoichiometric coefficients must be non-negative integers.")

        if self.keep_species is not None:
            if not isinstance(self.keep_species, Sequence) or isinstance(self.keep_species, (str, bytes)):
                raise TypeError("keep_species must be a sequence of species names.")
            if not all(isinstance(s, str) for s in self.keep_species):
                raise TypeError("keep_species must be a sequence of species names.")

        if self.species_latex_names is not None and not isinstance(self.species_latex_names, Mapping):
            raise TypeError("species_latex_names must be a dict-like mapping, or None.")
        if self.rate_constants_latex is not None and not isinstance(self.rate_constants_latex, Mapping):
            raise TypeError("rate_constants_latex must be a dict-like mapping, or None.")
        if self.rate_constant_values is not None and not isinstance(self.rate_constant_values, Mapping):
            raise TypeError("rate_constant_values must be a dict-like mapping, or None.")
        if self.initial_condition_values is not None and not isinstance(self.initial_condition_values, Mapping):
            raise TypeError("initial_condition_values must be a dict-like mapping, or None.")
        if self.rate_constant_units is not None and not isinstance(self.rate_constant_units, Mapping):
            raise TypeError("rate_constant_units must be a dict-like mapping, or None.")
        if self.initial_condition_units is not None and not isinstance(self.initial_condition_units, Mapping):
            raise TypeError("initial_condition_units must be a dict-like mapping, or None.")

        if self.initial_conditions_species is not None:
            if not isinstance(self.initial_conditions_species, Sequence) or isinstance(self.initial_conditions_species, (str, bytes)):
                raise TypeError("initial_conditions_species must be a sequence of species names, or None.")
            if not all(isinstance(s, str) for s in self.initial_conditions_species):
                raise TypeError("initial_conditions_species must be a sequence of species names, or None.")
        elif self.initial_condition_values:
            # If initial_conditions_species is not provided, infer it from species with non-zero initial values.
            inferred = []
            for species, value in self.initial_condition_values.items():
                try:
                    if float(value) > 0:
                        inferred.append(species)
                except Exception:
                    # Non-numeric values cannot be used for pinning.
                    continue
            self.initial_conditions_species = sorted(inferred)
        else:
            self.initial_conditions_species = []
        # Analysis results will be stored here
        self.mass_action_system = None
        self.nondim_result = None
        self.conserved_quantities = None
        self.cons_solve = None
        self.reduced_rhs_nd_sym = None
        self.species_map = {}
        self.params_map = {}
        self.nondim_V_sym = None
        self.nondim_S_sym = None
        self.cached_file = kwargs.get("cached_file")
        self.cache_directory = kwargs.get("cache_directory", "cache")
        self.state_vars_order = kwargs.get("state_vars_order")
        self._nondim_pickle_path = None
        self._basis_has_negative_generator_powers = False
        self._use_laurent_output_conventions = False

    def _normalise_time_tuple(self, tupl, *, default_val=None):
        """Normalise time input to a (value, unit) pair.

        Parameters
        ----------
        tupl : float or tuple of (float, str) or None
            Time specification. A bare number is interpreted as a value with an empty
            unit string. A tuple provides (value, unit).
        default_val : float, optional
            Value to return when tupl is None.

        Returns
        -------
        val : float or None
            Numeric time value (or default_val if provided and tupl is None).
        unit : str
            Cleaned unit string with surrounding $ removed, if present.
        """
        # Treat None/empty as "not provided" so callers can default T_min to T_max.
        if tupl is None or tupl == "":
            return default_val, ""
        if isinstance(tupl, tuple) and len(tupl) == 2:
            val, unit = tupl
            if val is None or val == "":
                val = default_val
        else:
            val, unit = tupl, ""
        unit = (unit or "").strip()
        # strip a single leading/trailing '$' if present
        if unit.startswith("$") and unit.endswith("$"):
            unit = unit[1:-1].strip()
        elif unit.startswith("$"):
            unit = unit[1:].strip()
        elif unit.endswith("$"):
            unit = unit[:-1].strip()
        return val, unit

    def _normalise_requested_species_order(self) -> Optional[List[str]]:
        raw = self.state_vars_order
        if raw is None:
            return None
        try:
            vals = list(raw)
        except TypeError:
            vals = [raw]
        names = [str(v.name) if isinstance(v, sp.Symbol) else str(v) for v in vals]
        if not names:
            return None
        species = list(self.mass_action_system.get("species", [])) if self.mass_action_system else []
        if len(names) != len(species) or len(set(names)) != len(names) or set(names) != set(species):
            raise ValueError("state_vars_order must be a permutation of the system species.")
        return names

    def _write_current_nondim_pickle(self) -> None:
        if not self._nondim_pickle_path:
            return
        data = {
            'cache_key': self._nondim_cache_key,
            'res_nd': self.nondim_result,
            'nondim_S_sym': self.nondim_S_sym,
            'nondim_V_sym': self.nondim_V_sym,
            'crn_family': self.crn_family,
            'generators_syms': self.generators_syms,
            'generators_exprs': self.generators_exprs,
            'nondim_metric': self.nondim_metric,
            'basis_type': self.basis_type,
            'dimensionally_consistent_sets': self.dimensionally_consistent_sets,
        }
        with tempfile.NamedTemporaryFile(dir=self._nondim_pickle_path.parent, delete=False) as f:
            temporary_path = Path(f.name)
            try:
                pickle.dump(data, f)
                f.close()
                os.replace(temporary_path, self._nondim_pickle_path)
            finally:
                temporary_path.unlink(missing_ok=True)

    def _set_laurent_output_flags(self) -> None:
        """Record whether the selected CRNNondim basis uses negative generator powers."""
        gen_names = {
            g.name if isinstance(g, sp.Symbol) else str(g)
            for g in (getattr(self, "generators_syms", []) or [])
        }
        has_negative = False
        if gen_names:
            S_entries = list(sp.Matrix(self.nondim_S_sym)) if self.nondim_S_sym is not None else []
            V_entries = list(sp.Matrix(self.nondim_V_sym)) if self.nondim_V_sym is not None else []
            for expr in S_entries + V_entries:
                for node in sp.preorder_traversal(sp.sympify(expr)):
                    if isinstance(node, sp.Pow) and isinstance(node.base, sp.Symbol):
                        if node.base.name in gen_names and node.exp.is_negative:
                            has_negative = True
                            break
                if has_negative:
                    break
        self._basis_has_negative_generator_powers = has_negative
        self._use_laurent_output_conventions = self.basis_type == "Laurent" and has_negative

    def _refresh_conservation_outputs(self) -> None:
        self.conserved_quantities = find_conserved_quantities(self.mass_action_system, integer_basis=True)
        self.cons_solve = solve_conserved_expressions(
            self.mass_action_system,
            self.conserved_quantities,
            dependent_species=self._get_dependent_species(),
        )

        # Use the selected reduced system and its state symbols
        rr = getattr(self, "reduce_result", None)
        if rr is not None and rr.reduced_rhs is not None:
            self.reduced_rhs_nd_sym = sp.Matrix(len(rr.reduced_rhs), 1, rr.reduced_rhs)
        else:
            self.reduced_rhs_nd_sym = self.nondim_result['nd']['rhs_nd_sym']

    def _permute_reduce_result(
        self,
        species_order: List[str],
        old_species: List[str],
        old_x_nd_syms: List[sp.Symbol],
        new_x_nd_syms: List[sp.Symbol],
        g_subs: Dict[sp.Symbol, sp.Expr],
    ) -> None:
        rr = getattr(self, "reduce_result", None)
        if rr is None:
            return

        old_index = {name: i for i, name in enumerate(old_species)}
        new_index = {name: i for i, name in enumerate(species_order)}
        old_to_new = {old_index[name]: new_index[name] for name in old_species}
        new_to_old = [old_index[name] for name in species_order]

        kept_new = sorted(old_to_new[i] for i in list(rr.kept_indices))
        elim_new = sorted(old_to_new[i] for i in list(rr.eliminated_indices))

        subst_by_new_idx: Dict[int, sp.Expr] = {}
        expr_by_old_idx = {
            old_idx: sp.sympify(rr.xE_exprs[pos])
            for pos, old_idx in enumerate(list(rr.eliminated_indices))
            if pos < len(rr.xE_exprs)
        }
        for old_idx in list(rr.eliminated_indices):
            expr_old = expr_by_old_idx.get(old_idx)
            if expr_old is None:
                old_name = str(old_x_nd_syms[old_idx])
                for sym_old, expr_candidate in dict(rr.substitution_map).items():
                    if str(sym_old) == old_name:
                        expr_old = sp.sympify(expr_candidate)
                        break
            if expr_old is None:
                continue
            expr_new = _permute_named_symbols(expr_old, old_x_nd_syms, new_x_nd_syms, old_to_new)
            subst_by_new_idx[old_to_new[old_idx]] = _rename_by_name_via_temps(expr_new, g_subs, temp_prefix="__perm_g_")

        substitution_map_new = _close_substitution_map_by_name({new_x_nd_syms[idx]: subst_by_new_idx[idx] for idx in elim_new})
        xE_exprs_new = [sp.sympify(substitution_map_new[new_x_nd_syms[idx]]) for idx in elim_new]

        L_full_old = sp.Matrix(rr.L_full) if rr.L_full is not None else None
        if L_full_old is not None:
            L_full_new = L_full_old[:, new_to_old]
            L_full_new = L_full_new.applyfunc(lambda e: _rename_by_name_via_temps(e, g_subs, temp_prefix="__perm_g_"))
            L_E_new = L_full_new[:, elim_new]
            L_K_new = L_full_new[:, kept_new]
            L_block_new = L_E_new.row_join(L_K_new)
            conservation_laws_lhs_new = [
                sum(L_full_new[i, j] * new_x_nd_syms[j] for j in range(L_full_new.cols))
                for i in range(L_full_new.rows)
            ]
            det_LE_new = sp.simplify(L_E_new.det()) if L_E_new.rows == L_E_new.cols else rr.det_LE
        else:
            L_full_new = None
            L_E_new = sp.Matrix(rr.L_E).applyfunc(lambda e: _rename_by_name_via_temps(e, g_subs, temp_prefix="__perm_g_"))
            L_K_new = sp.Matrix(rr.L_K).applyfunc(lambda e: _rename_by_name_via_temps(e, g_subs, temp_prefix="__perm_g_"))
            L_block_new = L_E_new.row_join(L_K_new)
            conservation_laws_lhs_new = [
                _rename_by_name_via_temps(expr, g_subs, temp_prefix="__perm_g_")
                for expr in rr.conservation_laws_lhs
            ]
            det_LE_new = _rename_by_name_via_temps(rr.det_LE, g_subs, temp_prefix="__perm_g_") if rr.det_LE is not None else rr.det_LE

        S_reduced_new = sp.Matrix(self.nondim_S_sym)[kept_new, :] if self.nondim_S_sym is not None else None
        V_sub_full_new = None
        if self.nondim_V_sym is not None:
            V_sub_full_new = sp.Matrix([
                _subs_by_name(sp.sympify(sp.Matrix(self.nondim_V_sym)[i]), substitution_map_new)
                for i in range(sp.Matrix(self.nondim_V_sym).rows)
            ])
        V_sub_reduced_new = V_sub_full_new if V_sub_full_new is not None else None
        if S_reduced_new is not None and V_sub_full_new is not None:
            reduced_rhs_mat = sp.Matrix(S_reduced_new) * sp.Matrix(V_sub_full_new)
            reduced_rhs_new = [sp.simplify(reduced_rhs_mat[i]) for i in range(reduced_rhs_mat.rows)]
        else:
            reduced_rhs_new = None

        invariants_constants_new = [
            _rename_by_name_via_temps(expr, g_subs, temp_prefix="__perm_g_")
            for expr in list(rr.invariants_constants)
        ]
        conservation_laws_rhs_new = [
            _rename_by_name_via_temps(expr, g_subs, temp_prefix="__perm_g_")
            for expr in list(rr.conservation_laws_rhs)
        ] if rr.conservation_laws_rhs is not None else None

        new_rr = ReductionResult(
            kept_indices=kept_new,
            eliminated_indices=elim_new,
            kept_symbols=[new_x_nd_syms[idx] for idx in kept_new],
            eliminated_symbols=[new_x_nd_syms[idx] for idx in elim_new],
            invariants_constants=invariants_constants_new,
            xE_exprs=xE_exprs_new,
            substitution_map=substitution_map_new,
            reduced_rhs=reduced_rhs_new,
            L_E=L_E_new,
            L_K=L_K_new,
            det_LE=det_LE_new,
            is_unimodular=bool(rr.is_unimodular),
            cond_LE=rr.cond_LE,
        )
        new_rr.L_block = L_block_new
        new_rr.L_full = L_full_new
        new_rr.conservation_laws_lhs = conservation_laws_lhs_new
        new_rr.conservation_laws_rhs = conservation_laws_rhs_new
        new_rr.S_reduced = S_reduced_new
        new_rr.V_sub_full = V_sub_full_new
        new_rr.V_sub_reduced = V_sub_reduced_new
        new_rr.num_eliminated = rr.num_eliminated
        new_rr.num_substitutions = rr.num_substitutions
        new_rr.v_L1_final = rr.v_L1_final
        new_rr.subst_L1_final = rr.subst_L1_final
        self.reduce_result = new_rr

    def _compute_dimensionless_parameter_values(self) -> None:
        """Evaluate the current dimensionless generator values numerically.

        The values are computed from the current generator expressions so they stay
        consistent with any post-processing that relabels/reorders state variables
        and generators. Results are stored in insertion order on
        self.dimensionless_parameter_values.
        """
        values = {}
        subs_num = {}

        for name, val in (self.rate_constant_values or {}).items():
            subs_num[sp.Symbol(name)] = sp.sympify(val)

        for name, val in (self.initial_condition_values or {}).items():
            subs_num[sp.Symbol(name)] = sp.sympify(val)

        species_latex = self.species_latex_names or {}
        for sname in (self.initial_conditions_species or []):
            if sname not in (self.initial_condition_values or {}):
                continue
            latex_name = species_latex.get(sname, sname)
            subs_num[sp.Symbol(f"[{latex_name}]_0")] = sp.sympify(self.initial_condition_values[sname])

        subs_num[sp.Symbol('K_T')] = subs_num.get(sp.Symbol('K_T'), 1.0)

        try:
            exprs_to_scan = list(self.generators_exprs or []) + list(self.nondim_result.get('opt', {}).get('alpha', []))
            for expr in exprs_to_scan:
                for sym in sp.sympify(expr).free_symbols:
                    name = sym.name
                    if name.startswith('K_') and name[2:].isdigit():
                        subs_num[sym] = 1.0
        except Exception:
            pass

        nd = self.nondim_result.get('nd', {})
        for species_name, K_val in (nd.get('k_species_map', {}) or {}).items():
            kval = _eval_numeric_by_name(K_val, subs_num)
            subs_num[sp.Symbol(species_name)] = kval

        kT_expr = nd.get('k_T', None)
        if kT_expr is not None:
            subs_num[sp.Symbol('K_T')] = _eval_numeric_by_name(kT_expr, subs_num)

        if self.generators_syms and self.generators_exprs and len(self.generators_syms) == len(self.generators_exprs):
            for g_sym, expr in zip(self.generators_syms, self.generators_exprs):
                g_name = g_sym.name if isinstance(g_sym, sp.Symbol) else str(g_sym)
                values[g_name] = _eval_numeric_by_name(expr, subs_num)
        elif self.nondim_result.get('opt', {}).get('alpha'):
            for i, val in enumerate(self.nondim_result['opt']['alpha'], start=1):
                values[f'g_{i}'] = _eval_numeric_by_name(val, subs_num)

        self.dimensionless_parameter_values = values

    def _apply_state_variable_ordering(self, species_order: List[str]) -> None:
        old_species = list(self.mass_action_system['species'])
        if species_order == old_species:
            return

        old_index = {name: i for i, name in enumerate(old_species)}
        new_to_old = [old_index[name] for name in species_order]
        old_to_new = {old_index[name]: i for i, name in enumerate(species_order)}

        old_mass = self.mass_action_system
        old_x_dim = list(old_mass['x_syms'])
        old_rhs_dim = sp.Matrix(old_mass['rhs_sym'])

        new_mass = dict(old_mass)
        new_mass['species'] = list(species_order)
        new_mass['species_idx'] = {name: i for i, name in enumerate(species_order)}
        new_mass['S'] = sp.Matrix(old_mass['S'])[new_to_old, :]
        new_mass['x_syms'] = [old_x_dim[i] for i in new_to_old]
        new_mass['rhs_sym'] = sp.Matrix([old_rhs_dim[i] for i in new_to_old])
        self.mass_action_system = new_mass
        self._species_idx = dict(new_mass['species_idx'])
        self.species_map = {name: f"X_{i+1}" for i, name in enumerate(species_order)}

        nd = dict(self.nondim_result.get('nd', {}) or {})
        old_x_nd_syms = list(nd.get('x_nd_syms', []))
        new_x_nd_syms = [_make_symbol_like(sym, f"x_{i+1}", nonnegative_default=True) for i, sym in enumerate(old_x_nd_syms)]

        old_k_map = dict(nd.get('k_species_map', {}) or {})
        rhs_nd_old = sp.Matrix(nd.get('rhs_nd_sym', []))
        state_subs = {old_x_nd_syms[i]: new_x_nd_syms[old_to_new[i]] for i in range(len(old_x_nd_syms))}
        rhs_nd_perm = sp.Matrix([
            rhs_nd_old[i].xreplace(state_subs)
            for i in new_to_old
        ]) if rhs_nd_old else sp.Matrix([])
        Stilde_perm = sp.Matrix(self.nondim_S_sym)[new_to_old, :]
        Vtilde_perm = sp.Matrix([
            _permute_named_symbols(v, old_x_nd_syms, new_x_nd_syms, old_to_new)
            for v in list(sp.Matrix(self.nondim_V_sym))
        ])

        family = dict(getattr(self, 'crn_family', None) or {})
        family_k = dict(family.get('K_family', {}) or {})
        if 'K_species' in family_k:
            K_species_old = family_k['K_species']
            if isinstance(K_species_old, sp.MatrixBase):
                K_species_list = [sp.sympify(K_species_old[i]) for i in range(K_species_old.rows)]
            else:
                K_species_list = [sp.sympify(v) for v in list(K_species_old)]
            family_k['K_species'] = sp.Matrix([K_species_list[i] for i in new_to_old])
            family['K_family'] = family_k
        if isinstance(family.get('K_species'), Mapping):
            family['K_species'] = {name: family['K_species'][name] for name in species_order if name in family['K_species']}

        Stilde_new, Vtilde_new, family_new, g_subs = _relabel_generators_by_first_use_with_subs(Stilde_perm, Vtilde_perm, family)
        self.nondim_S_sym = sp.Matrix(Stilde_new)
        self.nondim_V_sym = sp.Matrix(Vtilde_new)
        self.crn_family = family_new
        self.generators_syms = list(family_new.get('generators', []))
        self.generators_exprs = list(family_new.get('generator_expressions', []))

        nd['x_nd_syms'] = new_x_nd_syms
        nd['k_species_map'] = {name: old_k_map[name] for name in species_order}
        nd['subs_dim_to_nd'] = {
            new_mass['x_syms'][i]: old_k_map[species_order[i]] * new_x_nd_syms[i]
            for i in range(len(species_order))
        }
        nd['rhs_nd_sym'] = rhs_nd_perm
        self.nondim_result['nd'] = nd

        opt = dict(self.nondim_result.get('opt', {}) or {})
        if isinstance(opt.get('K_map'), Mapping):
            opt['K_map'] = {name: opt['K_map'][name] for name in species_order if name in opt['K_map']}
        self.nondim_result['opt'] = opt

        crn_res = dict(self.nondim_result.get('crnnondim_result', {}) or {})
        if '_X' in crn_res:
            crn_res['_X'] = sp.Matrix(new_mass['x_syms'])
        if '_S' in crn_res:
            crn_res['_S'] = sp.Matrix(new_mass['S'])
        if 'nu' in crn_res:
            try:
                nu = sp.Matrix(crn_res['nu'])
                if nu.rows == len(old_species):
                    crn_res['nu'] = nu[new_to_old, :]
            except Exception:
                pass
        fams = list(crn_res.get('families', []) or [])
        if fams:
            fams[0] = family_new
            crn_res['families'] = fams
        self.nondim_result['crnnondim_result'] = crn_res

        self._permute_reduce_result(species_order, old_species, old_x_nd_syms, new_x_nd_syms, g_subs)
        if self.reduce_result is not None and self.reduce_result.reduced_rhs is not None:
            self.reduced_rhs_nd_sym = sp.Matrix(len(self.reduce_result.reduced_rhs), 1, self.reduce_result.reduced_rhs)
        self._set_laurent_output_flags()

    def run_analysis(self):
        """Execute the full analysis pipeline for the configured CRN.

        This method populates the analyser with:
        - The symbolic mass-action system (mass_action_system).
        - Conservation-law basis (conserved_quantities) and solved dependent
          expressions (cons_solve).
        - CRNNondim nondimensionalisation output (nondim_result) and the chosen
          nondimensional system matrices (nondim_S_sym / nondim_V_sym).
        - Optional reduced model data (reduce_result and reduced_rhs_nd_sym).

        Returns
        -------
        None
            Results are stored on the instance.

        Notes
        -----
        If cached_file/cache_directory is configured, CRNNondim results are loaded
        from and saved to pickle to avoid repeating expensive optimisation.
        """
        if hasattr(self, '_cached_latex_generator'):
            del self._cached_latex_generator
        self.mass_action_system = build_mass_action_system(self.reactions_list)
        rate_names = {p.name for p in self.mass_action_system['params']}
        conflicting_names = rate_names.intersection(self.mass_action_system['species'])
        if conflicting_names:
            raise ValueError(f"Rate parameter names must differ from species names: {sorted(conflicting_names)}")
        reserved_names = {name for name in rate_names if name == 'K_T' or re.fullmatch(r'K_\d+', name)}
        if reserved_names:
            raise ValueError(f"Rate parameter names are reserved for scaling factors: {sorted(reserved_names)}")
        if self.verbose:
            print("System parsed")
        self._species_idx = self.mass_action_system.get('species_idx', {s:i for i,s in enumerate(self.mass_action_system['species'])})
        self.species_map = {name: f"X_{i+1}" for i, name in enumerate(self.mass_action_system['species'])}
        self.species_latex_names = {
            **{s: _latex_escape_text(s) for s in self.mass_action_system['species']},
            **self.species_latex_names,
        }
        self.params_map = {p.name: self.rate_constants_latex.get(p.name, p.name) for p in self.mass_action_system['params']}
        
        pinned = {s: sp.Symbol(f"[{self.species_latex_names.get(s, s)}]_0", positive=True)
                  for s in self.initial_conditions_species}

        # Normalise time window tuples: keep units for LaTeX; pass numeric to CRNNondim.
        # By default, set T_min = T_max (evaluate O(1) penalty at the final time).
        T_max_val, T_max_unit = self._normalise_time_tuple(self.T_max, default_val=None)
        _default_T_min = T_max_val if T_max_val is not None else 0.0
        T_min_val, T_min_unit = self._normalise_time_tuple(self.T_min, default_val=_default_T_min)

        # Stash units for the LaTeX generator
        self._T_window = {
            "T_min": {"val": T_min_val, "unit": T_min_unit},
            "T_max": {"val": T_max_val, "unit": T_max_unit},
        }

        # Configure cache path
        if self.cached_file:
            # Use specific file if provided
            pickle_path = Path(self.cached_file)
            if not pickle_path.parent.exists():
                pickle_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            # Default behaviour: Use cache_directory (relative to the working directory if not absolute)
            cache_dir = Path(self.cache_directory)
            if not cache_dir.is_absolute():
                cache_dir = Path.cwd() / cache_dir
            
            cache_dir.mkdir(parents=True, exist_ok=True)
            
            # Create a safe filename from the CRN name
            safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', self.crn_name)
            metric_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.nondim_metric).strip().lower())
            basis_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", self.basis_type.strip().lower())
            pickle_path = cache_dir / f"{safe_name}_{metric_slug}_{basis_slug}_nondim.pkl"

        self._nondim_pickle_path = pickle_path

        if self.dimensionally_consistent_sets is not None and any(
            not isinstance(group, (set, frozenset)) for group in self.dimensionally_consistent_sets
        ):
            raise TypeError("dimensionally_consistent_sets must be a list of sets.")

        # Persist the complete inputs before any presentation-order permutation.
        cache_inputs = (
            self.mass_action_system, tuple(sorted(pinned.items())),
            tuple(sorted((self.rate_constant_values or {}).items())),
            tuple(sorted((self.initial_condition_values or {}).items())),
            T_min_val, T_max_val, tuple(sorted((self.solver_opts or {}).items())),
            self.nondim_metric, self.basis_type,
            None if self.dimensionally_consistent_sets is None else tuple(sorted(
                tuple(sorted(str(s) for s in group)) for group in self.dimensionally_consistent_sets
            )),
        )
        try:
            self._nondim_cache_key = repr(_cache_input_value(cache_inputs))
        except (TypeError, pickle.PickleError, AttributeError):
            self._nondim_cache_key = None
        loaded = False
        if pickle_path.exists():
            try:
                with open(pickle_path, 'rb') as f:
                    data = pickle.load(f)
            except (EOFError, pickle.UnpicklingError):
                data = {}
            if self._nondim_cache_key is not None and isinstance(data, dict) and data.get('cache_key') == self._nondim_cache_key:
                self.nondim_result = data['res_nd']
                self.nondim_S_sym = data['nondim_S_sym']
                self.nondim_V_sym = data['nondim_V_sym']
                self.crn_family = data['crn_family']
                self.generators_syms = data['generators_syms']
                self.generators_exprs = data['generators_exprs']
                loaded = True

        if not loaded:
            # Execute analysis
            self.nondim_result = auto_nondimensionalise(
                self.mass_action_system,
                pinned=pinned,
                T_min=T_min_val,
                T_max=T_max_val,
                rate_constant_values=self.rate_constant_values,
                initial_condition_values=self.initial_condition_values,
                solver_opts=self.solver_opts,
                basis_type=self.basis_type,
                nondim_metric=self.nondim_metric,
                dimensionally_consistent_sets=self.dimensionally_consistent_sets,
                n_jobs=self.n_jobs,
            )
            from . import analyse_results as _analyse_results
            
            crn_res = self.nondim_result.get("crnnondim_result")
            pairs = _analyse_results(crn_res, verbose=False)
            
            if pairs:
                # Directly assign to self attributes
                self.nondim_S_sym, self.nondim_V_sym = pairs[0]
                self.crn_family = self.nondim_result.get("crnnondim_result", {}).get("families", [None])[0]
                self.generators_syms  = list(self.crn_family.get("generators", [])) if self.crn_family else []
                self.generators_exprs = list(self.crn_family.get("generator_expressions", [])) if self.crn_family else []
            else:
                # Handle case with no valid nondimensionalisation results
                self.nondim_S_sym, self.nondim_V_sym = sp.Matrix([]), sp.Matrix([])

            self._write_current_nondim_pickle()

        self._set_laurent_output_flags()

        if self.verbose:
            print("Non-dimensionalisation complete")
        # --- Gather nondim pieces ---
        nd = self.nondim_result.get('nd', {})
        x_syms_nd = list(nd.get('x_nd_syms', []))
        K_map_expr = nd.get('k_species_map', {})   # {species_name: K(species)}
        kT_expr = nd.get('k_T', None)

        numeric_data_complete = (
            self.initial_condition_values is not None
            and all(p.name in (self.rate_constant_values or {}) for p in self.mass_action_system['params'])
            and all(name in self.initial_condition_values for name in self.mass_action_system['species'])
        )
        # --- Numeric substitution dict from user data ---
        subs_num = {}
        # rate constants
        for name, val in (self.rate_constant_values or {}).items():
            subs_num[sp.Symbol(name)] = sp.sympify(val)
        # initial totals (if generator expressions use them)
        for name, val in (self.initial_condition_values or {}).items():
            subs_num[sp.Symbol(name)] = sp.sympify(val)
        # also map pinned symbols like [\mathrm{Name}]_0 to numeric initial totals
        species_latex = self.species_latex_names or {}
        for sname in (self.initial_conditions_species or []):
            if sname not in (self.initial_condition_values or {}):
                continue
            X0 = (self.initial_condition_values or {})[sname]
            latex_name = species_latex.get(sname, sname)
            pinned_sym = sp.Symbol(f"[{latex_name}]_0")
            subs_num[pinned_sym] = sp.sympify(X0)

        # Replace scaling symbols K_T, k_T, and any K_i with numeric 1.0 to ensure numeric evaluation
        subs_num[sp.Symbol('K_T')] = subs_num.get(sp.Symbol('K_T'), 1.0)
        # Scan generator expressions for K_i symbols
        try:
            _exprs_to_scan = list(self.generators_exprs or []) + list(self.nondim_result.get('opt', {}).get('alpha', []))
            for _ex in _exprs_to_scan:
                for _sym in sp.sympify(_ex).free_symbols:
                    n = _sym.name
                    if n.startswith('K_') and n[2:].isdigit():
                        subs_num[_sym] = 1.0
        except Exception:
            pass

        # --- Evaluate K_map and k_T numerically (if they appear in g_i expressions) ---
        K_map_num = {}
        for species_name, K_val in ((K_map_expr or {}).items() if numeric_data_complete else []):
            kval = _eval_numeric_by_name(K_val, subs_num)
            K_map_num[species_name] = kval
            subs_num[sp.Symbol(species_name)] = kval  # keep subs_num consistent

        if numeric_data_complete and kT_expr is not None:
            kT_num = _eval_numeric_by_name(kT_expr, subs_num)
            subs_num[sp.Symbol('K_T')] = kT_num

        # --- Numeric g_i: prefer CRNNondim family generators; fall back to opt['alpha'] ---
        # 1) Build name -> value using generator expressions (or opt['alpha'] as fallback)
        name_to_val = {}
        if numeric_data_complete and self.generators_syms and self.generators_exprs and len(self.generators_syms) == len(self.generators_exprs):
            for g_sym, expr in zip(self.generators_syms, self.generators_exprs):
                name_to_val[(g_sym.name if isinstance(g_sym, sp.Symbol) else str(g_sym)).replace('_','')] = _eval_numeric_by_name(expr, subs_num)
        elif numeric_data_complete and self.nondim_result.get('opt', {}).get('alpha'):
            for i, val in enumerate(self.nondim_result['opt']['alpha'], start=1):
                name_to_val[f"g{i}"] = _eval_numeric_by_name(val, subs_num)

        # 2) Collect the exact generator symbols that appear in S̃ and Ṽ
        g_syms_used = set()
        for s in self.nondim_S_sym.free_symbols:
            if s.name.replace('_','').startswith('g'):
                g_syms_used.add(s)
        V_flat = sp.Matrix(self.nondim_V_sym)
        for v in V_flat:
            for s in sp.sympify(v).free_symbols:
                if s.name.replace('_','').startswith('g'):
                    g_syms_used.add(s)

        # 3) Build param_values using the exact symbol objects, matched by name
        g_val_map = {
            s: sp.nsimplify(name_to_val[s.name.replace('_','')])
            for s in g_syms_used
            if s.name.replace('_','') in name_to_val
        }

        # --- Nondimensional initial conditions: x_nd = X_dim / K(species) ---
        ic_nd = {} if numeric_data_complete else None
        if numeric_data_complete and self.initial_condition_values and K_map_expr and x_syms_nd:
            species_list = self.mass_action_system.get('species', [])
            X_syms_dim = self.mass_action_system.get('x_syms', [])
            missing_x0 = [name for name in species_list if name not in self.initial_condition_values]
            if missing_x0:
                raise ValueError(f"initial_condition_values is missing entries for species: {missing_x0}")
            for name, X_dim, x_nd in zip(species_list, X_syms_dim, x_syms_nd):
                X0 = self.initial_condition_values[name]
                K  = K_map_num[name]
                ic_nd[x_nd] = float(sp.N(sp.sympify(X0))) / K
                if ic_nd[x_nd] == 1.0:
                    ic_nd[x_nd] = 1
                if ic_nd[x_nd] == 0.0:
                    ic_nd[x_nd] = 0
        # --- Call reduce_crn with numeric params + ICs ---
        S_tilde = self.nondim_S_sym
        Vmat = sp.Matrix(self.nondim_V_sym)  # ensure Matrix
        if Vmat.cols == 1:
            V_tilde = [Vmat[i, 0] for i in range(Vmat.rows)]
        elif Vmat.rows == 1:
            V_tilde = [Vmat[0, j] for j in range(Vmat.cols)]
        else:
            # If ever a full matrix, flatten in column-major order
            V_tilde = [Vmat[i, j] for j in range(Vmat.cols) for i in range(Vmat.rows)]
        x_syms_reduce = [sp.Symbol(sym.name) for sym in self.nondim_result.get('nd', {}).get('x_nd_syms', [])]
        if not x_syms_reduce:
            x_syms_reduce = sorted(
                {sp.Symbol(s.name) for v in V_tilde for s in sp.sympify(v).free_symbols if s.name.startswith('x_')},
                key=lambda s: int(s.name.split('_')[1])
            )
        if ic_nd is not None:
            ic_nd = {next((xs for xs in x_syms_reduce if xs.name == sym.name), sym): val
                     for sym, val in ic_nd.items()}
        
        # Calculate keep_indices from keep_species names
        keep_indices = []
        if self.keep_species:
            missing_keep = [kv for kv in self.keep_species if kv not in self._species_idx]
            if missing_keep:
                raise ValueError(f"keep_species contains names not found in the system species list: {missing_keep}")
            for kv in self.keep_species:
                if kv in self._species_idx:
                    keep_indices.append(self._species_idx[kv])
        keep_indices = list(set(keep_indices))
        # Time scaling for Magnitude-based reduction metrics (t_nd = t_dim / K_T)
        K_T_num = float(sp.N(subs_num.get(sp.Symbol('K_T'), 1.0)))
        self.reduce_result = reduce_crn(
            x_symbols=x_syms_reduce,
            keep_indices=keep_indices,
            v_expressions=V_tilde,
            param_values=g_val_map,
            S=S_tilde,
            initial_conditions=ic_nd,
            method=self.reduction_method,
            nondim_metric=self.nondim_metric,
            mintime_dim=T_min_val,
            maxtime_dim=T_max_val,
            K_T=K_T_num,
            solver_opts=self.solver_opts,
            verbose=False,
        )
        requested_species_order = self._normalise_requested_species_order()
        if requested_species_order is not None:
            self._apply_state_variable_ordering(requested_species_order)
        self._refresh_conservation_outputs()

        if numeric_data_complete:
            self._compute_dimensionless_parameter_values()
        else:
            self.dimensionless_parameter_values = {}

        if self.verbose:
            print("Model reduction complete")

    def _get_dependent_species(self) -> Optional[List[str]]:
        """Select dependent species for conservation-law solving.

        The dependent species are the complement of keep_species (if provided),
        subject to the constraint that the chosen dependent columns yield a full-rank
        submatrix of the conservation matrix.

        Returns
        -------
        list of str or None
            Species names to eliminate (dependent variables), or None to let the solver
            choose a default pivot set.
        """
        if self.conserved_quantities['num_conserved'] == 0: return None
        all_species = set(self.mass_action_system['species'])
        if self.keep_species is None: return None
        
        keep_species = set(self.keep_species)
        if not keep_species.issubset(all_species): raise ValueError("keep_species contains names not in the model.")
        
        dependent = sorted(list(all_species - keep_species))
        
        # Verify that the chosen dependent species form a valid basis
        vecs = self.conserved_quantities['integer_vectors']
        rows = [sp.Matrix(v).T for v in vecs]
        C_mat = sp.Matrix.vstack(*rows) if rows else sp.zeros(0, len(self.mass_action_system['species']))
        if len(dependent) != C_mat.rows: return None # Fallback to default if counts don't match
        if C_mat.rows > 0:
            dep_idx = [self._species_idx[s] for s in dependent]
            if sp.Matrix(C_mat[:, dep_idx]).rank() != C_mat.rows: return None # Fallback if matrix is singular
        return dependent

    def _get_nondim_dep_exprs(self):
        """Compute dependent-variable expressions in nondimensional coordinates.

        This converts the dependent expressions obtained from solving conservation laws
        in dimensional variables into expressions in the nondimensional free variables
        y_i and scaling constants.

        Returns
        -------
        dict
            Mapping from dependent species name to a SymPy expression in y_i and
            scaling symbols.
        """
        dep_exprs_nd = {}
        free_names, dep_names = self.cons_solve['free'], self.cons_solve['dependent']
        if not dep_names:
            return dep_exprs_nd

        # Use y_i for free variables in the expression.  This mapping is identical
        # for every dependent species, so construct it once for the whole system.
        y_syms = [sp.Symbol(f"y_{i+1}", nonnegative=True) for i in range(len(free_names))]
        subs_Xfree_to_Ky = {}
        for i, free_name in enumerate(free_names):
            x_free_sym = self.mass_action_system['x_syms'][self._species_idx[free_name]]
            k_free_sym = self.nondim_result['nd']['k_species_map'][free_name]
            subs_Xfree_to_Ky[x_free_sym] = k_free_sym * y_syms[i]

        for dep_name in dep_names:
            expr_dim = self.cons_solve['exprs'][dep_name]

            # Substitute X_free = K_free * y_i into the dimensional expression.
            expr_dim_in_y = expr_dim.xreplace(subs_Xfree_to_Ky)
            
            # Divide by K_dep to get the non-dimensional expression x_dep
            k_dep_sym = self.nondim_result['nd']['k_species_map'][dep_name]
            expr_nd = sp.simplify(expr_dim_in_y / k_dep_sym)
            dep_exprs_nd[dep_name] = expr_nd
            
        return dep_exprs_nd

    def _generate_subsection_content(self) -> str:
        r"""Generate LaTeX subsection content for this CRN.

        Parameters
        ----------

        Returns
        -------
        str
            LaTeX string containing a \subsection{...} header and the analysis
            sections for this CRN (species, reactions, dimensional model,
            nondimensionalisation, and reduction).
        """
        # Cache the generator instance for reuse.
        if not hasattr(self, '_cached_latex_generator'):
            self._cached_latex_generator = _LatexGenerator(self)
        generator = self._cached_latex_generator
        
        crn_title = str(self.crn_name)
        subtitle_parts = []
        if self.model_name: subtitle_parts.append(str(self.model_name))
        subtitle = " ".join(subtitle_parts) if subtitle_parts else ""
        full_title = _latex_escape_text(f"{crn_title} ({subtitle})" if subtitle else crn_title)
        
        sections = [
            f"\n\\subsection{{{full_title}}}\n",
            generator._gen_species_section(),
            generator._gen_reactions_section(),
            generator._gen_typical_section(), 
            generator._gen_dimensional_model_section(),
            generator._gen_nondim_analysis_section(),
            generator._gen_conservation_and_reduction_section(),
        ]
        
        return "".join(sections)

    def export_preprocessed_model(self, output_dir: Union[str, Path]) -> Path:
        """Export computed preprocessing artifacts for this model to a pickle file.

        The exported pickle contains the full set of symbolic and numeric objects
        produced by run_analysis. In particular, it includes the selected
        nondimensionalised system, the conservation-law reduction result, and a
        SymPy representation of the reduced right-hand side.
        Unpicklable solver options (such as lambda callbacks) are omitted and
        their keys recorded in solver_opts_omitted; re-supply them for a new solve.

        Parameters
        ----------
        output_dir : str or pathlib.Path
            Directory to write the exported pickle into. The directory is created
            if it does not already exist.

        Returns
        -------
        pathlib.Path
            Path to the written pickle file
            <crn_name>_<nondim_metric>_<basis_type>_<method>_preprocessed.pkl inside output_dir.

        Raises
        ------
        RuntimeError
            If run_analysis has not been executed on this instance.
        TypeError
            If output_dir is not a path-like object.
        """
        if self.mass_action_system is None or self.nondim_result is None:
            raise RuntimeError(
                "run_analysis must be executed before exporting preprocessing artifacts."
            )

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        name = self.crn_name or self.model_name
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
        metric_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.nondim_metric).strip().lower())
        basis_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.basis_type).strip().lower())
        method_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.reduction_method).strip().lower())
        pkl_path = out_path / f"{safe_name}_{metric_slug}_{basis_slug}_{method_slug}_preprocessed.pkl"

        reduce_result = getattr(self, "reduce_result", None)

        # LHS variables: full nondimensional state vector, and the reduced model state vector.
        full_state_syms = list(self.nondim_result.get("nd", {}).get("x_nd_syms", []))
        model_state_syms = list(getattr(reduce_result, "kept_symbols", []) or [])

        # If no reduction was produced, treat the "model variables" as the full set.
        if reduce_result is None:
            model_state_syms = full_state_syms

        # Robust subset check by symbol name (handles distinct Symbol objects with same name).
        if full_state_syms:
            full_names = {s.name for s in full_state_syms}
            model_names = {s.name for s in model_state_syms}
            if not model_names.issubset(full_names):
                raise RuntimeError(
                    "Reduced model variables are not a subset of full nondimensional variables."
                )
        solver_opts = dict(self.solver_opts) if isinstance(self.solver_opts, Mapping) else self.solver_opts
        omitted_solver_opts = []
        if isinstance(solver_opts, dict):
            for key, value in list(solver_opts.items()):
                try:
                    pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                except (pickle.PickleError, TypeError, AttributeError):
                    omitted_solver_opts.append(key)
                    del solver_opts[key]

        payload = {
            # --- Inputs / configuration ---
            "crn_name": self.crn_name,
            "model_name": self.model_name,
            "reactions": self.reactions_list,
            "species_latex_names": dict(self.species_latex_names or {}),
            "species_descriptions": dict(self.species_descriptions or {}),
            "keep_species": list(self.keep_species) if self.keep_species is not None else None,
            "rate_constants_latex": dict(self.rate_constants_latex or {}),
            "rate_constant_values": dict(self.rate_constant_values or {}) if self.rate_constant_values is not None else None,
            "rate_constant_units": dict(self.rate_constant_units or {}) if self.rate_constant_units is not None else None,
            "initial_condition_values": dict(self.initial_condition_values or {}) if self.initial_condition_values is not None else None,
            "initial_condition_units": dict(self.initial_condition_units or {}) if self.initial_condition_units is not None else None,
            "initial_conditions_species": list(self.initial_conditions_species or []),
            "T_min": self.T_min,
            "T_max": self.T_max,
            "solver_opts": solver_opts,
            "reduction_method": self.reduction_method,
            "nondim_metric": self.nondim_metric,
            "dimensionally_consistent_sets": self.dimensionally_consistent_sets,

            # --- Derived / computed artifacts ---
            "mass_action_system": self.mass_action_system,
            "nondim_result": self.nondim_result,
            "nondim_S_sym": self.nondim_S_sym,
            "nondim_V_sym": self.nondim_V_sym,
            "crn_family": getattr(self, "crn_family", None),
            "generators_syms": getattr(self, "generators_syms", None),
            "generators_exprs": getattr(self, "generators_exprs", None),
            "conserved_quantities": self.conserved_quantities,
            "cons_solve": self.cons_solve,
            "reduce_result": reduce_result,
            "reduced_rhs_nd_sym": self.reduced_rhs_nd_sym,
            "species_map": dict(self.species_map or {}),
            "params_map": dict(self.params_map or {}),
            "T_window": getattr(self, "_T_window", None),
            "lhs_full_nd": full_state_syms,
            "lhs_model_nd": model_state_syms,
            "lhs_eliminated_nd": list(getattr(reduce_result, "eliminated_symbols", []) or []) if reduce_result else None,
            "hatS": getattr(reduce_result, "S_reduced", None) if reduce_result else None,
            "hatV": getattr(reduce_result, "V_sub_reduced", None) if reduce_result else None,
        }

        if omitted_solver_opts:
            payload["solver_opts_omitted"] = omitted_solver_opts
        serialized = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        with open(pkl_path, "wb") as f:
            f.write(serialized)

        return pkl_path
