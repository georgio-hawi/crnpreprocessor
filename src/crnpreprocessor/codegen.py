from pathlib import Path
from contextvars import ContextVar
import sympy as sp
from .latex_generator import LatexGenerator
import re
import keyword
import unicodedata

# Pre-compiled regexes for latex_to_python_expression
_INV_G_RE = re.compile(r"g_\{(\d+)\}\^\{-1\}")
_INV_G_RE_SHORT = re.compile(r"g_\{(\d+)\}\^\-1")
_FRAC_INV_G_RE = re.compile(r"\\frac\{1\}\{g_\{(\d+)\}\}")
_G_RE = re.compile(r"g_\{(\d+)\}")
_Y_RE = re.compile(r"y_\{(\d+)\}")
_H_RE = re.compile(r"h_\{(\d+)\}")
_POW_RE = re.compile(r"(INV_g_\d+|g_\d+|y_\d+|h_\d+)\^\{(-?\d+)\}")
_POW_RE_SHORT = re.compile(r"(INV_g_\d+|g_\d+|y_\d+|h_\d+)\^(-?\d+)")

_TOKEN_RE = re.compile(r"INV_g_\d+|g_\d+|y_\d+|h_\d+|(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?|\*\*|[()+*/-]")
_FACTOR_SORT_KEY_OVERRIDE = ContextVar("_FACTOR_SORT_KEY_OVERRIDE", default=None)
# --------------------------------------------------------------------------- #

def _safe_name(name: str) -> str:
    """Sanitise a string for filesystem-friendly naming.

    Parameters
    ----------
    name : str
        Input string.

    Returns
    -------
    str
        Sanitised name with whitespace trimmed and non [A-Za-z0-9._-] characters
        replaced by underscores.
    """
    return re.sub(r'[^A-Za-z0-9._-]+', '_', name.strip())

def sanitise_name(name: str) -> str:
    """Sanitise a string to a valid Python identifier-like token.

    Parameters
    ----------
    name : str
        Input name.

    Returns
    -------
    str
        String containing only alphanumerics and underscores, with a non-empty
        fallback. The result is intended for code-generation contexts.
    """
    s = ''.join(ch if (ch.isalnum() or ch=='_') else '_' for ch in str(name).strip())
    if not s: s = 'v'
    if s[0].isdigit(): s = 'v_' + s
    return s


def latex_escape_underscore(latex: str) -> str:
    r"""Escape underscores for LaTeX math/text contexts.

    Parameters
    ----------
    latex : str
        Input string.

    Returns
    -------
    str
        String with _ replaced by \_.
    """
    return re.sub(r'(?<!\\)_', r'\\_', latex)

def _subs_by_name(expr, subs_map):
    expr = sp.sympify(expr)
    if not subs_map:
        return expr
    name_map = {str(k): sp.sympify(v) for k, v in dict(subs_map).items()}
    xrep = {s: name_map[str(s)] for s in expr.free_symbols if str(s) in name_map}
    return expr.xreplace(xrep) if xrep else expr

def generate_hatV_y_rows(analyser):
    r"""Generate LaTeX rows for the substituted reaction vector \hat{V}(\mathbf{y}).

    Parameters
    ----------
    analyser : CRNAnalyser
        Analysed CRN instance with conservation-law solution and nondimensional data.

    Returns
    -------
    list of str or None
        LaTeX strings (one per reaction rate) expressed in terms of the free
        variables y_i. Returns None if the required analysis artifacts
        are not available.
    """
    try:
        lg = getattr(analyser, '_cached_latex_generator', None)
        if lg is None:
            lg = LatexGenerator(analyser)
            
        result = getattr(analyser, "reduce_result", None)
        if result is None or result.V_sub_full is None:
            return None
        y_map = {sp.Symbol(f"x_{idx+1}"): sp.Symbol(f"y_{i+1}") for i, idx in enumerate(result.kept_indices)}
        v_vec_y = sp.Matrix([_subs_by_name(result.V_sub_full[i], y_map) for i in range(result.V_sub_full.rows)])
        rows = [lg._latex_no_frac(v_vec_y[i]) for i in range(v_vec_y.rows)]
        return rows if rows else None
    except Exception:
        return None

def generate_h_def_rows(analyser):
    r"""Generate LaTeX rows for eliminated-variable aliases h_i(\mathbf{y})."""
    try:
        lg = getattr(analyser, '_cached_latex_generator', None)
        if lg is None:
            lg = LatexGenerator(analyser)

        result = getattr(analyser, "reduce_result", None)
        if result is None or not getattr(result, "eliminated_indices", None):
            return None
        y_map = {sp.Symbol(f"x_{idx+1}"): sp.Symbol(f"y_{i+1}") for i, idx in enumerate(result.kept_indices)}
        rows = [lg._latex_no_frac(_subs_by_name(result.xE_exprs[i], y_map)) for i in range(len(result.eliminated_indices))]
        return rows if rows else None
    except Exception:
        return None

def generate_hatV_y_h_rows(analyser):
    r"""Generate LaTeX rows for \hat{V}(\mathbf{y}) using h_i aliases where possible."""
    try:
        lg = getattr(analyser, '_cached_latex_generator', None)
        if lg is None:
            lg = LatexGenerator(analyser)

        result = getattr(analyser, "reduce_result", None)
        v_src = getattr(analyser, "nondim_V_sym", None)
        if result is None or v_src is None or not getattr(result, "eliminated_indices", None):
            return None
        yh_map = {sp.Symbol(f"x_{idx+1}"): sp.Symbol(f"y_{i+1}") for i, idx in enumerate(result.kept_indices)}
        yh_map.update({sp.Symbol(f"x_{idx+1}"): sp.Symbol(f"h_{i+1}") for i, idx in enumerate(result.eliminated_indices)})
        v_src = sp.Matrix(v_src)
        v_vec_yh = sp.Matrix([_subs_by_name(v_src[i], yh_map) for i in range(v_src.rows)])
        rows = [lg._latex_no_frac(v_vec_yh[i]) for i in range(v_vec_yh.rows)]
        return rows if rows else None
    except Exception:
        return None
    
def latex_to_python_expression(row: str, use_power_negative_exponents: bool = False) -> str:
    """Convert a restricted LaTeX expression into a Python expression string.

    This converter is designed for the limited LaTeX produced by the report/code
    pipeline. It tokenises variables of the form g_<n>, INV_g_<n>, y_<n>,
    h_<n>, integers, and simple parentheses/+/- operators, then reconstructs a
    Python string with explicit multiplication where required.

    Parameters
    ----------
    row : str
        LaTeX fragment representing a single expression.
    use_power_negative_exponents : bool, optional
        If True, negative powers are emitted as **(-n) instead of reciprocal
        divisions. The default uses reciprocal notation for Polynomial output.

    Returns
    -------
    str
        Python expression string suitable for embedding into generated code.

    Notes
    -----
    This is not a general LaTeX parser; it intentionally supports only the subset
    used by this package's LaTeX generator.
    """
    s = row.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"(\mathbf{y})", "")
    s = re.sub(r"\s+", " ", s).strip()
    
    # Use pre-compiled regexes
    if use_power_negative_exponents:
        s = _FRAC_INV_G_RE.sub(r"g_{\1}^{-1}", s)
    else:
        s = _INV_G_RE.sub(r"INV_g_\1", s)
        s = _INV_G_RE_SHORT.sub(r"INV_g_\1", s)
    s = _G_RE.sub(r"g_\1", s)
    s = _Y_RE.sub(r"y_\1", s)
    s = _H_RE.sub(r"h_\1", s)

    def _pow_repl(match):
        base, exp = match.group(1), match.group(2)
        if use_power_negative_exponents and exp.startswith("-"):
            return f"{base}**({exp})"
        return f"{base}**{exp}"

    s = re.sub(r"\^\{(-?\d+/\d+)\}", r"**(\1)", s)
    s = _POW_RE.sub(_pow_repl, s)
    s = _POW_RE_SHORT.sub(_pow_repl, s)
    s = re.sub(r"\^\{(-?\d+)\}", r"**(\1)", s)
    s = re.sub(r"\^(-?\d+)", r"**(\1)", s)

    tokens = _TOKEN_RE.findall(s)

    def _is_atom(tok: str) -> bool:
        """Check whether a token can end an operand in implicit multiplication.

        Parameters
        ----------
        tok : str
            Token emitted by the LaTeX tokenizer.

        Returns
        -------
        bool
            True if tok is a closing parenthesis or an identifier/number token
            that behaves like an atomic operand.
        """
        return tok == ")" or re.fullmatch(r"(INV_g_\d+|g_\d+|y_\d+|h_\d+|(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?)", tok) is not None

    def _is_start(tok: str) -> bool:
        """Check whether a token can start an operand in implicit multiplication.

        Parameters
        ----------
        tok : str
            Token emitted by the LaTeX tokenizer.

        Returns
        -------
        bool
            True if tok is an opening parenthesis or an identifier/number token
            that behaves like an atomic operand.
        """
        return tok == "(" or re.fullmatch(r"(INV_g_\d+|g_\d+|y_\d+|h_\d+|(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?)", tok) is not None

    out = []
    for tok in tokens:
        if out and _is_atom(out[-1]) and _is_start(tok):
            out.append("*")
        out.append(tok)

    res = ""
    prev = None
    for tok in out:
        if tok == "(":
            res += "("
        elif tok == ")":
            res += ")"
        elif tok in ("*", "/"):
            res += f" {tok} "
        elif tok in ("+", "-"):
            if prev is None or prev in ("(", "+", "-", "*"):
                res += tok
            else:
                res += f" {tok} "
        else:
            if tok.startswith("INV_g_"):
                idx = tok.split("_")[-1]
                res += f"(1 / g_{idx})"
            else:
                res += tok
        prev = tok

    res = re.sub(r"\s+", " ", res).strip()
    return res

def format_expression(expr, use_power_negative_exponents: bool = False):
    """Format a SymPy expression as deterministic, readable Python source.

    The formatter targets code generation. It produces a stable string
    representation by:
    - Converting symbols to their .name.
    - Rendering powers, products, and sums with consistent parentheses.
    - Ordering multiplicative and additive terms using a heuristic that keeps
      numeric coefficients and parameters before state variables.

    Parameters
    ----------
    expr : sympy.Expr
        Expression to format.
    use_power_negative_exponents : bool, optional
        If True, negative powers are emitted as base**(-n). The default keeps the
        reciprocal form used by Polynomial outputs.

    Returns
    -------
    str
        Python expression string.
    """
    expr = sp.sympify(expr)
    # 1. Handle Symbols
    if isinstance(expr, sp.Symbol):
        name = expr.name
        # [Species]_0 -> Species_0
        m = re.match(r'^\[(.+)\]_0$', name)
        if m:
            inner = m.group(1).replace(r'\mathrm', '').replace('{','').replace('}','').replace(r'\_', '_').strip()
            return f"{sanitise_name(inner)}_0"
        # k_1 -> k1, k_{-1} -> km1
        m_k = re.match(r'^k_?\{?(-?\d+)\}?$', name)
        if m_k:
            d = m_k.group(1)
            return f"km{d[1:]}" if d.startswith('-') else f"k{d}"
        if name == 'K_T': return 'K_T'
        return sanitise_name(name)

    # 2. Handle Numbers
    if expr.is_Number:
        if expr.is_Integer: return str(expr)
        f = float(expr)
        if f.is_integer(): return str(int(f))
        return str(f)

    # 3. Handle Powers (base**exp)
    if isinstance(expr, sp.Pow):
        b_s = format_expression(expr.base, use_power_negative_exponents=use_power_negative_exponents)
        e_s = format_expression(expr.exp, use_power_negative_exponents=use_power_negative_exponents)
        if expr.exp.is_Add or expr.exp.is_Mul or expr.exp.is_Pow:
            e_s = f"({e_s})"
        
        # x**-1 -> 1/x
        if expr.exp.is_negative:
            pos_exp = -expr.exp
            pe_s = format_expression(pos_exp, use_power_negative_exponents=use_power_negative_exponents)
            if pos_exp.is_Add or pos_exp.is_Mul or pos_exp.is_Pow:
                pe_s = f"({pe_s})"
            if use_power_negative_exponents:
                if expr.base.is_Add or expr.base.is_Mul or expr.base.is_Pow or expr.base.is_negative:
                    b_s = f"({b_s})"
                return f"{b_s}**(-{pe_s})"
            # Handle 1/x
            if pos_exp == 1:
                if ' ' in b_s or '*' in b_s or '/' in b_s: return f"1 / ({b_s})"
                return f"1/{b_s}"
            
            # Handle 1/x^n
            if expr.base.is_Add or expr.base.is_Mul or expr.base.is_Pow or expr.base.is_negative: return f"1 / ({b_s})**{pe_s}"
            return f"1 / {b_s}**{pe_s}"
            
        if expr.base.is_Add or expr.base.is_Mul or expr.base.is_Pow or expr.base.is_negative: b_s = f"({b_s})"
        return f"{b_s}**{e_s}"

    # 4. Handle Multiplication
    if isinstance(expr, sp.Mul):
        c, rest = expr.as_coeff_Mul()
        
        num_factors = []
        den_factors = []
        
        def categorize(arg):
            if use_power_negative_exponents:
                num_factors.append(arg)
            elif isinstance(arg, sp.Pow) and arg.exp.is_negative:
                if arg.exp == -1:
                    den_factors.append(arg.base)
                else:
                    den_factors.append(sp.Pow(arg.base, -arg.exp))
            else:
                num_factors.append(arg)

        for arg in sp.Mul.make_args(rest):
            categorize(arg)
            
        if c != 1 and c != -1:
            num_factors.insert(0, c)
        
        def sort_key(s):
            # Numbers first, then every parameter/scale factor, then state variables.
            # SymPy's canonical order is not a model-semantic order, so do not infer
            # "parameter" from a hard-coded prefix such as k or g.
            s = str(s).strip()
            if re.fullmatch(r"[+-]?(?:\d+(?:/\d+)?|\d*\.\d+)(?:[eE][+-]?\d+)?", s):
                return (-1, 0, 0, s)

            atom = s.split("**", 1)[0]
            state_match = re.fullmatch(r"(xi|[Xxyh])_?(\d+)(?:_CM)?", atom)
            if state_match:
                # h_i aliases follow the independent state coordinates; indices are
                # numeric, so x_2 precedes x_10.
                alias_priority = 1 if state_match.group(1) == "h" else 0
                return (2, alias_priority, int(state_match.group(2)), s)

            if s.startswith("(") and s.endswith(")"):
                return (3, 0, 0, s)

            # Any remaining symbolic factor is a parameter/constant/scale.  Sort by
            # its first numeric subscript when present, then by name for stability.
            digits = re.findall(r"\d+", atom)
            index = int(digits[0]) if digits else 10**9
            return (0, 0, index, s)

        def to_str(t):
             value = format_expression(t, use_power_negative_exponents=use_power_negative_exponents) if not isinstance(t, (int, float, sp.Number)) else str(t)
             return f"({value})" if isinstance(t, sp.Add) else value

        factor_sort_key = _FACTOR_SORT_KEY_OVERRIDE.get() or sort_key
        num_parts = [to_str(f) for f in num_factors]
        num_parts.sort(key=factor_sort_key)
        
        den_parts = [to_str(f) for f in den_factors]
        den_parts.sort(key=factor_sort_key)
        
        num_str = " * ".join(num_parts)
        if not num_str: num_str = "1"
        
        den_str = " * ".join(den_parts)
        
        res = num_str
        if den_factors:
            if len(den_factors) > 1 or den_factors[0].is_Mul or "/" in den_str: den_str = f"({den_str})"
            if len(num_factors) > 1: res = f"({res})"
            res = f"{res} / {den_str}"
            
        if c == -1:
            if res == "1":
                return "-1"
            return f"-{res}"

        return res

    # 5. Handle Addition (Sorting by Rate Constant Index)
    if isinstance(expr, sp.Add):
        terms = list(expr.args)
        
        def term_sort(t):
            s = format_expression(t, use_power_negative_exponents=use_power_negative_exponents)
            # Check for leading minus
            is_neg = 1 if (s.startswith('-')) else 0
            # Sort by string content (usually rate constant first)
            # Prefer positive terms first
            # Break ties with k index
            m = re.search(r'\b(km?|k_)(\d+)', s)
            rc_idx = 9999
            if m: rc_idx = int(m.group(2))
            
            return (is_neg, rc_idx, s)
            
        terms.sort(key=term_sort)
        
        res = []
        for i, t in enumerate(terms):
            s = format_expression(t, use_power_negative_exponents=use_power_negative_exponents)
            
            # Cleanup leading signs
            if s.startswith("-1 * "):
                s = s[5:]
                op = "- "
            elif s.startswith("-"):
                s = s[1:].strip()
                op = "- "
            else:
                op = "+ "
                
            if i == 0:
                if op == "- ": res.append("-" + s)
                else: res.append(s)
            else:
                res.append(op + s)
                
        return " ".join(res)

    return str(expr)


def _generator_factor_sort_key(text: str):
    """Order factors in dimensionless ``g_i`` definitions."""
    text = str(text)
    is_km = "k_{-" in text or "km" in text
    is_k = text.startswith("k") and "K" not in text and "init" not in text
    is_init = "init" in text or "_0" in text
    is_K = text.startswith("K") and "init" not in text
    is_g = text.startswith("g")
    is_var = text.startswith("X") or text.startswith("x") or text.startswith("y")

    priority = 10
    if is_k or is_km:
        priority = 0
    elif is_init:
        priority = 1
    elif is_K:
        priority = 2
    elif is_g:
        priority = 3
    elif is_var:
        priority = 4

    if priority == 0:
        digits = re.findall(r"\d+", text)
        number = int(digits[0]) if digits else 0
        is_reverse = 1 if ("m" in text or "-" in text) else 0
        return (priority, number, is_reverse, text)
    if priority == 3:
        match = re.findall(r"g_?(\d+)", text)
        index = int(match[0]) if match else 0
        return (priority, index, text)
    if priority == 4:
        match = re.findall(r"_(\d+)", text)
        index = int(match[0]) if match else 0
        return (priority, index, text)
    return (priority, text)


def _compact_generator_mul_div(text: str, expr) -> str:
    """Restore the compact ``*``/``/`` display used by reduced-code writers."""
    compact = text.replace(" * ", "*").replace(" / ", "/")

    # The spaced formatter wraps a multi-factor numerator before division.  The
    # compact form omits these parentheses because multiplication and division
    # have the same precedence. Remove only that formatter-added outer pair.
    numerator, denominator = sp.fraction(sp.sympify(expr))
    if denominator != 1 and isinstance(numerator, sp.Mul):
        if not any(isinstance(factor, sp.Add) for factor in sp.Mul.make_args(numerator)):
            if compact.startswith("("):
                depth = 0
                for index, char in enumerate(compact):
                    if char == "(":
                        depth += 1
                    elif char == ")":
                        depth -= 1
                        if depth == 0:
                            if index + 1 < len(compact) and compact[index + 1] == "/":
                                compact = compact[1:index] + compact[index + 1:]
                            break
    return compact


def format_generator_expression(
    expr,
    use_power_negative_exponents: bool = False,
    *,
    compact_mul_div: bool = False,
):
    """Format a ``g_i``/time-scale expression without affecting model vectors."""
    token = _FACTOR_SORT_KEY_OVERRIDE.set(_generator_factor_sort_key)
    try:
        rendered = format_expression(
            expr,
            use_power_negative_exponents=use_power_negative_exponents,
        )
    finally:
        _FACTOR_SORT_KEY_OVERRIDE.reset(token)
    if compact_mul_div:
        return _compact_generator_mul_div(rendered, expr)
    return rendered


def py_list_repr(lst):
    """Create a Python list literal from a list of strings.

    Backslashes are doubled so that the resulting Python source contains the same
    literal backslashes when interpreted (useful for embedding LaTeX strings).

    Parameters
    ----------
    lst : sequence of str
        Strings to include in the list literal.

    Returns
    -------
    str
        Python list literal, e.g. "['a', 'b']".
    """
    items = []
    for x in lst:
        items.append(repr(x))
    return "[" + ", ".join(items) + "]"

def _has_complete_numeric_inputs(analyser):
    rates = analyser.rate_constant_values or {}
    initial = analyser.initial_condition_values
    sd = analyser.mass_action_system
    return (initial is not None
            and all(p.name in rates for p in sd['params'])
            and all(s in initial for s in sd['species']))


def _validate_generated_names(analyser):
    """Reject identifiers that collide in the emitted Python namespace."""
    sd = analyser.mass_action_system
    reserved = set("""
        np solve_ivp plt distinctipy float len range list enumerate __builtins__ __debug__
        _S LABELS_full species_units FULL_COLOURS T_max T_unit X0
        rhs_matrix_full rhs_expanded_full simulate_full LABELS_preprocessed
        PREPROCESSED_TO_FULL_IDX K_T t_max hat_S Y0 rhs_matrix_preprocessed
        simulate_preprocessed sol_full sol_preprocessed t X V dXdt y hat_V
    """.split())
    reserved.update(f"{prefix}_{i+1}" for prefix in ("X", "y", "h")
                    for i in range(len(sd['species'])))
    reserved.update(str(g).replace('{', '').replace('}', '')
                    for g in getattr(analyser, 'generators_syms', []))
    names = [(f"rate parameter {p.name!r}", format_expression(p)) for p in sd['params']]
    names.extend((f"initial concentration of {s!r}", f"{sanitise_name(s)}_0")
                 for s in sd['species'])
    used = {}
    for source, identifier in names:
        canonical = unicodedata.normalize('NFKC', identifier)
        if (not identifier.isidentifier() or keyword.iskeyword(canonical)
                or canonical in reserved or format_expression(sp.Symbol(identifier)) != identifier):
            raise ValueError(f"Cannot generate Python: {source} uses unsupported or reserved identifier {identifier!r}.")
        if canonical in used:
            raise ValueError(f"Cannot generate Python: {source} and {used[canonical]} both use identifier {identifier!r}.")
        used[canonical] = source


def write_python_code(analyser):
    """Generate a runnable Python script for simulating the full and reduced models.

    The generated script includes:
    - Parameter and initial-condition definitions.
    - Functions for the full model RHS and (if available) a reduced model RHS.
    - Example integration using scipy.integrate.solve_ivp and simple plotting.

    Parameters
    ----------
    analyser : CRNAnalyser
        Fully analysed CRN instance (after CRNAnalyser.run_analysis).

    Returns
    -------
    str
        Python source code for the combined simulation script.

    Raises
    ------
    ValueError
        If numeric inputs are incomplete, or formatted rate/initial-condition
        names collide with each other or with generated identifiers or keywords.
    """
    if not _has_complete_numeric_inputs(analyser):
        raise ValueError('Simulation code requires numeric values for every rate constant and initial condition.')
    _validate_generated_names(analyser)
    sd = analyser.mass_action_system
    species = sd['species']; n = len(species); m = sd['S'].shape[1]
    # Keep generated Python in reciprocal/division form even when LaTeX uses Laurent powers.
    use_power_neg = False
    
    T_max_val = analyser._T_window["T_max"]["val"] or 150
    T_unit = analyser._T_window["T_max"]["unit"] or ""
    pinned_names = {
        sp.Symbol(f"[{(analyser.species_latex_names or {}).get(name, name)}]_0"):
        sp.Symbol(f"{sanitise_name(name)}_0")
        for name in (analyser.initial_conditions_species or [])
    }
    
    # K Params Order
    k_params = [p.name for p in sd['params']]
    k_indices = set()
    for kp in k_params:
        digits = re.findall(r'\d+', kp)
        if digits: k_indices.add(int(digits[0]))
    k_order = []
    for idx in sorted(list(k_indices)):
        fwd, rev = f"k{idx}", f"km{idx}"
        real_fwd = next((p for p in k_params if f"k{idx}" == p or f"k_{{{idx}}}" == p), None)
        real_rev = next((p for p in k_params if f"km{idx}" == p or f"k_{{-{idx}}}" == p or f"k_{-idx}" == p), None)
        if real_fwd: k_order.append(real_fwd)
        if real_rev: k_order.append(real_rev)

    if not k_order:
        meta_order = list((getattr(analyser, 'rate_constants_latex', None) or {}).keys())
        if not meta_order:
            meta_order = list((getattr(analyser, 'rate_constant_values', None) or {}).keys())
        k_order = [k for k in meta_order if k in k_params] or list(k_params)
    k_order.extend(k for k in k_params if k not in k_order)

    lines = []
    lines.append(f"# Combined Full & Preprocessed Models for {analyser.crn_name}")
    lines.append("import numpy as np")
    lines.append("from scipy.integrate import solve_ivp")
    lines.append("import matplotlib.pyplot as plt")
    if len(species) >= 20:
        lines.append("from distinctipy import distinctipy")
    lines.append("")
    
    lines.append("## ==============================================================================")
    lines.append("## SHARED PARAMETERS")
    lines.append("## ==============================================================================")
    lines.append("# Stoichiometric Matrix")
    lines.append("_S = np.array([")
    for i in range(n):
        row_str = ", ".join(str(int(sd['S'][i, j])) for j in range(m))
        lines.append(f"    [{row_str}],")
    lines.append("], dtype=float)")
    lines.append("")
    
    lines.append("# Kinetic parameters")
    _k_vals = analyser.rate_constant_values or {}
    for kname in k_order:
        std_name = format_expression(sp.Symbol(kname))
        val = _k_vals.get(kname, 1.0)
        lines.append(f"{std_name} = {float(val)}")
    lines.append("")
    
    lines.append("# Dimensional initial concentrations")
    _ic_vals = analyser.initial_condition_values or {}
    for s in species:
        val = _ic_vals.get(s, 0.0)
        lines.append(f"{sanitise_name(s)}_0 = {val}") 
    lines.append("")
    
    lines.append("## ==============================================================================")
    lines.append("## FULL DIMENSIONAL MODEL")
    lines.append("## ==============================================================================")
    
    labels_full = []
    units_map = analyser.initial_condition_units or {}
    units_list = []
    for s in species:
        lname = analyser.species_latex_names.get(s, s).replace('$', '')
        lname = latex_escape_underscore(lname)  # Escape only unescaped underscores
        labels_full.append(f"$[{lname}]$")
        u = units_map.get(s, "")
        units_list.append(u)
    
    lines.append(f"LABELS_full = {py_list_repr(labels_full)}")
    lines.append(f"species_units = {py_list_repr(units_list)}")
    if len(labels_full) <= 10:
        lines.append("FULL_COLOURS = [f'C{i}' for i in range(len(LABELS_full))]")
    elif len(labels_full) <= 20:
        lines.append("FULL_COLOURS = list(plt.get_cmap('tab20').colors[:len(LABELS_full)])")
    else:
        lines.append(f"FULL_COLOURS = distinctipy.get_colors(len(LABELS_full), exclude_colors=[(1, 1, 1)], rng=0)")
    lines.append(f"T_max = {T_max_val}")
    lines.append(f"T_unit = {T_unit!r}")
    lines.append("")
    
    lines.append("# Default initial condition vector for the full model")
    lines.append("X0 = np.array([")
    for s in species:
        lines.append(f"    {sanitise_name(s)}_0,")
    lines.append("], dtype=float)")
    lines.append("")
    
    lines.append("def rhs_matrix_full(t, X):")
    for i in range(n):
        lines.append(f"    X_{i+1} = X[{i}]")
    lines.append(f"    V = np.zeros(({m},), dtype=float)")
    
    for j, v_expr in enumerate(sd['V']):
        sub_map = {}
        for idx, x_sym in enumerate(sd['x_syms']):
            sub_map[x_sym] = sp.Symbol(f"X_{idx+1}")
        v_py = format_expression(v_expr.xreplace(sub_map))
        lines.append(f"    V[{j}] = {v_py}")
    lines.append("    return _S.dot(V)")
    lines.append("")
    
    lines.append("def rhs_expanded_full(t, X):")
    for i in range(n):
        lines.append(f"    X_{i+1} = X[{i}]")
    lines.append(f"    dXdt = np.zeros(({n},), dtype=float)")
    
    # Build expanded RHS with deterministic monomial order (reaction/V order)
    # This matches: dXdt = S * V, emitting terms in increasing reaction index
    S_mat = sd['S']
    # Precompute V monomial strings with X_i symbols substituted
    sub_map = {x_sym: sp.Symbol(f"X_{idx+1}") for idx, x_sym in enumerate(sd['x_syms'])}
    V_strs = [format_expression(v_expr.xreplace(sub_map)) for v_expr in sd['V']]
    for i in range(n):
        parts = []
        for j in range(m):
            cij = int(S_mat[i, j])
            if cij == 0:
                continue
            term = V_strs[j]
            if abs(cij) != 1:
                term = f"{abs(cij)} * {term}"
            if not parts:
                parts.append(f"- {term}" if cij < 0 else term)
            else:
                parts.append(f"- {term}" if cij < 0 else f"+ {term}")
        rhs = ' '.join(parts) if parts else '0.0'
        lines.append(f"    dXdt[{i}] = {rhs}")
    lines.append("    return dXdt")
    lines.append("")
    
    lines.append("def simulate_full(t_span=(0.0, T_max), Xinit=None, method='Radau', plot=True, rtol=1e-9, atol=1e-12):")
    lines.append("    X0_eff = np.asarray(Xinit, dtype=float) if Xinit is not None else X0")
    lines.append("    sol = solve_ivp(rhs_matrix_full, t_span, X0_eff, dense_output=True, method=method, rtol=rtol, atol=atol)")
    lines.append("    if plot:")
    lines.append("        plt.figure(figsize=(10, 6))")
    lines.append("        for i, name in enumerate(LABELS_full):")
    lines.append("            plt.plot(sol.t, sol.y[i], label=f'{LABELS_full[i]} ({species_units[i]})' if species_units[i] else LABELS_full[i], color=FULL_COLOURS[i])")
    lines.append("            plt.xlabel(f'$T$ ({T_unit})' if T_unit else '$T$')")
    lines.append("            plt.ylabel('$X_i$')")
    lines.append(f"        plt.title({('Full Model Simulation: ' + analyser.crn_name)!r})")
    lines.append("        plt.grid(False)")
    lines.append("        plt.legend(fontsize='small', ncol=2)")
    lines.append("        plt.show()")
    lines.append("    return sol")
    lines.append("")
    
    lines.append("## ==============================================================================")
    lines.append("## PREPROCESSED NON-DIMENSIONAL MODEL")
    lines.append("## ==============================================================================")
    
    # Use kept_indices to determine labels for Y
    kept_indices = analyser.reduce_result.kept_indices
    labels_red = []
    for i, idx in enumerate(kept_indices):
        s = species[idx]
        lname = latex_escape_underscore(analyser.species_latex_names.get(s, s).replace('$', ''))
        labels_red.append(f"$y_{{{i+1}}}$ (${lname}$)")
        
    lines.append(f"LABELS_preprocessed = {py_list_repr(labels_red)}")
    lines.append("")
    lines.append("# Map each reduced-model variable to the corresponding full-model species index")
    lines.append(f"PREPROCESSED_TO_FULL_IDX = {repr([int(idx) for idx in kept_indices])}")
    lines.append("")
    
    # K_T from family definition
    fam = getattr(analyser, 'crn_family', None)
    kt_expr = None
    if fam and 'K_family' in fam and 'K_T' in fam['K_family']:
        kt_expr = fam['K_family']['K_T']
    
    if kt_expr is None:
        kt_expr = analyser.nondim_result['nd']['k_T']
        
    kt_str = format_generator_expression(_subs_by_name(kt_expr, pinned_names), use_power_negative_exponents=use_power_neg)
    lines.append(f"K_T = {kt_str}")
    lines.append("t_max = T_max/ K_T")
    lines.append("")
    
    gen_syms = getattr(analyser, "generators_syms", [])
    gen_exprs = getattr(analyser, "generators_exprs", [])
    for gs, ge in zip(gen_syms, gen_exprs):
        g_name = str(gs).replace('{', '').replace('}', '') 
        lines.append(f"{g_name} = {format_generator_expression(_subs_by_name(ge, pinned_names), use_power_negative_exponents=use_power_neg)}")
    lines.append("")
    
    s_red = analyser.reduce_result.S_reduced
    lines.append("# Preprocessed Stoichiometric Matrix hat_S")
    lines.append("hat_S = np.array([")
    for i in range(s_red.rows):
        row_elems = []
        for j in range(s_red.cols):
            row_elems.append(format_expression(s_red[i, j], use_power_negative_exponents=use_power_neg))
        if i!=s_red.rows-1:
            lines.append(f"    [{', '.join(row_elems)}],")
        else:
            lines.append(f"    [{', '.join(row_elems)}]")
    lines.append(f"], dtype=float).reshape(0, {m})" if not s_red.rows else "], dtype=float)")
    lines.append("")
    
    scale_values = dict(analyser.rate_constant_values or {})
    scale_values.update({
        sp.Symbol(f"[{(analyser.species_latex_names or {}).get(s, s)}]_0"): val
        for s, val in analyser.initial_condition_values.items()
    })
    lines.append("Y0 = np.array([")
    for i, idx in enumerate(kept_indices):
        s_name = species[idx]
        scale = analyser.nondim_result['nd']['k_species_map'][s_name]
        scale_py = format_generator_expression(_subs_by_name(scale, pinned_names))
        initial_value = sp.sympify(analyser.initial_condition_values[s_name])
        scale_value = _subs_by_name(scale, scale_values)
        if initial_value.is_zero:
            out_val = 0.0
        elif sp.simplify(initial_value - scale_value).is_zero:
            out_val = 1.0
        else:
            out_val = f"{sanitise_name(s_name)}_0 / ({scale_py})"
        if i!=len(kept_indices)-1:
            lines.append(f"    {out_val}, # y_{i+1} (x_{idx+1})")
        else:
            lines.append(f"    {out_val}  # y_{i+1} (x_{idx+1})")
    lines.append("], dtype=float)")
    lines.append("")
    
    method_slug = _safe_name(str(getattr(analyser, "reduction_method", "Magnitude")).strip().lower())
    metric_slug = _safe_name(str(getattr(analyser, "nondim_metric", "deviation")).strip().lower())

    lines.append(f"def rhs_matrix_preprocessed(t, y):")
    # y unpacking
    unpack_strs = [f"y_{i+1}" for i in range(len(kept_indices))]
    if unpack_strs:
        lines.append(f"    {', '.join(unpack_strs)}{',' if len(unpack_strs) == 1 else ''} = y")

    rr = getattr(analyser, "reduce_result", None)
    has_eliminated = rr is not None and bool(getattr(rr, "eliminated_indices", None))
    h_rows = generate_h_def_rows(analyser) if has_eliminated else None
    use_h_aliases = h_rows is not None
    if use_h_aliases:
        for i, row in enumerate(h_rows):
            lines.append(f"    h_{i+1} = {latex_to_python_expression(row, use_power_negative_exponents=use_power_neg)}")
    lines.append(f"    hat_V = np.zeros({m},dtype=float)")

    # Reduced \hat{V}(y) rows: generate via LatexGenerator
    tex_rows = generate_hatV_y_h_rows(analyser) if use_h_aliases else generate_hatV_y_rows(analyser)

    if tex_rows is not None and len(tex_rows) == m:
        for j, row in enumerate(tex_rows):
            lines.append(f"    hat_V[{j}] = {latex_to_python_expression(row, use_power_negative_exponents=use_power_neg)}")
    else:
        # Fallback: build from SymPy directly
        if rr is not None and getattr(rr, "V_sub_full", None) is not None:
            y_map = {sp.Symbol(f"x_{idx+1}"): sp.Symbol(f"y_{i+1}") for i, idx in enumerate(rr.kept_indices)}
            v_vec_y = sp.Matrix([_subs_by_name(rr.V_sub_full[i], y_map) for i in range(rr.V_sub_full.rows)])
            for j in range(min(m, v_vec_y.rows)):
                lines.append(f"    hat_V[{j}] = {format_expression(v_vec_y[j], use_power_negative_exponents=use_power_neg)}")
    lines.append("    return hat_S.dot(hat_V)")
    lines.append("")
    
    lines.append(f"def simulate_preprocessed(t_span=(0, t_max), Yinit=None, method='Radau', plot=True, rtol=1e-9, atol=1e-12):")
    lines.append("    Y0_eff = np.asarray(Yinit, dtype=float) if Yinit is not None else Y0")
    lines.append(f"    sol = solve_ivp(rhs_matrix_preprocessed, t_span, Y0_eff, dense_output=True, method=method, rtol=rtol, atol=atol)")
    lines.append("    if plot:")
    lines.append("        plt.figure(figsize=(10, 6))")
    lines.append("        for i, name in enumerate(LABELS_preprocessed):")
    lines.append("            plt.plot(sol.t, sol.y[i], label=name, color=FULL_COLOURS[PREPROCESSED_TO_FULL_IDX[i]])")
    lines.append("            plt.xlabel('$t$')")
    lines.append("            plt.ylabel('$y_i$')")
    lines.append(f"        plt.title({('Preprocessed Model Simulation: ' + analyser.crn_name)!r})")
    lines.append("        plt.grid(False)")
    lines.append("        plt.legend(fontsize='small', ncol=2)")
    lines.append("        plt.show()")
    lines.append("    return sol")
    lines.append("")
    
    lines.append("## ==============================================================================")
    lines.append("## MAIN EXECUTION")
    lines.append("## ==============================================================================")
    lines.append("sol_full = simulate_full()")
    lines.append(f"sol_preprocessed = simulate_preprocessed()")

    return "\n".join(lines)

def write_codegen_artifacts(analyser, outdir):
    """Write python code and any auxiliary artifacts for a processed analyser.

    Parameters
    ----------
    analyser : CRNAnalyser
        CRN analyser containing completed preprocessing results.
    outdir : str or path-like
        Output directory to write artifacts.

    Returns
    -------
    None
        Files are written under outdir. The generated Python file name
        includes the nondimensionalisation metric, basis type, and reduction method.
    """
    if not _has_complete_numeric_inputs(analyser):
        import warnings
        warnings.warn("Simulation code was not generated: numeric rate constants and initial conditions are required.", stacklevel=2)
        return
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    base = _safe_name(getattr(analyser, "crn_name", "model"))
    model = _safe_name(getattr(analyser, "model_name", None) or "model")

    metric_slug = _safe_name(str(getattr(analyser, "nondim_metric", "deviation")).strip().lower())
    basis_slug = _safe_name(str(getattr(analyser, "basis_type", "Polynomial")).strip().lower())
    method_slug = _safe_name(str(getattr(analyser, "reduction_method", "Magnitude")).strip().lower())

    # Generate code directly from analyser outputs
    py_combined = write_python_code(analyser)
    generated_path = out / f"{base or model}_{metric_slug}_{basis_slug}_{method_slug}_preprocessed_code.py"
    generated_path.write_text(py_combined, encoding="utf-8")