import sympy as sp
import re
import math
from decimal import Decimal

def _latex_escape_text(value: str) -> str:
    """Escape text-mode LaTeX special characters."""
    repl = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "{": r"\{", "}": r"\}", "$": r"\$", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(repl.get(ch, ch) for ch in str(value))


def _join_latex_product(parts):
    """Join factors without merging adjacent TeX control words and letters."""
    result = ""
    for part in parts:
        if re.search(r"\\[A-Za-z]+$", result) and re.match(r"[A-Za-z]", part):
            result += "{}"
        result += part
    return result


def _subs_by_name(expr, subs_map):
    expr = sp.sympify(expr)
    if not subs_map:
        return expr
    name_map = {str(k): sp.sympify(v) for k, v in dict(subs_map).items()}
    xrep = {s: name_map[str(s)] for s in expr.free_symbols if str(s) in name_map}
    return expr.xreplace(xrep) if xrep else expr

_G_LATEX_FACTOR_RE = re.compile(r"^g_\{(\d+)\}(?:\^\{[^{}]+\})?$")

def _split_top_level_latex_product(s: str):
    parts, buf, depth = [], [], 0
    for ch in s:
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth = max(depth - 1, 0)
            buf.append(ch)
        elif ch == " " and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    part = "".join(buf).strip()
    if part:
        parts.append(part)
    return parts

def _sort_g_factors_in_latex_product(s: str) -> str:
    parts = _split_top_level_latex_product(s)
    matches = [_G_LATEX_FACTOR_RE.match(p) for p in parts]
    g_parts = [(int(m.group(1)), p) for m, p in zip(matches, parts) if m]
    if len(g_parts) < 2:
        return s
    sorted_g = [p for _, p in sorted(g_parts, key=lambda item: item[0])]
    it = iter(sorted_g)
    return " ".join(next(it) if m else p for m, p in zip(matches, parts))

def _read_latex_group(s: str, start: int):
    if start >= len(s) or s[start] != "{":
        return None, start
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1:i], i + 1
    return None, start

def _sort_generator_denominators_in_fractions(s: str) -> str:
    out, i = [], 0
    while True:
        j = s.find(r"\frac", i)
        if j == -1:
            out.append(s[i:])
            break
        out.append(s[i:j])
        num, k = _read_latex_group(s, j + len(r"\frac"))
        if num is None:
            out.append(s[j:])
            break
        den, end = _read_latex_group(s, k)
        if den is None:
            out.append(s[j:])
            break
        num = _sort_generator_denominators_in_fractions(num)
        den = _sort_g_factors_in_latex_product(_sort_generator_denominators_in_fractions(den))
        out.append(rf"\frac{{{num}}}{{{den}}}")
        i = end
    return "".join(out)

class LatexGenerator:
    """Generate LaTeX report sections from an analyser.CRNAnalyser.

    The generator reads analysis results (species, reactions, conservation laws,
    nondimensionalisation output, etc.) from the provided analyser instance and
    produces LaTeX strings suitable for inclusion in a larger document.

    Parameters
    ----------
    analyser : CRNAnalyser
        Analysed CRN instance providing the required data fields.

    Notes
    -----
    This class focuses on producing subsections/sections. Higher-level document
    wrapping is handled elsewhere (see pipeline).
    """
    def __init__(self, analyser):
        """Initialise a generator bound to a specific analyser.

        Parameters
        ----------
        analyser : CRNAnalyser
            Instance containing parsed CRN structure and analysis outputs used for LaTeX
            generation.
        """
        self.analyser = analyser
        # Create a clean label for the CRN (e.g., 'biomd0000000009')
        self.crn_label = re.sub(r'[^a-zA-Z0-9]', '', self.analyser.crn_name.lower().replace(' ', ''))
        self.crn_name_tex = _latex_escape_text(self.analyser.crn_name)
        # Generate y symbols based on the number of free variables determined by the analysis
        self.y_syms = [sp.Symbol(f"y_{i+1}") for i in range(len(self.analyser.cons_solve['free']))]
        self.symbol_name_map = self._create_symbol_name_map()
        self._use_laurent_output_conventions = bool(getattr(self.analyser, "_use_laurent_output_conventions", False))

    def _format_index_set(self, n: int) -> str:
        """Format an integer index set for LaTeX.

        Parameters
        ----------
        n : int
            Size of the set.

        Returns
        -------
        str
            LaTeX string representing {1, ..., n} with special-casing for n <= 0
            (empty set) and small n.
        """
        if not isinstance(n, int) or n <= 0:
            return r"\emptyset"
        if n == 1:
            return r"\set{1}"
        elif n == 2:
            return r"\set{1,2}"
        else:  # n > 2
            return fr"\set{{1, \dots, {n}}}"

    def _make_table_rows(self, items, cols=3):
        r"""Render table rows for a fixed-width tabular layout.

        Parameters
        ----------
        items : sequence
            Sequence of row items where each element is itself a sequence of fields
            (e.g., [name, description]). All items are assumed to have the same
            width.
        cols : int, optional
            Number of items to place per LaTeX table row.

        Returns
        -------
        str
            LaTeX rows joined by newlines, with a trailing \hline. Returns an empty
            string when items is empty.
        """
        rows = []
        if not items: return ""
        # Determine width of a single item (e.g., 2 for Species, 3 for Params)
        item_width = len(items[0])
        
        for i in range(0, len(items), cols):
            chunk = items[i:i+cols]
            row_items = [item for sublist in chunk for item in sublist]
            
            # Dynamic padding: adds correct number of empty cells if row is incomplete
            missing_items = cols - len(chunk)
            if missing_items > 0:
                row_items.extend([""] * (missing_items * item_width))
                
            rows.append(" & ".join(row_items) + r" \\")
        return "\n".join(rows) + "\n\\hline"
    
    def _fmt_time_scalar(self, val, unit: str) -> str:
        """Format a scalar time value with an optional unit for LaTeX.

        Parameters
        ----------
        val : object
            Value to insert (typically a number).
        unit : str
            Unit name without math delimiters (e.g., "min").

        Returns
        -------
        str
            LaTeX snippet such as "100\\mathrm{~min}". If unit is empty, returns
            str(val) without a unit suffix.
        """
        unit = (unit or "").strip()
        return (f"{val}\\mathrm{{~{unit}}}" if unit else f"{val}")

    def _create_symbol_name_map(self):
        """Create a SymPy-to-LaTeX name mapping for report printing.

        Returns
        -------
        dict
            Mapping from SymPy symbols used in the analysis to their preferred LaTeX
            names (species, parameters, scaling constants, conserved quantities, and
            reduced variables).
        """
        mass_action_system = self.analyser.mass_action_system
        # Map dimensional species X_i -> Custom Name
        x_syms_dim = {sym: self.analyser.species_latex_names.get(name, name) for name, sym in zip(mass_action_system['species'], mass_action_system['x_syms'])}
        
        # Map non-dimensional species x_i -> x_{i}
        x_nd_syms_list = self.analyser.nondim_result['nd']['x_nd_syms']
        x_syms_nondim = {sym: f"x_{{{i+1}}}" for i, sym in enumerate(x_nd_syms_list)}
        
        # Map rate constants k_i -> k_{i} or custom latex
        p_syms = {sym: self.analyser.rate_constants_latex.get(name, name) for name, sym in zip([p.name for p in mass_action_system['params']], mass_action_system['params'])}
        
        # Map scaling factors K_i -> [Name]_0
        k_sym_map = self.analyser.nondim_result['nd']['k_species_map']
        k_syms = {}
        for s in self.analyser.initial_conditions_species:
            init_cond_sym_str = f"[{self.analyser.species_latex_names.get(s, s)}]_0"
            # K_i -> [Name]_0
            k_syms[k_sym_map[s]] = init_cond_sym_str
            # Ensure the [Name]_0 symbol itself prints verbatim if encountered
            k_syms[sp.Symbol(init_cond_sym_str)] = init_cond_sym_str

        # Map conservation constants c_i -> c_{i}
        c_syms = {c: c.name.replace('_', '_{') + '}' for c in self.analyser.cons_solve['constants_syms']}
        
        # Map reduced variables y_i -> y_{i}
        y_syms_map = {s: f"y_{{{i+1}}}" for i, s in enumerate(self.y_syms)}
        
        # Map generators g_i -> g_{i}
        g_syms = {}
        gens = getattr(self.analyser, "generators_syms", [])
        for i, g in enumerate(gens, start=1):
            g_syms[g] = f"g_{{{i}}}"

        return {**x_syms_dim, **x_syms_nondim, **p_syms, **k_syms, **c_syms, **y_syms_map, **g_syms}
        
    def _latex(self, expr, **kwargs):
        """Convert a SymPy expression to LaTeX with CRN-specific formatting.

        This wraps sympy.latex while enforcing a deterministic term ordering for
        common CRN expressions (e.g., grouping rate constants and species variables).

        Parameters
        ----------
        expr : sympy.Expr
            Expression to convert.
        **kwargs
            Additional keyword arguments forwarded to sympy.latex.

        Returns
        -------
        str
            LaTeX string for expr.
        """
        # Custom sorting for Add to group positive and negative terms
        if isinstance(expr, sp.Add):
            def term_sort_key(term):
                # Extract all k factors and X factors for sorting
                k_factors = []
                x_factors = []
                for factor in sp.Mul.make_args(term):
                    if factor.is_number:
                        continue
                    elif hasattr(factor, 'name'):
                        if factor.name.startswith('k'):
                            k_factors.append(factor.name)
                        elif factor.name.startswith('X_'):
                            try:
                                # Handle case where it might be a power
                                x_num = int(factor.name.split('_')[1])
                                x_factors.append(x_num)
                            except (ValueError, IndexError):
                                # If parsing fails, just use string representation
                                x_factors.append(str(factor))
                
                # Sort k factors and X factors
                k_factors.sort()
                x_factors.sort(key=lambda x: x if isinstance(x, int) else 999)
                
                # Create tuple for sorting: (k_factors, x_factors, sign)
                is_neg = bool(term.could_extract_minus_sign())
                return (tuple(k_factors), tuple(x_factors), is_neg)

            is_dim_ode = any(s.name.startswith('X_') for s in expr.free_symbols)
            if is_dim_ode:
                try:
                    args = sorted(expr.args, key=term_sort_key)
                except (TypeError, AttributeError):
                    # Fallback for very complex terms that might resist sorting
                    args = expr.args
            else: 
                args = sorted(expr.args, key=lambda t: (len(t.free_symbols), str(t)))
            expr = sp.Add(*args, evaluate=False)

        # Custom sorting for Mul
        if isinstance(expr, sp.Mul):
            def sort_key(term):
                s_term = str(term)
                if term.is_number:
                    return (0, 0, 0, s_term)  # Numbers first

                # Handle powers by classifying their base.
                base_term = term.base if term.is_Pow else term
                s_term = str(base_term)
                if base_term.is_Add:
                    return (4, 0, 0, s_term)  # Parenthesised expressions last

                # State coordinates are the only factors that follow parameters.
                state_match = re.fullmatch(r"(xi|[Xxyh])_?(\d+)(?:_CM)?", s_term)
                if state_match:
                    alias_priority = 1 if state_match.group(1) == "h" else 0
                    return (3, alias_priority, int(state_match.group(2)), s_term)

                # Initial-condition/scale symbols remain after kinetic parameters,
                # but before state variables.
                latex_name = self.symbol_name_map.get(base_term, s_term)
                if str(latex_name).startswith('K_') or str(latex_name).startswith('['):
                    digits = re.findall(r'\d+', str(latex_name))
                    return (2, int(digits[0]) if digits else 10**9, 0, str(latex_name))

                # Every other symbol is a parameter/constant.  This deliberately
                # avoids hard-coding k/g/beta/etc. and uses natural subscript order.
                digits = re.findall(r'\d+', s_term)
                return (1, int(digits[0]) if digits else 10**9, 0, s_term)
            
            try: 
                expr = sp.Mul(*sorted(expr.args, key=sort_key), evaluate=False)
            except (TypeError, KeyError): 
                pass

        # Preserve the explicitly constructed factor order for products.
        default_settings = {
            'symbol_names': self.symbol_name_map,
            'mul_symbol': ' ',
            'order': 'none' if isinstance(expr, sp.Mul) else 'lex',
        }
        default_settings.update(kwargs)
        s = sp.latex(expr, **default_settings)
        
        # Post-process for negative fractional exponents like ^{-1.0} to ^{-1}
        s = s.replace('^{-1.0}', '^{-1}')
        return s

    def _latex_no_frac(self, expr) -> str:
        """Convert a SymPy expression to LaTeX without using \\frac.

        This printer is used in the conservation/reduction section where a compact
        one-line representation is preferred. Denominators are expressed via negative
        powers (e.g., a/b becomes a b^{-1}).

        Parameters
        ----------
        expr : sympy.Expr
            Expression to convert.

        Returns
        -------
        str
            LaTeX string with fractions avoided and selected symbol names normalised
            (e.g., x_1 -> x_{1}).
        """
        expr = sp.sympify(expr)

        if expr.is_Add:
            # Sort terms: Constants/Params (0) < y_i (1) < x_i (2)
            def sort_key(term):
                fs = term.free_symbols
                # Check presence of y or x variables
                has_y = any(s.name.startswith('y') for s in fs)
                has_x = any(s.name.startswith('x') for s in fs)
                
                priority = 0
                idx = 0
                
                # Helper to extract index from name like x_11 or x11
                def get_idx(name, prefix):
                    # name is already a string passed from s.name
                    if name.startswith(prefix + '_'):
                        part = name.split('_')[1]
                    elif name.startswith(prefix):
                        part = name[len(prefix):]
                    else:
                        return 999
                    
                    if part.isdigit(): return int(part)
                    return 999
                
                if has_y:
                    # Variable Group 1: y
                    idx = min(get_idx(s.name, 'y') for s in fs if s.name.startswith('y'))
                    return (1, 1, idx)
                elif has_x:
                    # Variable Group 2: x
                    idx = min(get_idx(s.name, 'x') for s in fs if s.name.startswith('x'))
                    return (1, 2, idx)
                else:
                    # Constant Group 0
                    # Sort by Sign (Pos=0 < Neg=1), then Type (Num=0 < Param=1), then Index
                    coeff, _ = term.as_coeff_mul()
                    is_neg = (coeff < 0)
                    sign_priority = 1 if is_neg else 0
                    
                    is_num = not fs
                    type_priority = 0 if is_num else 1
                    
                    idx = 0
                    if not is_num:
                        g_syms = [s for s in fs if s.name.startswith('g')]
                        if g_syms:
                            idx = min(get_idx(s.name, 'g') for s in g_syms)
                        else:
                            idx = 999
                    
                    return (0, sign_priority, type_priority, idx)
                
            terms = sorted(expr.args, key=sort_key)
            
            result = ""
            for i, term in enumerate(terms):
                term_str = self._latex_no_frac(term)
                if i == 0:
                    result += term_str
                else:
                    if term_str.startswith("-"):
                        result += " - " + term_str[1:]
                    else:
                        result += " + " + term_str
            return result

        elif expr.is_Mul:
            coeff, args = expr.as_coeff_mul()
            
            # Start building factors list
            factors = []
            
            # Handle Coefficient
            if coeff != 1:
                if coeff == -1:
                    factors.append("-")
                else:
                    # Format coefficient (rational or float)
                    if coeff.is_Rational and coeff.q != 1:
                        # Convert 1/q to q^{-1}
                        p_str = str(abs(coeff.p)) if abs(coeff.p) != 1 else ""
                        q_str = f"{coeff.q}^{{-1}}"
                        if coeff < 0: factors.append("-")
                        if p_str: factors.append(p_str)
                        factors.append(q_str)
                    else:
                        factors.append(str(coeff))

            # Sort args: Parameters < Variables
            def mul_sort_key(t):
                # Unwrap power base
                atom = t.base if t.is_Pow else t
                
                # Group 3: Parenthesized expressions (Add) - Last
                if atom.is_Add:
                    return (3, 0, 0)
                
                # Group 1: Variables (x, y) - Numeric sort
                if hasattr(atom, 'name'):
                    name = atom.name
                    if self._use_laurent_output_conventions:
                        m_g = re.match(r'^g_?(\d+)$', name)
                        if m_g:
                            return (0, int(m_g.group(1)), "")
                    # Match dimensional/non-dimensional state coordinates.
                    m = re.match(r'^(xi|[Xxy])_?(\d+)(?:_CM)?$', name)
                    if m:
                        idx = int(m.group(2))
                        return (1, idx, 0)
                    # Match h_1, h1 and place h_i after the state factors.
                    m_h = re.match(r'^h_?(\d+)$', name)
                    if m_h:
                        idx = int(m_h.group(1))
                        return (2, idx, 0)

                # Group 0: Parameters/Constants - Numeric sort based on first number found
                s_t = str(t)
                m_param = re.search(r'(\d+)', s_t)
                if m_param:
                    return (0, int(m_param.group(1)), s_t)
                
                return (0, 999, s_t)

            sorted_args = sorted(args, key=mul_sort_key)

            for term in sorted_args:
                if term.is_Pow and term.exp.is_negative:
                    base = term.base
                    exp = -term.exp
                    base_str = self._latex_no_frac(base)
                    # Wrap complex bases
                    if term.base.is_Add or term.base.is_Mul: 
                         base_str = f"({base_str})"
                    
                    if exp == 1:
                        factors.append(f"{base_str}^{{-1}}")
                    else:
                        factors.append(f"{base_str}^{{-{self._latex_no_frac(exp)}}}")
                elif term.is_Add:
                    factors.append(f"\\left( {self._latex_no_frac(term)} \\right)")
                else:
                    factors.append(self._latex_no_frac(term))

            # Filter empty strings
            factors = [f for f in factors if f]
            
            # Remove "1" if it's redundant (e.g. 1 * x -> x)
            if len(factors) > 1 and "1" in factors:
                factors = [f for f in factors if f != "1"]
                if not factors: factors = ["1"] 

            final_str = " ".join(factors)
            if not final_str: final_str = "1"
            
            # Robustly fix g_i, x_i, y_i subscripts
            final_str = re.sub(r'g_?(\d+)', r'g_{\1}', final_str)
            final_str = re.sub(r'x_?(\d+)', r'x_{\1}', final_str)
            final_str = re.sub(r'y_?(\d+)', r'y_{\1}', final_str)
            final_str = re.sub(r'h_?(\d+)', lambda m: rf'h_{{{m.group(1)}}}(\mathbf{{y}})', final_str)
            
            return final_str

        elif expr.is_Pow:
            base_str = self._latex_no_frac(expr.base)
            exp_str = self._latex_no_frac(expr.exp)
            if expr.base.is_Add or expr.base.is_Mul:
                base_str = f"({base_str})"
            return f"{base_str}^{{{exp_str}}}"
            
        elif expr.is_Symbol:
            name = expr.name
            # Fix g_i, x_i, y_i formatting directly on the symbol name
            name = re.sub(r'g_?(\d+)', r'g_{\1}', name)
            name = re.sub(r'x_?(\d+)', r'x_{\1}', name)
            name = re.sub(r'y_?(\d+)', r'y_{\1}', name)
            name = re.sub(r'h_?(\d+)', lambda m: rf'h_{{{m.group(1)}}}(\mathbf{{y}})', name)
            return name
        
        elif expr.is_Number:
            return str(expr)
            
        else:
            return self._latex(expr)


    def _matrix_to_latex(self, M, name=None, env='bmatrix'):
        """Render a SymPy matrix into a LaTeX matrix environment.

        Parameters
        ----------
        M : sympy.Matrix or None
            Matrix to render.
        name : str, optional
            If provided, prefix the matrix with "<name> = ".
        env : str, optional
            LaTeX matrix environment name (e.g., "bmatrix").

        Returns
        -------
        str
            LaTeX representation of the matrix, or an empty string for empty/None
            matrices.
        """
        if M is None or M.rows == 0 or M.cols == 0:
            return ""

        def _fmt_entry(e):
            s = self._latex(e)
            if s in ("-0", "- 0"):
                return "0"
            return s

        body = " \\\\\n".join([
            " & ".join([re.sub(r"^-\s+", "-", _fmt_entry(e)) for e in row])
            for row in M.tolist()
        ])
        mat = f"\\begin{{{env}}}\n{body}\n\\end{{{env}}}"
        if name:
            return f"{name} = {mat}"
        return mat

    def _gen_species_section(self):
        """Generate the species table section.

        Returns
        -------
        str
            LaTeX code for the species description table, or an empty string when no
            species descriptions are available.
        """
        if not self.analyser.species_descriptions:
            return ""

        header = r"\begin{tabular}{|l|l||l|l||l|l|}\hline" + "\n" + \
                 r"\textbf{Name} & \textbf{Description} & \textbf{Name} & \textbf{Description} & \textbf{Name} & \textbf{Description} \\ \hline" + "\n"
        footer = r"\end{tabular}"

        species_order = list((self.analyser.mass_action_system or {}).get("species", []))
        ordered_items = []
        seen = set()
        for species in species_order:
            display_name = self.analyser.species_latex_names.get(species, species)
            if species in self.analyser.species_descriptions:
                ordered_items.append((display_name, self.analyser.species_descriptions[species]))
                seen.add(species)
                continue
            if display_name in self.analyser.species_descriptions:
                ordered_items.append((display_name, self.analyser.species_descriptions[display_name]))
                seen.add(display_name)
        for name, desc in self.analyser.species_descriptions.items():
            if name not in seen:
                ordered_items.append((name, desc))

        table_items = [[f"${name}$", _latex_escape_text(desc)] for name, desc in ordered_items]
        rows = []
        for i in range(0, len(table_items), 3):
            chunk = table_items[i:i+3]
            row_items = [item for sublist in chunk for item in sublist]
            missing_items = 3 - len(chunk)
            if missing_items > 0:
                row_items.extend([""] * (missing_items * 2))
            rows.append(" & ".join(row_items) + r" \\")
        table_body = "\n".join(rows) + "\n\\hline"
        table_body = re.sub(r"\s*(?<!\\)&\s*(?<!\\)&\s*", " & & ", table_body)
        table_body = table_body.replace("& &  & &", "& & & &")

        parts = [
            r"\subsubsection{Model Species}" + "\n",
            r"\begin{table}[H]" + "\n",
            r"\centering" + "\n",
            r"\resizeboxalt{\textwidth}{!}{$" + "\n",
            header, table_body, footer,
            r"$}" + "\n",
            f"\\caption{{Involved species in the {self.crn_name_tex} system.}}\n",
            f"\\label{{tab:{self.crn_label}_species}}\n",
            r"\end{table}" + "\n"
        ]
        return "".join(parts)

    def _gen_reactions_section(self):
        """Generate the reaction list section.

        Returns
        -------
        str
            LaTeX code listing reactions (including reversible-pair compacting) with
            rate constants rendered using analyser-provided LaTeX names.
        """
        body = []
        i, reaction_count = 0, 0
        while i < len(self.analyser.reactions_list):
            reaction_count += 1
            r1 = self.analyser.reactions_list[i]
            is_rev = False
            if i + 1 < len(self.analyser.reactions_list):
                r2 = self.analyser.reactions_list[i+1]
                if r1.reactants == r2.products and r1.products == r2.reactants:
                    is_rev = True

            def format_side(side_dict):
                if not side_dict:
                    return r"\emptyset"
                terms = []
                for s, c in sorted(side_dict.items()):
                    name = self.analyser.species_latex_names.get(s, s)
                    terms.append(f"{c if c > 1 else ''}{name}")
                return " + ".join(terms)

            if is_rev:
                r2 = self.analyser.reactions_list[i+1]
                lhs, rhs = format_side(r1.reactants), format_side(r1.products)
                kf = self._latex(sp.Symbol(str(r1.k), positive=True))
                kr = self._latex(sp.Symbol(str(r2.k), positive=True))
                line = f"{lhs} & \\underset{{{kr}}}{{\\stackrel{{{kf}}}{{\\rightleftharpoons}}}} {rhs},"
                i += 2
            else:
                lhs, rhs = format_side(r1.reactants), format_side(r1.products)
                k = self._latex(sp.Symbol(str(r1.k), positive=True))
                line = f"{lhs} & \\xrightarrow{{{k}}} {rhs},"
                i += 1

            body.append(line)

        if body:
            body[-1] = body[-1][:-1] + "."
            body[0] += f" \\label{{eq:{self.crn_label}1}}"
            if len(body) > 1:
                body[-1] += f" \\label{{eq:{self.crn_label}{reaction_count}}}"

        reactions_str = " \\\\\n".join(body)
        return f"\\subsubsection{{Chemical Reactions}}\n\\begin{{align}}\n{reactions_str}\n\\end{{align}}\n"
    def _format_scientific(self, value):
        """Format a numeric value for LaTeX, using scientific notation when helpful.

        Parameters
        ----------
        value : float
            Numeric value to format.

        Returns
        -------
        str
            LaTeX-friendly number string. Values outside [1, 1e3) are formatted in
            mantissa/exponent form.
        """
        value = float(value)
        if value == 0.0:
            return "0"
        if not math.isfinite(value):
            return str(value)
        
        s_exact = repr(value)
        s_clean = format(value, ".15g")

        # Prefer the clean form if it doesn't materially change the value.
        try:
            if abs(float(s_clean) - value) <= max(1e-15, abs(value) * 1e-12):
                s = s_clean
            else:
                s = s_exact
        except ValueError:
            s = s_exact

        # Strip trailing zeros for plain decimals.
        if 'e' not in s and 'E' not in s and '.' in s:
            s = s.rstrip('0').rstrip('.')

        # Decide whether to print scientific notation using the cleaned decimal.
        d = Decimal(s)
        abs_d = -d if d.is_signed() else d

        # Use scientific notation below 1 or at or above 1e3.
        if abs_d != 0 and (abs_d < Decimal("1") or abs_d >= Decimal("1e3")):
            sign = "-" if d.is_signed() else ""
            d = abs_d

            exp10 = d.adjusted()  # base-10 exponent of the most significant digit
            mant = (d.scaleb(-exp10)).normalize()  # mantissa in [1, 10)
            mant_s = format(mant, "f")
            if '.' in mant_s:
                mant_s = mant_s.rstrip('0').rstrip('.')

            if mant_s == "1":
                return f"{sign}10^{{{exp10}}}" if exp10 != 0 else f"{sign}1"
            return f"{sign}{mant_s} \\times 10^{{{exp10}}}" if exp10 != 0 else f"{sign}{mant_s}"

        return s

    def _round_sig_figs(self, value, sig_figs=3):
        """Round a numeric value to a fixed number of significant figures."""
        value = float(value)
        if value == 0.0 or not math.isfinite(value):
            return value
        return round(value, sig_figs - 1 - int(math.floor(math.log10(abs(value)))))
    def _get_dimensionless_parameter_values(self):
        return getattr(self.analyser, "dimensionless_parameter_values", None)

    def _gen_typical_section(self) -> str:
        """Generate the 'typical parameter values' section.

        Returns
        -------
        str
            LaTeX code describing typical values and units for parameters and initial
            conditions, when such metadata is provided by the analyser.
        """
        parts = []

        parts.append(r"\subsubsection{Typical Parameter Values}" + "\n")
        if self.analyser.rate_constant_values:
            header = (r"\hline" + "\n" +
                      r"\textbf{Rate} & \textbf{Value} & \textbf{Unit} & " * 2 +
                      r"\textbf{Rate} & \textbf{Value} & \textbf{Unit} \\ \hline" + "\n")

            def sort_key(k_name):
                is_reverse = k_name.startswith("km")
                num_part = k_name[2:] if is_reverse else k_name[1:]
                try:
                    num = int(num_part)
                except ValueError:
                    num = float("inf")
                return (num, 1 if is_reverse else 0)

            sorted_keys = sorted(self.analyser.rate_constant_values.keys(), key=sort_key)
            items = []
            for k_name in sorted_keys:
                latex_name = self.analyser.rate_constants_latex.get(k_name, k_name)
                value = self.analyser.rate_constant_values[k_name]
                unit = self.analyser.rate_constant_units.get(k_name, "") if self.analyser.rate_constant_units else ""
                items.append((f"${latex_name}$", f"${self._format_scientific(value)}$", unit))

            table_body = self._make_table_rows(items, cols=3)

            parts.extend([
                r"\begin{table}[H]" + "\n", r"\centering" + "\n", r"\resizeboxalt{\textwidth}{!}{$" + "\n",
                r"\begin{tabular}{|c|c|c||c|c|c||c|c|c|}" + "\n",
                header, table_body, r"\end{tabular}$}" + "\n",
                f"\\caption{{Typical kinetic rate constants for the {self.crn_name_tex} system.\\label{{tab:{self.crn_label}_params}}}}\n",
                r"\end{table}" + "\n"
            ])

        parts.append(r"\subsubsection{Typical Initial Conditions}" + "\n")
        if self.analyser.initial_condition_values:
            items = []
            for i, s_name in enumerate(self.analyser.mass_action_system["species"], start=1):
                if s_name not in self.analyser.initial_condition_values:
                    continue
                latex_name = self.analyser.species_latex_names.get(s_name, s_name)
                value = self.analyser.initial_condition_values[s_name]
                unit = self.analyser.initial_condition_units.get(s_name, "") if self.analyser.initial_condition_units else ""
                x_label = f"X_{i}" if i < 10 else f"X_{{{i}}}"
                items.append((f"${x_label}$", f"$[{latex_name}]$", f"${self._format_scientific(value)}$", unit))

            rows = []
            for i in range(0, len(items), 2):
                left = list(items[i])
                right = list(items[i + 1]) if i + 1 < len(items) else ["", "", "", ""]
                rows.append(" & ".join(left) + " &\n" + " & ".join(right) + r" \\")
            if rows:
                rows[-1] += r" \hline"
            table_body = "\n".join(rows) + "\n"

            header = (
                r"\textbf{Var} & \textbf{Species} & \shortstack{\textbf{Initial} \\\textbf{Condition}} & \textbf{Unit} & "
                r"\textbf{Var} & \textbf{Species} & \shortstack{\textbf{Initial} \\\textbf{Condition}} & \textbf{Unit} \\ \hline" + "\n"
            )

            parts.extend([
                r"\begin{table}[H]" + "\n", r"\centering" + "\n", r"\resizeboxalt{\textwidth}{!}{$" + "\n",
                r"\begin{tabular}{|c|l|c|c||c|l|c|c|}\hline" + "\n",
                header, table_body, r"\end{tabular}" + "\n",
                r"$}" + "\n",
                f"\\caption{{Typical initial conditions for the {self.crn_name_tex} system.\\label{{tab:{self.crn_label}_initcond}}}}\n",
                r"\end{table}" + "\n"
            ])

        return "".join(parts)
    def _gen_dimensional_model_section(self):
        """Generate the dimensional mass-action ODE model section.

        Returns
        -------
        str
            LaTeX code for the dimensional model, including the stoichiometric matrix and
            the dimensional ODE system dX/dT = S V(X).
        """
        mass_action_system, n = self.analyser.mass_action_system, len(self.analyser.mass_action_system['species'])
        species_vec_items = [f"[{self.analyser.species_latex_names.get(s, s)}]" for s in mass_action_system['species']]
        species_vec_str = "$, $".join(species_vec_items)            
        
        initial_values = self.analyser.initial_condition_values or {}
        nonzero_initial_species = [
            s for s in mass_action_system['species']
            if s in initial_values and sp.sympify(initial_values[s]).is_zero is not True
        ]
        init_cond_species = ", ".join(
            f"$X_{{{i+1}}}(0) = [{self.analyser.species_latex_names.get(s, s)}]_0$"
            for i, s in enumerate(mass_action_system['species'])
            if s in nonzero_initial_species
        )
        if initial_values:
            if all(s in initial_values for s in mass_action_system['species']):
                initial_text = (init_cond_species + ", and all other quantities initially zero. "
                                if init_cond_species else "all species initially zero. ")
            else:
                known = [init_cond_species] if init_cond_species else []
                known.extend(
                    f"$X_{{{i+1}}}(0)=0$" for i, s in enumerate(mass_action_system['species'])
                    if s in initial_values and sp.sympify(initial_values[s]).is_zero is True
                )
                initial_text = ", ".join(known) + "; the remaining initial values are unspecified. "
        else:
            initial_text = "$X_i(0)=[X_i]_0$ for each species; numerical values have not been supplied. "
        
        species_to_X_map = {sym: sp.Symbol(f"X_{i+1}") for i, sym in enumerate(mass_action_system['x_syms'])}
        dimensional_states = set(species_to_X_map.values())
        for i in range(n):
            self.symbol_name_map[sp.Symbol(f"X_{i+1}")] = f"X_{{{i+1}}}"

        S_mat = self._matrix_to_latex(mass_action_system['S'])
        V_latex_entries = []
        for v_entry in mass_action_system['V']:
            v_sub = v_entry.subs(species_to_X_map)
            
            # Extract components manually
            rate_const_parts = []
            x_parts = []
            
            if isinstance(v_sub, sp.Mul):
                for factor in v_sub.args:
                    if not factor.free_symbols.intersection(dimensional_states):
                        rate_const_parts.append(factor)
                    else:
                        x_parts.append(factor)
            else:
                if not v_sub.free_symbols.intersection(dimensional_states):
                    rate_const_parts.append(v_sub)
                else:
                    x_parts.append(v_sub)
            
            # Sort X parts by numerical index
            def get_x_index(x_term):
                if hasattr(x_term, 'base'):
                    base_str = str(x_term.base)
                else:
                    base_str = str(x_term)
                
                if base_str.startswith('X_'):
                    try:
                        return int(base_str.split('_')[1])
                    except:
                        return 999
                return 999
            
            x_parts.sort(key=get_x_index)
            
            # Build LaTeX string manually
            latex_parts = []
            
            # Add rate constants first
            for k_part in rate_const_parts:
                latex_parts.append(self._latex(k_part))
            
            # Add X variables in sorted order
            for x_part in x_parts:
                latex_parts.append(self._latex(x_part))
            
            # Delimit a custom control word only when the next factor needs it.
            entry_latex = _join_latex_product(latex_parts)
            V_latex_entries.append(entry_latex)

        # Manually construct the V matrix LaTeX
        V_mat_body = " \\\\\n".join(V_latex_entries)
        V_mat_in_X = f"\\begin{{bmatrix}}\n{V_mat_body}\n\\end{{bmatrix}}"
        rhs_in_X = mass_action_system['rhs_sym'].subs(species_to_X_map)
        
        ode_list = []
        for i, expr in enumerate(rhs_in_X):
            x_i_sym = sp.Symbol(f"X_{i+1}")
            
            # Process the RHS expression to order terms properly
            if isinstance(expr, sp.Add):
                # Sort terms by the rate constant used
                def get_rate_constant_order(term):
                    # Extract rate constants from the term
                    rate_constants = []
                    if isinstance(term, sp.Mul):
                        for factor in term.args:
                            factor_str = str(factor)
                            if factor_str.startswith('k'):
                                rate_constants.append(factor_str)
                    else:
                        factor_str = str(term)
                        if factor_str.startswith('k'):
                            rate_constants.append(factor_str)
                    
                    # Return the first (primary) rate constant for ordering
                    if rate_constants:
                        # Extract number from rate constant for proper ordering
                        k_str = rate_constants[0]
                        if k_str.startswith('km'):  # Handle k_{-i}
                            try:
                                return (int(k_str[2:]), 1)  # Same reaction, but reverse
                            except:
                                return (999, 1)
                        elif k_str.startswith('k'):
                            try:
                                return (int(k_str[1:]), 0)  # Forward reaction
                            except:
                                return (999, 0)
                    return (999, 0)
                
                # Sort terms and manually format each one
                sorted_terms = sorted(expr.args, key=get_rate_constant_order)
                
                # Format each term with proper monomial ordering
                formatted_terms = []
                for term in sorted_terms:
                    # Extract and sort components of each term
                    rate_const_parts = []
                    x_parts = []
                    sign = 1
                    
                    if term.could_extract_minus_sign():
                        sign = -1
                        term = -term
                    
                    if isinstance(term, sp.Mul):
                        for factor in term.args:
                            if not factor.free_symbols.intersection(dimensional_states):
                                rate_const_parts.append(factor)
                            else:
                                x_parts.append(factor)
                    else:
                        if not term.free_symbols.intersection(dimensional_states):
                            rate_const_parts.append(term)
                        else:
                            x_parts.append(term)
                    
                    # Sort X parts by numerical index
                    def get_x_index(x_term):
                        if hasattr(x_term, 'base'):
                            base_str = str(x_term.base)
                        else:
                            base_str = str(x_term)
                        
                        if base_str.startswith('X_'):
                            try:
                                return int(base_str.split('_')[1])
                            except:
                                return 999
                        return 999
                    
                    x_parts.sort(key=get_x_index)
                    
                    # Build term LaTeX
                    term_latex_parts = []
                    for k_part in rate_const_parts:
                        term_latex_parts.append(self._latex(k_part))
                    for x_part in x_parts:
                        term_latex_parts.append(self._latex(x_part))
                    
                    term_latex = _join_latex_product(term_latex_parts)
                    if sign == -1:
                        term_latex = "-" + term_latex
                    formatted_terms.append(term_latex)
                
                # Join terms with proper signs
                rhs_latex = formatted_terms[0]
                for term in formatted_terms[1:]:
                    if term.startswith('-'):
                        rhs_latex += " " + term
                    else:
                        rhs_latex += " + " + term
                
            else: # Handle single-term ODEs
                term = expr
                rate_const_parts = []
                x_parts = []
                sign = 1
                
                if term.could_extract_minus_sign():
                    sign = -1
                    term = -term
                
                if isinstance(term, sp.Mul):
                    for factor in term.args:
                        if not factor.free_symbols.intersection(dimensional_states):
                            rate_const_parts.append(factor)
                        else:
                            x_parts.append(factor)
                else:
                    if not term.free_symbols.intersection(dimensional_states):
                        rate_const_parts.append(term)
                    else:
                        x_parts.append(term)

                def get_x_index(x_term):
                    if hasattr(x_term, 'base'):
                        base_str = str(x_term.base)
                    else:
                        base_str = str(x_term)
                    
                    if base_str.startswith('X_'):
                        try:
                            return int(base_str.split('_')[1])
                        except:
                            return 999
                    return 999
                
                x_parts.sort(key=get_x_index)
                
                term_latex_parts = []
                for k_part in rate_const_parts:
                    term_latex_parts.append(self._latex(k_part))
                for x_part in x_parts:
                    term_latex_parts.append(self._latex(x_part))
                
                rhs_latex = _join_latex_product(term_latex_parts)
                if sign == -1:
                    rhs_latex = "-" + rhs_latex
            
            ode_list.append(f"\\frac{{d{self._latex(x_i_sym)}}}{{dT}} &= \\fitRHS{{{rhs_latex}}},")

        if ode_list: ode_list[-1] = ode_list[-1][:-1] + "."
        expanded_odes_str = " \\\\\n".join(ode_list)
        
        reac_label_1 = f"eq:{self.crn_label}1"
        num_reactions_in_report, i = 0, 0
        while i < len(self.analyser.reactions_list):
            num_reactions_in_report += 1
            r1 = self.analyser.reactions_list[i]
            if i + 1 < len(self.analyser.reactions_list) and self.analyser.reactions_list[i+1].reactants == r1.products and self.analyser.reactions_list[i+1].products == r1.reactants: i += 2
            else: i += 1
        reac_label_last = f"eq:{self.crn_label}{num_reactions_in_report}"
        dim_label = f"{self.crn_label}dim"
        first_species_name = self.analyser.species_latex_names.get(mass_action_system['species'][0], mass_action_system['species'][0]) if mass_action_system['species'] else ''
        
        model_disp_name = self.analyser.model_name or ''
        crn_disp_name = self.crn_name_tex
        set_str = self._format_index_set(n)        
        text1 = f"We denote $\\mathbf{{X}} \\in \\mathbb{{R}}^{{{n}}}_{{ \\geq 0}}$ as the species vector, where $n=|\\mathbf{{X}}|={n}$, and, for convenience, we let $\\mathbf{{X}} = \\left(X_i\\right)_{{i\\in\\mathcal{{I}}}}$, where $\\mathcal{{I}}={set_str}$, so that $X_1:=[{first_species_name}]$, for instance. We consider typical initial conditions of "

        parts = [
            r"\subsubsection{Mathematical Model}"+"\n",
            f"We can use the law of mass action to express the {crn_disp_name} system as a system of ODEs.\n",
            text1,
            initial_text,
            f"As such, \\eqref{{{reac_label_1}}}--\\eqref{{{reac_label_last}}} can be expressed as\n",
            "\\begin{equation}\n\\resizeboxalt{\\textwidth}{!}{$\n",
            f"    \\frac{{d\\mathbf{{X}}}}{{dT}} = \\underbrace{{{S_mat}}}_{{S}}\\underbrace{{{V_mat_in_X}}}_{{V(\\mathbf{{X}})}}. \\label{{eq:{dim_label}}}\n",
            "$}\n\\end{equation}\n",
            f"We can equivalently express \\eqref{{eq:{dim_label}}} as\n",
            "\\begin{align}\n", expanded_odes_str, "\n\\end{align}\n"
        ]
        return "".join(parts)
    
    def _gen_nondim_analysis_section(self):
        """Generate the nondimensionalisation section.

        Returns
        -------
        str
            LaTeX code describing the chosen scalings and the resulting nondimensional
            system, based on CRNNondim outputs stored on the analyser.
        """
        dim_label = f"{self.crn_label}dim"

        # Extract the scaling factors (K_i) found by the optimisation, for LaTeX display later
        def process_factors(expr):
            """Split a scaling expression into ordered LaTeX factor lists.

            The nondimensionalisation workflow introduces scaling factors that are
            products/ratios of rate constants and initial-condition scales. For display,
            factors are split into two ordered lists:

            1. Rate-constant factors, ordered by first appearance in the dimensional
               reaction-rate vector V(X).
            2. Initial-condition factors, ordered by species order.

            Parameters
            ----------
            expr : sympy.Expr
                Expression to factor and format.

            Returns
            -------
            tuple of list of str
                (k_parts, K_parts) where each element is a list of LaTeX fragments
                representing factors (including exponents). Fragments are intended to be
                concatenated directly.
            """
            expr = sp.sympify(expr)

            # Build the order in which rate constants appear in V(X)
            x_syms = self.analyser.mass_action_system['x_syms']
            V_dim = list(self.analyser.mass_action_system['V'])
            params = list(self.analyser.mass_action_system['params'])

            order_k = []
            seen = set()
            for v in V_dim:
                c, _ = v.as_coeff_mul(*x_syms)
                for f in sp.Mul.make_args(c):
                    if f in params and f not in seen:
                        seen.add(f); order_k.append(f)

            def _k_index(sym):
                """Map a rate-constant symbol to its display ordering index.

                Parameters
                ----------
                sym : sympy.Symbol
                    Rate-constant symbol.

                Returns
                -------
                int
                    Position of sym in the V(X)-appearance order. Unknown symbols are
                    assigned a large sentinel so they sort last.
                """
                try: return order_k.index(sym)
                except ValueError: return 10**9  # if unseen, shove to the end (but this shouldn't happen)

            # Species order for initial conditions
            species = self.analyser.mass_action_system['species']
            ic_syms = [sp.Symbol(f"[{self.analyser.species_latex_names.get(s, s)}]_0", positive=True) for s in species]

            def _K_index(sym):
                """Map an initial-condition symbol to its display ordering index.

                Parameters
                ----------
                sym : sympy.Symbol
                    Initial-condition scale symbol.

                Returns
                -------
                int
                    Position of sym in species order. Unknown symbols are assigned a large
                    sentinel so they sort last.
                """
                try: return ic_syms.index(sym)
                except ValueError: return 10**9

            # Factor expr and separate out k's, K's and others
            ks, Ks, others = [], [], []
            for f in sp.Mul.make_args(sp.factor(expr)):
                base, exp = (f.base, f.exp) if isinstance(f, sp.Pow) else (f, 1)
                if base in order_k:
                    ks.append((base, exp))
                elif base in ic_syms:
                    Ks.append((base, exp))
                else:
                    others.append(f)

            # Sort ks by first appearance in V; Ks by species order
            ks.sort(key=lambda t: _k_index(t[0]))
            Ks.sort(key=lambda t: _K_index(t[0]))

            def _fmt(parts):
                out = []
                for b, e in parts:
                    s = self._latex(b)
                    if e != 1:
                        s = f"{s}^{{{self._latex(e)}}}"
                    out.append(s)
                return out

            k_parts = _fmt(ks)
            K_parts = _fmt(Ks)

            # Append "others" at the end if any (rare for our usage)
            for o in others:
                k_parts.append(self._latex(o))
            return k_parts, K_parts

        def format_factors_to_latex(expr):
            """Formats sympy expr as a latex product consistent with required ordering."""
            if expr == 1:
                return "1"

            if hasattr(expr, 'as_numer_denom'):
                num, den = expr.as_numer_denom()
                num_k_parts, num_K_parts = process_factors(num)
                den_k_parts, den_K_parts = process_factors(den)
                num_str = ''.join(num_k_parts + num_K_parts).strip() if (num_k_parts or num_K_parts) else "1"
                den_str = ''.join(den_k_parts + den_K_parts).strip()

                if den_str and den != sp.S(1):
                    return f"\\frac{{{num_str}}}{{{den_str}}}"
                else:
                    return num_str
            else:
                # If no numerator/denom representation, just format as usual
                k_parts, K_parts = process_factors(expr)
                if not (k_parts or K_parts):
                    return self._latex(expr)
                return ''.join(k_parts + K_parts)

        # --- Begin: beta entries for V(x) ---
        def handle_beta_expression(mono_nd, beta_name):
            """Format a nondimensional monomial as a beta-scaled LaTeX expression.

            Parameters
            ----------
            mono_nd : sympy.Expr
                Monomial expression in nondimensional variables (typically using symbols
                named x_i).
            beta_name : str
                LaTeX fragment naming the beta parameter to prefix.

            Returns
            -------
            str
                LaTeX string of the form <beta_name> <monomial> where variable factors
                are ordered by index and remaining factors are formatted consistently.
            """
            # Separate into coefficient and variables
            coeff, factors = mono_nd.as_coeff_mul()
            var_factors = []
            other_factors = []

            for factor in factors:
                if factor.is_Symbol and factor.name.startswith('x_'):
                    var_factors.append(factor)
                else:
                    other_factors.append(factor)

            # Sort x_i factors by index
            var_factors.sort(key=lambda f: int(f.name.split('_')[1]))
            var_str = ' '.join([self._latex(f) for f in var_factors])

            # Process coefficient and other factors
            coef_str = format_factors_to_latex(coeff) if coeff != 1 else ""
            other_str = format_factors_to_latex(sp.Mul(*other_factors)) if other_factors else ""

            parts = []
            if coef_str: parts.append(coef_str)
            if other_str: parts.append(other_str)
            if var_str: parts.append(var_str)

            monomial_str = ' '.join([p for p in parts if p])
            if not monomial_str:
                monomial_str = "1"

            return f"{beta_name} {monomial_str}"

        # Build beta V matrix entries
        V_nd_beta_latex_entries = []
        for i, alpha in enumerate(self.analyser.nondim_result['opt']['alpha']):
            beta_name = f"\\beta_{{{i+1}}}"
            mono_nd = self.analyser.nondim_V_sym[i] / alpha
            formatted_entry = handle_beta_expression(mono_nd, beta_name)
            V_nd_beta_latex_entries.append(formatted_entry)
        self.V_nd_beta_latex_entries = V_nd_beta_latex_entries
        

        # === CRNNondim-based non-dimensionalisation section ===
        # Build exact prose + matrices using CRNNondim outputs.
        # 1) Helpers to format products with required ordering and to render matrices.
        def _ordered_frac(expr: sp.Expr) -> str:
            """Render an expression as an ordered LaTeX fraction.

            Parameters
            ----------
            expr : sympy.Expr
                Expression to render.

            Returns
            -------
            str
                LaTeX string using \frac{...}{...}, with numerator/denominator factors
                ordered by (i) rate-constant appearance and (ii) species order for initial
                conditions.
            """
            expr = sp.sympify(expr)
            num, den = expr.as_numer_denom()

            x_syms = self.analyser.mass_action_system['x_syms']
            species = self.analyser.mass_action_system['species']
            V_dim = list(self.analyser.mass_action_system['V'])
            params = list(self.analyser.mass_action_system['params'])
            pinned_set = set(self.analyser.initial_conditions_species)
            pinned_species = [s for s in species if s in pinned_set]

            # Map every CRNNondim species-scale symbol (whatever its name) to the correct [Name]_0 symbol
            k_species_map = self.analyser.nondim_result['nd']['k_species_map']  # species -> K_symbol
            K_TO_IC = {
                k_species_map[s]: sp.Symbol(f"[{self.analyser.species_latex_names.get(s, s)}]_0", positive=True)
                for s in pinned_species
            }
            # Order of appearance for k's in V(X)
            k_order = []
            seen = set()
            for e in V_dim:
                c, _ = e.as_coeff_mul(*x_syms)
                for f in sp.Mul.make_args(c):
                    if f in params and f not in seen:
                        seen.add(f); k_order.append(f)

            # Initial-condition symbols in species order
            ic_order = [sp.Symbol(f"[{self.analyser.species_latex_names.get(s, s)}]_0", positive=True) for s in pinned_species]

            def _split_and_sort(e: sp.Expr):
                """Factor an expression and return ordered LaTeX fragments.

                Parameters
                ----------
                e : sympy.Expr
                    Expression to split.

                Returns
                -------
                list of str
                    LaTeX fragments for factors in e, ordered as rate constants first,
                    then initial-condition scales, then any remaining factors.
                """
                ks, Ks, rest = [], [], []
                for f in sp.Mul.make_args(sp.factor(e)):
                    base, exp = (f.base, f.exp) if isinstance(f, sp.Pow) else (f, 1)

                    # Check first: map nondim K symbols to [Name]_0 symbols
                    if base in K_TO_IC:
                        mapped = K_TO_IC[base]
                        Ks.append((ic_order.index(mapped), mapped, exp))
                        continue

                    if base in k_order:
                        ks.append((k_order.index(base), base, exp))
                    elif base in ic_order:
                        Ks.append((ic_order.index(base), base, exp))
                    else:
                        rest.append(f)
                ks.sort(key=lambda t: t[0])
                Ks.sort(key=lambda t: t[0])
                def _fmt(trips):
                    """Format indexed factor triples into LaTeX fragments.

                    Parameters
                    ----------
                    trips : list of tuple
                        Triples of the form (index, base, exponent).

                    Returns
                    -------
                    list of str
                        LaTeX fragments for each factor, including exponent formatting.
                    """
                    out = []
                    for _, b, e in trips:
                        s = self._latex(b)
                        if e != 1:
                            s = f"{s}^{{{self._latex(e)}}}"
                        out.append(s)
                    return out
                ordered = _fmt(ks) + _fmt(Ks)
                for rfac in rest:
                    ordered.append(self._latex(rfac))
                ordered = [t for t in ordered if t not in ("1", "")]
                return ordered or ["1"]

            num_items = _split_and_sort(num)
            den_items = _split_and_sort(den)

            num_str = "".join(num_items)
            if den_items == ["1"]:
                return num_str
            den_str = "".join(den_items)
            return f"\\frac{{{num_str}}}{{{den_str}}}"

        def _ordered_ab(expr: sp.Expr) -> str:
            """Render an expression as an ordered a/b string.

            Parameters
            ----------
            expr : sympy.Expr
                Expression to render.

            Returns
            -------
            str
                LaTeX string in a/b form (never \frac), with factors ordered and
                initial-condition scales displayed as [X_i]_0 where applicable.
            """
            expr = sp.sympify(expr)
            num, den = expr.as_numer_denom()

            x_syms = self.analyser.mass_action_system['x_syms']
            species = self.analyser.mass_action_system['species']
            V_dim = list(self.analyser.mass_action_system['V'])
            params = list(self.analyser.mass_action_system['params'])
            pinned_set = set(self.analyser.initial_conditions_species)
            pinned_species = [s for s in species if s in pinned_set]
            k_species_map = self.analyser.nondim_result['nd']['k_species_map']
            K_TO_IC = {
                k_species_map[s]: sp.Symbol(f"[{self.analyser.species_latex_names.get(s, s)}]_0", positive=True)
                for s in pinned_species
            }
            # Order of k's by first appearance in V(X)
            k_order = []
            seen = set()
            for e in V_dim:
                c, _ = e.as_coeff_mul(*x_syms)
                for f in sp.Mul.make_args(c):
                    if f in params and f not in seen:
                        seen.add(f); k_order.append(f)

            # Initial conditions in species order
            ic_order = [sp.Symbol(f"[{self.analyser.species_latex_names.get(s, s)}]_0", positive=True) for s in pinned_species]

            def _split_and_sort_local(e: sp.Expr):
                """Factor an expression and return ordered fragments for a/b rendering.

                Parameters
                ----------
                e : sympy.Expr
                    Expression to split.

                Returns
                -------
                list of str
                    Ordered LaTeX fragments suitable for concatenation with spaces.
                """
                ks, Ks, rest = [], [], []
                for f in sp.Mul.make_args(sp.factor(e)):
                    base, exp = (f.base, f.exp) if isinstance(f, sp.Pow) else (f, 1)

                    if base in K_TO_IC:
                        mapped = K_TO_IC[base]
                        Ks.append((ic_order.index(mapped), mapped, exp))
                        continue

                    if base in k_order:
                        ks.append((k_order.index(base), base, exp))
                    elif base in ic_order:
                        Ks.append((ic_order.index(base), base, exp))
                    else:
                        rest.append(f)

                ks.sort(key=lambda t: t[0])
                Ks.sort(key=lambda t: t[0])

                def _fmt(trips):
                    """Format indexed factor triples into LaTeX fragments.

                    Parameters
                    ----------
                    trips : list of tuple
                        Triples of the form (index, base, exponent).

                    Returns
                    -------
                    list of str
                        LaTeX fragments for each factor, including exponent formatting.
                    """
                    out = []
                    for _, b, e in trips:
                        s = self._latex(b)
                        if e != 1:
                            s = f"{s}^{{{self._latex(e)}}}"
                        out.append(s)
                    return out

                items = _fmt(ks) + _fmt(Ks)
                for rfac in rest:
                    items.append(self._latex(rfac))
                items = [t for t in items if t not in ("", "1")] or ["1"]
                return items

            num_items = _split_and_sort_local(num)
            den_items = _split_and_sort_local(den)

            a = " ".join(num_items)
            if den_items == ["1"]:
                return a
            b = " ".join(den_items)

            # Parenthesize denominator if it has multiple factors or looks composite
            if (" " in b) or ("^" in b):
                b = f"({b})"
            return f"{a}/{b}"

        def _matrix_to_bmatrix(M: sp.Matrix) -> str:
            r"""Convert a SymPy matrix into a LaTeX bmatrix environment.

            Parameters
            ----------
            M : sympy.Matrix
                Matrix to render.

            Returns
            -------
            str
                LaTeX string for \begin{bmatrix} ... \end{bmatrix} with entries
                simplified and formatted using the generator's LaTeX rules.
            """
            rows = []
            for i in range(M.rows):
                row_items = []
                for j in range(M.cols):
                    row_items.append(_sort_generator_denominators_in_fractions(self._latex(sp.simplify(M[i, j]))))
                rows.append("  " + " & ".join(re.sub(r"^-\s+", "-", item) for item in row_items) + " \\\\")
            return "\\begin{bmatrix}\n" + "\n".join(rows) + "\n\\end{bmatrix}"

        def _vector_to_bmatrix(vec: sp.Matrix) -> str:
            """Convert a column vector into a LaTeX bmatrix environment.

            Parameters
            ----------
            vec : sympy.Matrix
                Vector (or single-column matrix) to render.

            Returns
            -------
            str
                LaTeX bmatrix string with one entry per row.
            """
            lines = []
            for vi in list(vec):
                lines.append("    " + _sort_generator_denominators_in_fractions(self._latex(sp.simplify(vi))) + " \\\\")
            return "\\begin{bmatrix}\n" + "\n".join(lines).rstrip("\\\\") + "\n\\end{bmatrix}"

        # Generators alignment block with four per row and \\[4pt] between rows
        def _g_align_block(items):
            """Build an aligned-style block for generator definitions.

            Parameters
            ----------
            items : sequence of str
                LaTeX fragments to lay out in rows.

            Returns
            -------
            str
                LaTeX string containing rows of up to four items separated by &,
                with vertical spacing between rows.
            """
            lines = []
            for k in range(0, len(items), 4):
                row = "  " + " & ".join(items[k:k+4])
                if k < len(items) - 4:
                    row += " \\\\[4pt]"
                lines.append(row)
            if not lines:
                return "   \\begin{aligned}\n   \\end{aligned}"
            return "   \\begin{aligned}\n" + "\n".join(lines) + "\n   \\end{aligned}"

        # 2) Pull CRNNondim family and generator expressions prepared in analyser
        fam = getattr(self.analyser, "crn_family", None)
        gens = getattr(self.analyser, "generators_syms", [])
        gen_exprs = getattr(self.analyser, "generators_exprs", [])
        if fam is None and "crnnondim_result" in self.analyser.nondim_result:
            fam = self.analyser.nondim_result["crnnondim_result"].get("families", [None])[0]

        # Species scales K_i in species/X_i order
        species_order = list(self.analyser.mass_action_system['species'])
        k_species_map = self.analyser.nondim_result['nd']['k_species_map']
        K_species_sym = [k_species_map[s] for s in species_order]
        K_diag_items = [f"${_ordered_ab(s)}$" for s in K_species_sym]
        K_diag_str = ", ".join(K_diag_items)

        # Time window and K_T
        K_T_sym = fam["K_family"]["K_T"]
        K_T_str = _ordered_ab(K_T_sym)

        # Matrices from CRNNondim (set earlier by analyser to Stilde and Vtilde)
        S_tilde = self.analyser.nondim_S_sym
        V_tilde = self.analyser.nondim_V_sym
        S_bmat = _matrix_to_bmatrix(S_tilde)
        V_bvec = _vector_to_bmatrix(V_tilde)

        # Generators g_i definitions (comma after every item except the very last, which ends with a period).
        def _g_label(i: int) -> str:
            """Format a generator label g_i in LaTeX.

            Parameters
            ----------
            i : int
                Generator index.

            Returns
            -------
            str
                LaTeX fragment for the generator symbol.
            """
            return f"g_{{{i}}}"

        g_defs = []
        for i, (g, ge) in enumerate(zip(gens, gen_exprs), start=1):
            g_left = _g_label(i)
            g_right = _ordered_frac(ge)
            g_defs.append(f"{g_left} &= {g_right},")
        if g_defs:
            g_defs[-1] = g_defs[-1][:-1] + "."

        g_align = _g_align_block(g_defs)

        crn_label_nondim = f"eq:{self.crn_label}nondim"
        dim_label = f"eq:{self.crn_label}dim"

        T_min_v = self.analyser._T_window["T_min"]["val"]
        T_max_v = self.analyser._T_window["T_max"]["val"]
        T_min_u = self.analyser._T_window["T_min"]["unit"]
        T_max_u = self.analyser._T_window["T_max"]["unit"]
        T_min_str = self._fmt_time_scalar(T_min_v, T_min_u) if T_min_v is not None else ""
        T_max_str = self._fmt_time_scalar(T_max_v, T_max_u) if T_max_v is not None else ""

        nondim_description = f"Using CRNNondim \\cite{{CRNNondimpaper}}, we execute \\textsc{{FindOptimalNondim}} over the time window $[T_\\mathrm{{min}}, T_\\mathrm{{max}}]$, where $T_\\mathrm{{min}}={T_min_str}$ and $T_\\mathrm{{max}}={T_max_str}$, to find that the optimal choice of non-dimensionalisation is given by $\\mathcal{{K}}= \\operatorname{{diag}}$({K_diag_str}), with $K_T = {K_T_str}$. Substituting \\eqref{{Tscaling}} and \\eqref{{Xscaling}} into \\eqref{{{dim_label}}} leads to the non-dimensionalised system"
        if T_max_v is None or not (self.analyser.rate_constant_values or self.analyser.initial_condition_values):
            nondim_description = (f"Using CRNNondim \\cite{{CRNNondimpaper}}, we construct an admissible symbolic non-dimensionalisation "
                                  f"given by $\\mathcal{{K}}= \\operatorname{{diag}}$({K_diag_str}), with $K_T = {K_T_str}$. "
                                  f"Substituting \\eqref{{Tscaling}} and \\eqref{{Xscaling}} into \\eqref{{{dim_label}}} leads to the non-dimensionalised system")

        parts = [
            "\\subsubsection{Dimensional Analysis}",
            nondim_description,
            "\\begin{equation}",
            "\\resizeboxalt{\\textwidth}{!}{$",
            "\\frac{d\\mathbf{x}}{dt} = \\underbrace{" + S_bmat + "}_{\\tilde{S}}",
            "\\underbrace{" + V_bvec + "}_{\\tilde{V}(\\mathbf{x})},",
            f"\\label{{{crn_label_nondim}}}",
            "$}",
            "\\end{equation}",
            "where",
            "\\begin{equation}",
            "\\resizeboxalt{\\textwidth}{!}{$",
            g_align,
            "$}",
            "\\end{equation}\n"
        ]
        result = "\n".join(parts)
        result = "\n".join(line.rstrip() for line in result.splitlines())
        return result + "\n"
    


    def _gen_conservation_and_reduction_section(self):
        """Generate the conservation laws and reduced-model section.

        Returns
        -------
        str
            LaTeX code presenting conservation laws, the chosen eliminated variables, and
            (when available) the reduced right-hand side produced by the reduction
            routine.
        """
        result = getattr(self.analyser, 'reduce_result', None)
        num_conserved = int((getattr(self.analyser, 'conserved_quantities', {}) or {}).get('num_conserved', 0))
        parts = []

        dimless_vals = self._get_dimensionless_parameter_values()
        if dimless_vals:
            header = (r"\hline" + "\n" +
                      r"\textbf{Param} & \textbf{Value} & " * 3 +
                      r"\textbf{Param} & \textbf{Value} \\ \hline" + "\n")
            items = []
            for g_name, value in dimless_vals.items():
                mobj = re.fullmatch(r"g_?(\d+)", str(g_name))
                latex_name = f"g_{{{mobj.group(1)}}}" if mobj else str(g_name)
                items.append((f"${latex_name}$", f"${self._format_scientific(self._round_sig_figs(value))}$"))

            table_body = self._make_table_rows(items, cols=4)
            if table_body.endswith("\n\\hline"):
                table_body = table_body[:-len("\n\\hline")]
            table_body = table_body.replace(" &  & ", " & & ")
            table_body = table_body.replace("& &  \\\\", "& & \\\\")

            parts.extend([
                r"\begin{table}[H]" + "\n", r"\centering" + "\n", r"\resizeboxalt{\textwidth}{!}{$" + "\n",
                r"\begin{tabular}{|c|c||c|c||c|c||c|c|}" + "\n",
                header, table_body, r"\hline\end{tabular}" + "\n",
                r"$}" + "\n",
                f"\\caption{{Typical parameters for the non-dimensional {self.crn_name_tex} system.}}" + "\n",
                r"\end{table}" + "\n"
            ])

        if result is None or num_conserved == 0:
            result_tex = "\n".join(parts)
            return re.sub(r"\n{2,}", "\n", result_tex).rstrip("\n")

        kept_idx = list(result.kept_indices)
        elim_idx = list(result.eliminated_indices)
        if not elim_idx:
            parts.append("\\subsubsection{Conservation Laws}")
            parts.append(f"No state variables can be eliminated under the prescribed retention constraints. "
                         f"The full {len(kept_idx)}-dimensional system is retained and still satisfies "
                         f"{num_conserved} independent linear conservation laws.")
            return "\n".join(parts)
        L_block = result.L_E.row_join(result.L_K)
        m, n = L_block.shape
        L_full = sp.zeros(m, n)

        for i_col, orig_idx in enumerate(elim_idx):
            L_full[:, orig_idx] = L_block[:, i_col]
        for i_col, orig_idx in enumerate(kept_idx):
            L_full[:, orig_idx] = L_block[:, len(elim_idx) + i_col]

        parts.append("\\subsubsection{Conservation Laws}")
        parts.append(f"Applying the theory of \\Cref{{conslawtheory}} to \\eqref{{eq:{self.crn_label}nondim}}, we have that")

        sep = " " + r"\\" + "\n"
        l_rows = [
            " & ".join([re.sub(r"^-\s+", "-", self._latex_no_frac(L_full[i, j])) for j in range(L_full.cols)])
            for i in range(L_full.rows)
        ]
        l_mat = "\\begin{bmatrix}\n" + sep.join(l_rows) + "\n\\end{bmatrix}"

        parts.append(f"\\begin{{equation}}\n    \\fitRHS{{L = {l_mat}}}.\n\\end{{equation}}")
        parts.append(f"We thus identify {L_full.rows} linearly independent left nullvectors of $\\tilde{{S}}$, corresponding to the following {L_full.rows} conserved dimensionless quantities:")
        parts.append("\\begin{align}")

        laws_lhs = result.conservation_laws_lhs
        laws_rhs = result.conservation_laws_rhs
        for i in range(L_full.rows):
            row_vec_str = ", ".join([self._latex_no_frac(L_full[i, j]) for j in range(L_full.cols)])
            lhs_str = self._latex_no_frac(laws_lhs[i]).replace("-  ", "- ")
            rhs_str = self._latex_no_frac(laws_rhs[i]).replace("-  ", "- ")
            line_content = f"\\left({row_vec_str}\\right)^\\intercal \\implies {lhs_str} = {rhs_str}"
            line = f"    \\ell_{{{i+1}}} &= \\fitRHS{{{line_content}}}"
            suffix = "," if i < L_full.rows - 1 else "."
            line += f"{suffix} \\label{{eq:{self.crn_label}conslaw{i+1}}}"
            if i < L_full.rows - 1:
                line += r" \\"
            parts.append(line)
        parts.append("\\end{align}")

        partial_reduction = L_full.rows < num_conserved
        domain_name = "B" if partial_reduction else "A"
        domain_description = ("the non-negative affine slice defined by the selected laws"
                              if partial_reduction else "the non-negative stoichiometric compatibility class")
        parts.append(f"These {L_full.rows} conservation laws allow us to reduce the original {n}-dimensional system \\eqref{{eq:{self.crn_label}nondim}} to a {len(kept_idx)}-dimensional sub-problem restricted to {domain_description}")
        parts.append(f"\\begin{{equation}}\n    \\mathcal{{{domain_name}}}_{{\\tilde{{S}}}} = \\left\\{{\\mathbf{{x}}\\in\\mathbb{{R}}^n_{{\\geq 0}} \\,\\middle|\\, \\sum_{{i=1}}^n (\\ell_j)_i x_i = \\sum_{{i=1}}^n (\\ell_j)_i x_i(0), \\quad \\forall j\\in\\set{{1, \\dots, {L_full.rows}}} \\right\\}}.\n\\end{{equation}}")
        if partial_reduction:
            parts.append(
                f"The prescribed retention constraints leave {num_conserved - L_full.rows} independent "
                "conservation laws among the retained coordinates. The stoichiometric compatibility "
                "class is the subset of this slice satisfying those residual laws; the displayed "
                "retained coordinates are therefore not all independent on that class."
            )

        parts.append(f"Using CRNPreprocessor \\cite{{CRNPreprocessorpaper}}, the optimal choice of state variables to be unreduced was found to be $\\mathbf{{y}} = \\left(y_i\\right)_{{i\\in\\set{{1, \\dots, {len(kept_idx)}}}}}$, where the mapping between $\\mathbf{{x}}$ and $\\mathbf{{y}}$ is explicitly described in \\autoref{{tab:{self.crn_label}_mapping}}.")

        mapping_items = []
        species_order = list(self.analyser.mass_action_system["species"])
        for y_i, x_idx in enumerate(kept_idx, start=1):
            s_name = species_order[x_idx]
            latex_name = self.analyser.species_latex_names.get(s_name, s_name)
            mapping_items.append((f"$[{latex_name}]$", f"$x_{{{x_idx+1}}}$", f"$y_{{{y_i}}}$"))
        mapping_body = self._make_table_rows(mapping_items, cols=3).replace("\n\\hline", r" \hline")

        parts.extend([
            r"\begin{table}[H]" + "\n",
            r"\centering" + "\n",
            r"\resizeboxalt{\textwidth}{!}{$" + "\n",
            r"\begin{tabular}{|c|c|c||c|c|c||c|c|c|}" + "\n",
            r"\hline" + "\n",
            r"\shortstack{\textbf{Corresponding} \\\textbf{Species}} & \shortstack{\textbf{$\mathbf{x}$} \\\textbf{Var}} & \shortstack{\textbf{$\mathbf{y}$} \\\textbf{Var}} & \shortstack{\textbf{Corresponding} \\\textbf{Species}} & \shortstack{\textbf{$\mathbf{x}$} \\\textbf{Var}} & \shortstack{\textbf{$\mathbf{y}$} \\\textbf{Var}} & \shortstack{\textbf{Corresponding} \\\textbf{Species}} & \shortstack{\textbf{$\mathbf{x}$} \\\textbf{Var}} & \shortstack{\textbf{$\mathbf{y}$} \\\textbf{Var}} \\ \hline" + "\n",
            mapping_body,
            r"\end{tabular}" + "\n",
            r"$}" + "\n",
            f"\\caption{{Mapping between $\\mathbf{{x}}$ and $\\mathbf{{y}}$ variables for the preprocessed {self.crn_name_tex} system.\\label{{tab:{self.crn_label}_mapping}}}}" + "\n",
            r"\end{table}" + "\n",
        ])

        conslaw_ref = (
            f"\\eqref{{eq:{self.crn_label}conslaw1}}"
            if L_full.rows == 1
            else f"\\eqref{{eq:{self.crn_label}conslaw1}}--\\eqref{{eq:{self.crn_label}conslaw{L_full.rows}}}"
        )
        parts.append(f"\\noindent Solving {conslaw_ref} globally as a graph over $\\mathbf{{y}}$-coordinate space leads to")
        parts.append("\\begin{align}")

        y_map = {sp.Symbol(f"x_{idx+1}"): sp.Symbol(f"y_{i+1}") for i, idx in enumerate(result.kept_indices)}
        h_def_rows = []
        for i, elim_idx_val in enumerate(result.eliminated_indices):
            expr_x = result.xE_exprs[i]
            expr_y = _subs_by_name(expr_x, y_map)
            x_lhs = f"x_{{{elim_idx_val+1}}}"
            str_expr_x = self._latex_no_frac(expr_x).replace("-  ", "- ").replace("\\left( ", "\\left(")
            str_expr_y = self._latex_no_frac(expr_y).replace("-  ", "- ").replace("\\left( ", "\\left(")
            h_def_rows.append(str_expr_y)
            line1 = f"{x_lhs} = {x_lhs}(\\mathbf{{y}}) &= \\fitRHS{{{str_expr_x}}} \\label{{{self.crn_label}reduction{i+1}}} \\\\"
            line2 = f" &= \\fitRHS{{{str_expr_y}}}"
            suffix = "," if i < len(result.eliminated_indices) - 1 else "."
            parts.append(line1)
            parts.append(line2 + suffix + (r" \\[0.5em]" if i < len(result.eliminated_indices) - 1 else ""))
        parts.append("\\end{align}")

        parts.append(f"As such, the corresponding {len(kept_idx)}-dimensional system is given by")
        s_red = result.S_reduced
        s_rows = [
            " & ".join([re.sub(r"^-\s+", "-", self._latex_no_frac(s_red[i, j])) for j in range(s_red.cols)])
            for i in range(s_red.rows)
        ]
        s_red_mat = "\\begin{bmatrix}\n" + sep.join(s_rows) + "\n\\end{bmatrix}"

        parts.append("\\begin{equation}\n\\resizeboxalt{\\textwidth}{!}{\n$")
        parts.append(f"\\frac{{d\\mathbf{{y}}}}{{dt}} =\\underbrace{{{s_red_mat}}}_{{:=\\hat{{S}}}}\\hat{{V}}(\\mathbf{{y}}), \\label{{eq:{self.crn_label}mathcalV}}")
        parts.append("$\n}\n\\end{equation}")

        v_src = getattr(self.analyser, "nondim_V_sym", None)
        if v_src is not None:
            yh_map = dict(y_map)
            yh_map.update({sp.Symbol(f"x_{idx+1}"): sp.Symbol(f"h_{i+1}") for i, idx in enumerate(result.eliminated_indices)})
            v_vec_x = sp.Matrix(v_src)
            v_vec_y = sp.Matrix([_subs_by_name(v_vec_x[i], yh_map) for i in range(v_vec_x.rows)])
        else:
            v_vec_x = result.V_sub_full
            h_subs = {sp.sympify(result.xE_exprs[i]): sp.Symbol(f"h_{i+1}") for i in range(len(result.xE_exprs))}
            v_vec_h = sp.Matrix([sp.sympify(v_vec_x[i]).subs(h_subs) for i in range(v_vec_x.rows)])
            v_vec_y = sp.Matrix([_subs_by_name(v_vec_h[i], y_map) for i in range(v_vec_x.rows)])
        v_rows = [self._latex_no_frac(v_vec_y[i]).replace("-  ", "- ").replace("\\left( ", "\\left(").rstrip() for i in range(v_vec_x.rows)]
        v_mat = "\\begin{bmatrix}\n" + sep.join(v_rows) + "\n\\end{bmatrix}"

        parts.append("where\n\\begin{equation}")
        parts.append(f"\\fitRHS{{\\hat{{V}}(\\mathbf{{y}}) = {v_mat}}}, \\label{{eq:{self.crn_label}hatV}}")
        parts.append("\\end{equation}")
        if h_def_rows:
            parts.append("with\n\\begin{align}")
            for i, h_rhs in enumerate(h_def_rows):
                suffix = "," if i < len(h_def_rows) - 1 else "."
                parts.append(f"    h_{{{i+1}}}(\\mathbf{{y}}) &:= \\fitRHS{{{h_rhs}}}{suffix}" + (r" \\" if i < len(h_def_rows) - 1 else ""))
            parts.append("\\end{align}")

        result = "\n".join(parts)
        result = re.sub(r"\n{2,}", "\n", result)

        result = result.replace("1 linearly independent left nullvectors", "1 linearly independent left nullvector")
        result = result.replace("the following 1 conserved dimensionless quantities", "the following 1 conserved dimensionless quantity")
        result = result.replace("These 1 conservation laws allow", "This conservation law allows")

        return result
