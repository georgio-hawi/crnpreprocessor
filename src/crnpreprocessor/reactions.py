from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union
import sympy as sp
import re

Number = Union[int, float]
Rate = Union[str, Number, sp.Symbol]

@dataclass
class Reaction:
    """Mass-action reaction specification.

    A reaction is represented as a mapping of reactant and product species to
    (non-negative) integer stoichiometric coefficients, together with a rate
    parameter identifier.

    Parameters
    ----------
    reactants : dict of str to int
        Reactant-side stoichiometric coefficients. Species names must be valid
        identifiers used consistently throughout the network.
    products : dict of str to int
        Product-side stoichiometric coefficients.
    k : str or int or float or sympy.Symbol
        Rate parameter for the reaction. Strings and symbols are treated as
        parameter names; numbers are treated as fixed values.
    label : str, optional
        Human-readable label for reporting purposes.

    Attributes
    ----------
    reactants : dict of str to int
    products : dict of str to int
    k : str or int or float or sympy.Symbol
    label : str
    """
    reactants: Dict[str, int]
    products: Dict[str, int]
    k: Rate
    label: str = ""

_species_token = re.compile(r"^\s*(\d+)?\s*([A-Za-z_][\w\-\+\.]*)\s*$")

def _parse_side(side: str) -> Dict[str, int]:
    """Parse one side of a reaction equation into stoichiometric coefficients.

    Parameters
    ----------
    side : str
        Text describing a sum of species with optional integer coefficients, e.g.
        "2H2 + O2". The empty set can be written as "", "0" or "∅".

    Returns
    -------
    dict of str to int
        Mapping of species name to total stoichiometric coefficient on that side.

    Raises
    ------
    ValueError
        If a token cannot be parsed into an optional integer coefficient followed by
        a valid species identifier.
    """
    side = side.strip()
    if side in ["", "0", "∅"]: return {}
    out: Dict[str, int] = {}
    for tok in side.split("+"):
        tok = tok.strip()
        if not tok: continue
        m = _species_token.match(tok)
        if not m:
            raise ValueError(f"Cannot parse species token: '{tok}'. Use valid identifiers.")
        coeff = int(m.group(1)) if m.group(1) else 1
        spname = m.group(2)
        out[spname] = out.get(spname, 0) + coeff
    return out

def reaction(eq: str, k: Rate, label: str = "") -> Reaction:
    """Create an irreversible Reaction from a string equation.

    Parameters
    ----------
    eq : str
        Reaction equation containing the irreversible arrow "->".
    k : str or int or float or sympy.Symbol
        Rate parameter for the reaction.
    label : str, optional
        Label to attach to the resulting reaction. If omitted, eq (stripped) is
        used.

    Returns
    -------
    Reaction
        Parsed irreversible reaction.

    Raises
    ------
    ValueError
        If eq contains a reversible arrow ("<->") or cannot be split on
        "->".
    """
    if "<->" in eq:
        raise ValueError("Use reversible() for reversible arrows '<->'")
    lhs, rhs = eq.split("->")
    return Reaction(_parse_side(lhs), _parse_side(rhs), k, label or eq.strip())

def reversible(eq: str, kf: Rate, kr: Rate, labels: Optional[Tuple[str, str]] = None) -> List[Reaction]:
    """Create forward/backward Reaction objects from a reversible equation.

    Parameters
    ----------
    eq : str
        Reaction equation containing the reversible arrow "<->".
    kf : str or int or float or sympy.Symbol
        Forward reaction rate parameter.
    kr : str or int or float or sympy.Symbol
        Reverse reaction rate parameter.
    labels : tuple of (str, str), optional
        Pair of labels (label_forward, label_reverse). If omitted, empty labels
        are used.

    Returns
    -------
    list of Reaction
        Two irreversible reactions [forward, reverse] corresponding to the
        reversible equation.
    """
    arrow = "<->"
    lhs, rhs = eq.split(arrow)
    r1 = Reaction(_parse_side(lhs), _parse_side(rhs), kf, labels[0] if labels else "")
    r2 = Reaction(_parse_side(rhs), _parse_side(lhs), kr, labels[1] if labels else "")
    return [r1, r2]

