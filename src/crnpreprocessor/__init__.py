"""
CRNPreprocessor: tools for analysing and reporting on chemical reaction networks,
with optional non-dimensionalisation via CRNNondim.
"""

__all__ = [
    "reaction",
    "reversible",
    "Reaction",
    "CRNAnalyser",
    "LatexGenerator",
    "preprocess_crns",
    "build_mass_action_system",
    "find_conserved_quantities",
    "solve_conserved_expressions",
    "nondimensionalise_system",
    "extract_V_structure",
    "auto_nondimensionalise",
    "find_optimal_nondim",
    "analyse_results",
    "crnnondim",
]

CITATION = """
************************************************************************************************************************************
Automated Preprocessing of Chemical Reaction Networks with CRNPreprocessor.
If you use this software in your research, please cite it as appropriate for your work.
Georgio Hawi and Martin Wechselberger. Automated Preprocessing of Chemical Reaction Networks with CRNPreprocessor, 2026.
************************************************************************************************************************************
"""

def _print_citation_once() -> None:
    # This ensures the banner only prints once per Python process
    """Print the package citation banner at most once per Python process.

    This helper is intended for opt-in user-facing citation output. It records a
    sentinel attribute on the function object so subsequent calls are no-ops.

    Returns
    -------
    None
        The citation banner is printed to standard output on the first call only.
    """
    if not getattr(_print_citation_once, "_already_printed", False):
        print(CITATION)
        _print_citation_once._already_printed = True

# Citation output is opt-in; importing the package does not print the banner.
#_print_citation_once()

def __getattr__(name: str):
    """Dynamically resolve public API symbols on first access.

    This module exposes a light-weight top-level API while deferring imports of
    heavier submodules until their symbols are actually used.

    Parameters
    ----------
    name : str
        Attribute name requested from this module.

    Returns
    -------
    object
        The requested attribute (e.g., functions/classes re-exported from
        submodules).

    Raises
    ------
    AttributeError
        If name is not part of the supported public API.
    """

    if name in ("reaction", "reversible", "Reaction"):
        from . import reactions as _rx

        globals().update(
            {
                "reaction": _rx.reaction,
                "reversible": _rx.reversible,
                "Reaction": _rx.Reaction,
            }
        )
        return globals()[name]

    if name in (
        "build_mass_action_system",
        "find_conserved_quantities",
        "solve_conserved_expressions",
        "nondimensionalise_system",
        "extract_V_structure",
        "auto_nondimensionalise",
    ):
        from . import analysis_sections as _as

        globals().update(
            {
                "build_mass_action_system": _as.build_mass_action_system,
                "find_conserved_quantities": _as.find_conserved_quantities,
                "solve_conserved_expressions": _as.solve_conserved_expressions,
                "nondimensionalise_system": _as.nondimensionalise_system,
                "extract_V_structure": _as.extract_V_structure,
                "auto_nondimensionalise": _as.auto_nondimensionalise,
            }
        )
        return globals()[name]

    if name == "CRNAnalyser":
        from .analyser import CRNAnalyser as _CRNAnalyser

        globals()["CRNAnalyser"] = _CRNAnalyser
        return _CRNAnalyser

    if name == "LatexGenerator":
        from .latex_generator import LatexGenerator as _LatexGenerator

        globals()["LatexGenerator"] = _LatexGenerator
        return _LatexGenerator

    if name == "preprocess_crns":
        from .pipeline import preprocess_crns as _preprocess_crns

        globals()["preprocess_crns"] = _preprocess_crns
        return _preprocess_crns

    if name in ("find_optimal_nondim", "analyse_results", "crnnondim"):
        import crnnondim as _crn
        from crnnondim.find_optimal_nondim import find_optimal_nondim as _find_optimal_nondim
        from crnnondim.analyse_results import analyse_results as _analyse_results

        globals().update(
            {
                "crnnondim": _crn,
                "find_optimal_nondim": _find_optimal_nondim,
                "analyse_results": _analyse_results,
            }
        )
        return globals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # Make CRNPreprocessor and auto-complete aware of the public API
    """List available attributes for auto-completion and introspection.

    Returns
    -------
    list of str
        Sorted list of names exposed by this module, including lazily loaded
        symbols.
    """
    return sorted(set(list(globals().keys()) + __all__))
