from typing import List, Dict, Any, Optional, Union
from collections.abc import Mapping
import re, textwrap
from pathlib import Path
from .analyser import CRNAnalyser
from .codegen import write_codegen_artifacts
def _latex_escape_text(value: str) -> str:
    """Escape text-mode LaTeX specials."""
    repl = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "{": r"\{", "}": r"\}", "$": r"\$", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(repl.get(ch, ch) for ch in str(value))


def _generate_combined_document(subsections: List[str], title: str) -> str:
    """Assemble a full LaTeX document from per-system subsection strings.

    Parameters
    ----------
    subsections : list of str
        LaTeX fragments, each expected to begin with a \\subsection{...}.
    title : str
        Document title inserted into the LaTeX preamble.

    Returns
    -------
    str
        Complete LaTeX document source including preamble, all subsections, and a
        bibliography stub.
    """
    header = textwrap.dedent(r"""
        \documentclass[12pt]{article}
        \usepackage[utf8]{inputenc}
        \usepackage[T1]{fontenc}
        \usepackage{amsthm}
        \usepackage{bm}
        \usepackage{mathrsfs}
        \usepackage[english]{babel}
        \usepackage[left=0.65in,right=0.65in,top=0.7in,bottom=0.7in]{geometry}
        \usepackage{amssymb,mathtools}
        \setcounter{MaxMatrixCols}{50}
        \numberwithin{equation}{section}
        \allowdisplaybreaks
        \usepackage{graphicx}
        \usepackage{float}
        \floatstyle{plaintop}
        \restylefloat{table}
        \usepackage[unicode]{hyperref}
        \usepackage[nameinlink]{cleveref}
        \hypersetup{
            colorlinks=true,
            linkcolor=blue,
            citecolor=blue,
            filecolor=magenta,
            urlcolor=cyan
            }
        \usepackage{authblk}
        \usepackage{setspace}
        \newtheorem{theorem}{Theorem}[section]
        \theoremstyle{definition}
        \newtheorem{definition}{Definition}
        \singlespacing
        \usepackage[final]{microtype}
        \fussy
        \setlength{\emergencystretch}{3em}
        \tolerance=1000
        \newsavebox{\measurebox}
        \newcommand{\fitRHS}[1]{%
        \sbox{\measurebox}{$\displaystyle #1$}%
        \ifdim\wd\measurebox > 0.9\linewidth
            \resizebox{0.9\linewidth}{!}{\usebox{\measurebox}}%
        \else
            \usebox{\measurebox}%
        \fi
        }
        \usepackage{calc}
        \newsavebox{\resizeboxaltbox}
        \newcommand{\resizeboxalt}[3]{%
        \sbox{\resizeboxaltbox}{#3}%
        \ifdim\wd\resizeboxaltbox>#1\relax
            \resizebox{#1}{#2}{\usebox{\resizeboxaltbox}}%
        \else
            \usebox{\resizeboxaltbox}%
        \fi
        }
        \newcommand{\set}[1]{\left\{#1\right\}}
        \let\vec\mathbf
        \usepackage[numbers,square,sort&compress]{natbib}
        \def\subsectionautorefname{section}
        \begin{document}
        \title{""" + _latex_escape_text(title) + r"""}
        \author{}
        \date{}
        \maketitle
        \section{CRN Preprocessing and Setup}
        Throughout this work, we assume that $0$ is included in the set of natural numbers.
        \subsection{Setup and Law of Mass Action}
        Chemical reaction networks (CRNs) abiding by mass-action kinetics can be represented by a system of ordinary differential equations (ODEs) of the form
        \begin{equation}
        \frac{d\mathbf{X}}{dT} = SV(\mathbf{X}), \label{maincrnform}
        \end{equation}
        where $\mathbf{X}\in\mathbb{R}^n_{\geq 0}$ represents a vector of dimensional species concentrations and $T$ is dimensional time. Additionally, $S$ is an $n \times m$ integer matrix encoding the reaction-network structure referred to as the stoichiometric matrix, where $m$ is the number of directed reaction channels. The corresponding reaction vector $V(\mathbf{X}) \in \mathbb{R}^{m}_{\geq 0}$ encodes relevant reactions alongside their rate constants, which, by the law of mass action, can be expressed in the form
        \begin{equation}
        V_j(\mathbf{X}) = k_j \prod_{i=1}^n X_i^{\nu_{ij}},\quad k_j>0, \nu_{ij}\in \mathbb{N}, \label{eq:rates}
        \end{equation}
        where $k_j$ is the rate constant corresponding to reaction $j$, and $\nu=(\nu_{ij})$ is a reactant matrix. We assume that each column of $S$ is nonzero, so that every active reaction has at least one participating species (reactant or product), thereby allowing zeroth-order reactions of the form $\emptyset \to X_i$. We also assume that every species undergoes a nonzero net stoichiometric change in at least one reaction, so that each row of $S$ is nonzero.
        \subsection{Non-dimensionalisation\label{dimanalysistheory}}
        We can non-dimensionalise \eqref{maincrnform} by rescaling time and species via
        \begin{align}
            T &= K_{T}t, \label{Tscaling}\\
            X_i &= K_i x_{i}, \quad \text{for $i \in \mathcal{I}:=\set{1,\dots,n}$,} \label{Xscaling}
        \end{align}
        where $K_i>0$ for all $i \in \mathcal{I}$ are species scales, $K_T>0$ is a time scale, and we denote $\mathbf{x}=[x_1,x_2,\dots,x_{n}]^\intercal$. Importantly, $t$ and all elements in $\mathbf{x}$ are dimensionless. \\~\\
        It is easy to see that \eqref{Xscaling} is equivalent to
        \begin{equation}
            \mathbf{X} = \mathcal{K}\mathbf{x}, \quad \text{where $\mathcal{K}=\operatorname{diag}\left(\left(K_i\right)_{i\in\mathcal{I}}\right)$}.
        \end{equation}
        We note that in general, if $\mathbf{X} = \mathcal{K}\mathbf{x}$, where $\mathcal{K}$ is diagonal and invertible, and $T=K_T t$, then
        \begin{equation}
            \frac{d\mathbf{x}}{dt} = \mathcal{K}^{-1}\frac{d\mathbf{X}}{dt} = \mathcal{K}^{-1}K_T\frac{d\mathbf{X}}{dT} = \mathcal{K}^{-1}SK_TV(\mathcal{K}\mathbf{x}) = \tilde{S}\tilde{V}(\mathbf{x}), \label{nondimform}
        \end{equation}
        where $\mathcal{K}^{-1}=\operatorname{diag}\left(\left(K_i^{-1}\right)_{i\in\mathcal{I}}\right)$. In practice, it is natural to set $K_i=X_i(0)$ if $X_i(0)>0$, so that $x_i(0)=1$, and to choose the remaining rescaling factors from this set of $K_i$. This normalises the nonzero initial values, although the magnitudes attained later depend on the dynamics.
        \subsection{Conservation Laws\label{conslawtheory}}
        We must also consider that the network structure encoded in the $n\times m$ stoichiometric matrix $\tilde{S}$, where $m$ is the number of reaction channels, may contain redundancies due to $\tilde{S}$ not being full row rank. Thus, the unrestricted stoichiometric dynamics evolve in an $r$-dimensional invariant affine space of $\mathbb{R}^n$, where $r=\operatorname{rank}(\tilde{S})$, and the physical dynamics are restricted to its intersection with the non-negative orthant. \\~\\
        We assume that $1\leq r < n$, so that $\tilde{S}$ is not full row rank. This implies there exists a corresponding $(n-r)\times n$ matrix, $L$, such that $\operatorname{rank}(L) = n-r$, and $L\tilde{S} = \mathbb{O}_{n-r,m}$. Thus, the rows of $L$ form a basis of the left nullspace of $\tilde{S}$, and from \eqref{nondimform}, we have that $\frac{d\mathbf{x}}{dt} = \tilde{S}\tilde{V}(\mathbf{x})$, so that $L \frac{d\mathbf{x}}{dt} = \mathbb{O}_{n-r}$. Thus, the row space of $L$ is the orthogonal complement of the stoichiometric subspace, while the initial condition $\mathbf{x}_0$ determines the invariant affine translate and the corresponding non-negative stoichiometric compatibility class, defined in \Cref{nonnegstoichclass}.
        \begin{definition}\label{nonnegstoichclass}
            The dimensionless \textbf{non-negative stoichiometric compatibility class} of the CRN defined in \eqref{nondimform} is given by
            \begin{equation}
            \mathcal{A}_{\tilde{S}}:= \set{\mathbf{x}\in\mathbb{R}^n_{\geq 0} \mid L(\mathbf{x}-\mathbf{x}_0)=\mathbb{O}_{n-r}}. \label{nonnegstoichclasseqn}
            \end{equation}
        \end{definition}
        The unrestricted affine stoichiometric space is obtained by replacing $\mathbb{R}^n_{\geq 0}$ by $\mathbb{R}^n$ in \eqref{nonnegstoichclasseqn}. Clearly, $\mathcal{A}_{\tilde{S}}$ defines $n-r$ independent linear conservation laws, corresponding to conserved quantities given by the components of $L\mathbf{x}$. These conservation laws can be solved simultaneously as a graph over $r$ retained coordinates. If $\Phi$ denotes the corresponding reconstruction map, the physical reduced chart domain is
        \begin{equation}
            \mathcal{D}_y:=\left\{\mathbf{y}\in\mathbb{R}^r_{\geq 0}\,\middle|\,\Phi(\mathbf{y})\in\mathbb{R}^n_{\geq 0}\right\}.
        \end{equation}
        This gives an exact $r$-dimensional model reduction on $\mathcal{D}_y$ to
        \begin{equation}
            \frac{d\mathbf{y}}{dt}=\hat{S}\hat{V}(\mathbf{y}), \label{preprocessedeqn}
        \end{equation}
        where $\hat{S}$ is a full rank $r \times m$ matrix, and $\hat{V}(\mathbf{y})$ is the transformed dimensionless reaction vector.
        \section{Biological Systems}
        """)
    
    footer = textwrap.dedent(r"""
    \begin{thebibliography}{99}
    \bibitem{CRNNondimpaper}
        Georgio Hawi and Martin Wechselberger, \textit{Algorithmic Non-dimensionalisation of Polynomial Dynamical Systems with CRNNondim}, arXiv:2611.04127, 2026. \url{https://arxiv.org/abs/2611.04127}.
    \bibitem{CRNPreprocessorpaper}
        Georgio Hawi and Martin Wechselberger, \textit{Automated Preprocessing of Chemical Reaction Networks with CRNPreprocessor}, arXiv:2612.15902, 2026. \url{https://arxiv.org/abs/2612.15902}.
    \end{thebibliography}
    \end{document}""")
    body = "".join(subsections)
    matrix_columns = max([50] + [
        len(re.split(r"(?<!\\)&", row))
        for _, matrix in re.findall(r"\\begin\{([bpBvV]?matrix)\}(.*?)\\end\{\1\}", body, re.S)
        for row in matrix.split(r"\\")
    ])
    if matrix_columns > 50:
        header = header.replace(r"\setcounter{MaxMatrixCols}{50}",
                                rf"\setcounter{{MaxMatrixCols}}{{{matrix_columns}}}")
    return re.sub(r'^\s*\n', '', header + body + footer, count=1)

def determine_out_path(outdir):
    """Convert an output directory argument into a pathlib.Path.

    Parameters
    ----------
    outdir : str or pathlib.Path
        Output directory path.

    Returns
    -------
    pathlib.Path
        Normalised output directory path.
    """
    out_path = Path(outdir)
    return out_path

# ---------------------------------------------------------------------------
# Optional-argument helpers (used by preprocess_crns)
# ---------------------------------------------------------------------------

def _normalise_per_system_arg(arg: Any, n_systems: int, arg_name: str) -> List[Any]:
    """Normalise an argument to a per-system list.

    Parameters
    ----------
    arg : object or list/tuple
        Value specified either once (applied to all systems) or as a list/tuple with
        one entry per system.
    n_systems : int
        Number of systems being processed.
    arg_name : str
        Name used in error messages.

    Returns
    -------
    list
        List of length n_systems containing per-system values.

    Raises
    ------
    ValueError
        If arg is a list/tuple but its length does not match n_systems.
    """
    if isinstance(arg, (list, tuple)):
        if len(arg) != n_systems:
            raise ValueError(
                f"{arg_name} must be a single value or a list/tuple of length {n_systems} "
                f"(got length {len(arg)})."
            )
        return list(arg)
    return [arg] * n_systems

def _canonicalise_basis_type(basis_type: Any) -> str:
    """Canonicalise the CRNNondim exponent-basis type."""
    if not isinstance(basis_type, str):
        raise TypeError("basis_type must be a string ('Laurent' or 'Polynomial').")
    lookup = {"laurent": "Laurent", "polynomial": "Polynomial"}
    val = lookup.get(basis_type.strip().lower(), basis_type)
    if val not in ("Laurent", "Polynomial"):
        raise ValueError("basis_type must be either 'Laurent' or 'Polynomial'.")
    return val

def _normalise_basis_type_arg(arg: Any, n_systems: int) -> List[str]:
    """Normalise basis_type to one canonical entry per system."""
    if isinstance(arg, (list, tuple)) and len(arg) == 1 and n_systems != 1:
        arg = arg[0]
    return [_canonicalise_basis_type(v) for v in _normalise_per_system_arg(arg, n_systems, "basis_type")]

def _safe_file_slug(value: Any) -> str:
    """Return a filesystem-safe lowercase slug for generated artifact names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip().lower())

def _combined_basis_slug(basis_values: List[str], indices: List[int]) -> str:
    vals = [_safe_file_slug(basis_values[i]) for i in indices]
    uniq = list(dict.fromkeys(vals))
    return uniq[0] if len(uniq) == 1 else "mixed"

def _validate_solver_opts(solver_opts: Any) -> None:
    # CRNNondim accepts a dict-like Mapping (passed to scipy.solve_ivp via utils._simulate).
    """Validate a solver-options mapping.

    Parameters
    ----------
    solver_opts : collections.abc.Mapping or None
        Mapping of keyword arguments forwarded to SciPy solve_ivp (via the
        numeric simulation utilities), or None to use defaults.

    Returns
    -------
    None
        The function returns None and raises on invalid input.

    Raises
    ------
    TypeError
        If solver_opts is not None and is not a mapping.
    """
    if solver_opts is None:
        return
    if not isinstance(solver_opts, Mapping):
        raise TypeError("solver_opts must be a dict-like mapping of scipy.solve_ivp options, or None.")

def _validate_verbose(verbose: Any) -> None:
    """Validate a verbosity flag.

    Parameters
    ----------
    verbose : bool
        Verbosity flag.

    Returns
    -------
    None
        The function returns None and raises on invalid input.

    Raises
    ------
    TypeError
        If verbose is not a boolean.
    """
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a boolean (True/False).")


def _normalise_state_vars_override(arg: Any, n_systems: int) -> List[Optional[List[Any]]]:
    """Normalise an optional state-variable ordering override to a per-system list.

    This normalises state-variable ordering overrides to the per-system format expected by CRNAnalyser:
    - None applies no override to any system;
    - for a single system, a flat sequence is treated as that system's order;
    - for multiple systems, a length-n_systems nested list/tuple is treated as
      per-system overrides; otherwise a single flat order is broadcast.
    """
    if arg is None:
        return [None] * n_systems
    if n_systems == 1:
        try:
            return [list(arg)]
        except TypeError:
            return [[arg]]
    if isinstance(arg, (list, tuple)) and len(arg) == n_systems:
        out: List[Optional[List[Any]]] = []
        nested = True
        for item in arg:
            if item is None:
                out.append(None)
                continue
            if isinstance(item, (list, tuple)):
                out.append(list(item))
            else:
                nested = False
                break
        if nested:
            return out
    try:
        vals = list(arg)
    except TypeError:
        vals = [arg]
    return [list(vals) for _ in range(n_systems)]


def _normalise_dimensionally_consistent_sets_arg(arg: Any, n_systems: int) -> List[Any]:
    """Normalise dimensional partitions to one value per system."""
    if arg is None:
        return [None] * n_systems

    def _is_partition(value: Any) -> bool:
        return isinstance(value, (list, tuple)) and all(
            isinstance(group, (set, frozenset)) for group in value
        )

    if _is_partition(arg):
        return [arg] * n_systems
    if (
        isinstance(arg, (list, tuple))
        and len(arg) == n_systems
        and all(value is None or _is_partition(value) for value in arg)
    ):
        return list(arg)
    raise ValueError(
        "dimensionally_consistent_sets must be a list of sets, or one such list per system."
    )


def _canonicalise_reduction_method(method: Any) -> str:
    """Canonicalise the reduction-selection method string.

    Accepted values are "Magnitude", "Monomial", and "Both" (case-insensitive).

    For backwards compatibility, strings containing "mag" map to "Magnitude",
    strings containing "mono" map to "Monomial", and strings containing "both"
    map to "Both".
    """
    if method is None:
        return "Magnitude"
    if not isinstance(method, str):
        raise TypeError("method must be a string ('Magnitude', 'Monomial', or 'Both').")
    ml = method.strip().lower()
    if "both" in ml:
        return "Both"
    if "mono" in ml:
        return "Monomial"
    if "mag" in ml:
        return "Magnitude"
    raise ValueError(f"Unknown method={method!r}. Expected 'Both', 'Magnitude', or 'Monomial'.")

def perform_analysis(
    systems_list: List[Dict],
    document_title: str = "CRNPreprocessor Analysis",
    outdir: str = "out",
    solver_opts: Optional[Union[dict, List[Optional[dict]]]] = None,
    method: Union[str, List[str]] = "Magnitude",
    nondim_metric: Union[str, List[str]] = "deviation",
    basis_type: Union[str, List[str]] = "Polynomial",
    verbose: Union[bool, List[bool]] = True,
    cached_files: Optional[Union[str, List[Optional[str]]]] = None,
    cache_directory: str = "cache",
    dimensionally_consistent_sets: Optional[Any] = None,
) -> Dict[str, Any]:
    """Analyse one or more CRNs and write a combined LaTeX report.

    Parameters
    ----------
    systems_list : list of dict
        Sequence of system parameter mappings. Each mapping is forwarded to
        crnpreprocessor.analyser.CRNAnalyser and must include at least
        reactions and crn_name entries. Additional optional keys are used
        for labelling and reporting.
    document_title : str, optional
        Title for the generated LaTeX document.
    outdir : str, optional
        Directory to write LaTeX report artifacts into.
    solver_opts : dict or list of dict or None, optional
        SciPy solve_ivp keyword options used by numeric simulation steps.
        When a list is provided, entries are applied per system.
    method : str or list of str, optional
        Reduction-selection method(s) used for conservation-law elimination.
        Allowed values are "Monomial" and "Magnitude". A single
        string applies to all systems; a list/tuple must match systems_list.
    nondim_metric : str or list of str, optional
        Nondimensionalisation metric(s) forwarded to CRNNondim. Allowed values
        are "deviation" and "maximum". A single string applies to all systems;
        a list/tuple must match systems_list.
    basis_type : str or list of str, optional
        CRNNondim exponent-basis type(s). Allowed values are "Polynomial" and
        "Laurent". A single value applies to all systems; a one-element list is
        also broadcast across multiple systems.
    verbose : bool or list of bool, optional
        Verbosity flag(s) controlling per-system progress output.
    cached_files : str or list of str or None, optional
        Optional path(s) to cached CRNNondim results (pickle files). When a list is
        provided, entries correspond to systems_list elements.
    cache_directory : str, optional
        Directory used to resolve cache files when cached_files entries are not provided.
    dimensionally_consistent_sets : list of sets or per-system list, optional
        Partition of the state variables into sets with the same dimensions.
        If None, all state variables are assumed to have the same dimensions.

    Returns
    -------
    dict
        Dictionary with keys:

        "latex_report" : str
            Combined LaTeX document source.
        "analysers" : list of CRNAnalyser
            Per-system analyser instances used to build the report.
    """

    n_systems = len(systems_list)
    solver_opts_list = _normalise_per_system_arg(solver_opts, n_systems, "solver_opts")
    method_list = _normalise_per_system_arg(method, n_systems, "method")
    nondim_metric_list = _normalise_per_system_arg(nondim_metric, n_systems, "nondim_metric")
    basis_type_list = _normalise_basis_type_arg(basis_type, n_systems)
    verbose_list = _normalise_per_system_arg(verbose, n_systems, "verbose")
    cached_files_list = _normalise_per_system_arg(cached_files, n_systems, "cached_files")
    dimensional_sets_list = _normalise_dimensionally_consistent_sets_arg(
        dimensionally_consistent_sets, n_systems
    )

    # Validate method strings and canonicalise once (so downstream always sees "Magnitude"/"Monomial")
    for mth in method_list:
        _canonicalise_reduction_method(mth)
    method_list = [_canonicalise_reduction_method(mth) for mth in method_list]

    # Validate per-system options (mirrors CRNNondim style checks).
    for i in range(n_systems):
        _validate_solver_opts(solver_opts_list[i])
        _validate_verbose(verbose_list[i])
        ndm = str(nondim_metric_list[i]).strip().lower()
        if ndm not in ("deviation", "maximum"):
            raise ValueError(f"Unknown nondim_metric={nondim_metric_list[i]!r}. Expected 'deviation' or 'maximum'.")
        nondim_metric_list[i] = ndm

    artifact_names = [re.sub(r"[^A-Za-z0-9._-]+", "_", str(system.get("crn_name") or system.get("model_name")).strip())
                      for system in systems_list]
    artifact_stems = [(artifact_names[i], nondim_metric_list[i], basis_type_list[i], method_list[i])
                      for i in range(n_systems)]
    if len(set(artifact_stems)) != len(artifact_stems) or "report" in artifact_names:
        raise ValueError("Model names would overwrite an output artifact or combined report; use distinct crn_name values other than 'report'.")

    all_subsections: List[str] = []
    analysers: List[CRNAnalyser] = []
    report_labels = set()

    for i, system_params in enumerate(systems_list):
        # Display name used in verbose messages
        sys_name = (
            system_params.get("crn_name")
            or system_params.get("model_name")
            or system_params.get("name")
            or f"System {i+1}"
        )

        if verbose_list[i]:
            mth = method_list[i]
            if mth == "Magnitude":
                suffix = " (magnitude-based)"
            elif mth == "Monomial":
                suffix = " (monomial-based)"
            else:
                suffix = " (both-based)"
            print(f"***************** Analysis for {sys_name}{suffix} commencing ***************")

        # Apply per-system CRNNondim options (override any values present in system_params).
        system_params_with_opts = dict(system_params)
        # Attach per-system optional args used by CRNAnalyser
        system_params_with_opts["solver_opts"] = solver_opts_list[i]
        system_params_with_opts["reduction_method"] = method_list[i]
        system_params_with_opts["verbose"] = verbose_list[i]
        system_params_with_opts["nondim_metric"] = nondim_metric_list[i]
        system_params_with_opts["basis_type"] = basis_type_list[i]
        # Cached file path (optional)
        system_params_with_opts["cached_file"] = cached_files_list[i]
        system_params_with_opts["cache_directory"] = cache_directory
        if dimensional_sets_list[i] is not None:
            system_params_with_opts["dimensionally_consistent_sets"] = dimensional_sets_list[i]

        analyser = CRNAnalyser(**system_params_with_opts)
        analyser.run_analysis()
        analysers.append(analyser)

        # Generate just the subsection content (without document structure)
        subsection_content = analyser._generate_subsection_content()
        labels = set(re.findall(r"\\label\{([^}]+)\}", subsection_content))
        if labels.intersection(report_labels):
            raise ValueError("Model names produce duplicate LaTeX labels in the combined report; use distinct crn_name values.")
        report_labels.update(labels)
        all_subsections.append(subsection_content)

        # Write a per-system LaTeX artifact using the same naming convention as the other outputs.
        out_path = determine_out_path(outdir=outdir)
        out_path.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(analyser.crn_name or analyser.model_name).strip())
        metric_slug = _safe_file_slug(analyser.nondim_metric)
        basis_slug = _safe_file_slug(analyser.basis_type)
        method_slug = _safe_file_slug(analyser.reduction_method)
        tex_path = out_path / f"{safe_name}_{metric_slug}_{basis_slug}_{method_slug}.tex"
        tex_path.write_text(_generate_combined_document([subsection_content], document_title).rstrip("\n"), encoding="utf-8")

        # Export preprocessing analysis to a .pkl file.
        analyser.export_preprocessed_model(output_dir=outdir)
        
        if verbose_list[i]:
            mth = method_list[i]
            if mth == "Magnitude":
                suffix = " (magnitude-based)"
            elif mth == "Monomial":
                suffix = " (monomial-based)"
            else:
                suffix = " (both-based)"
            print(f"***************** Analysis for {sys_name}{suffix} finished *****************\n")

    # Combine all subsections under one document
    combined_latex = _generate_combined_document(all_subsections, document_title)
    out_path = determine_out_path(outdir=outdir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "report.tex", "w") as f:
        f.write(combined_latex.rstrip("\n"))

    if any(verbose_list):
        unique_methods = set(method_list)
        if len(unique_methods) == 1:
            only = next(iter(unique_methods))
            if only == "Magnitude":
                print("LaTeX report (magnitude-based) generated")
            elif only == "Monomial":
                print("LaTeX report (monomial-based) generated")
            else:
                print("LaTeX report generated")
        else:
            print("LaTeX report generated")
    return {"latex_report": combined_latex, "analysers": analysers}

def preprocess_crns(
    systems_list,
    document_title: str = "CRNPreprocessor Analysis",
    outdir: str = "out",
    solver_opts: Optional[Union[dict, List[Optional[dict]]]] = None,
    method: Union[str, List[str]] = "Magnitude",
    nondim_metric: Union[str, List[str]] = "deviation",
    basis_type: Union[str, List[str]] = "Polynomial",
    verbose: Union[bool, List[bool]] = True,
    state_vars: Optional[Any] = None,
    cached_files: Optional[Union[str, List[Optional[str]]]] = None,
    cache_directory: str = "cache",
    dimensionally_consistent_sets: Optional[Any] = None,
    n_jobs: Optional[int] = None,
):
    """Analyse one or more CRNs and write report/code artifacts.

    This is a convenience wrapper around perform_analysis that also
    writes Python code-generation artifacts for each analysed system.

    Parameters
    ----------
    systems_list : Mapping or list of Mapping
        Single system parameter mapping, or a list of per-system mappings
        accepted by crnpreprocessor.analyser.CRNAnalyser.
    document_title : str, optional
        Title for the combined LaTeX document.
    outdir : str, optional
        Output directory for per-system reports and generated code artifacts.
    solver_opts : dict or list of dict or None, optional
        SciPy solve_ivp keyword options passed through to numeric runs.
    method : str or list of str, optional
        Reduction-selection method(s) used for conservation-law elimination.
        Allowed values are "Both", "Monomial", and "Magnitude". A single
        string applies to all systems; a list/tuple must match systems_list.
        If any entry is "Both", the corresponding system is processed twice
        (once with "Monomial" and once with "Magnitude"), and two LaTeX
        reports are written with names including the nondim metric, basis type,
        and method. Redundant combined reports are removed for single-system runs.
        Per-system LaTeX artifacts use the naming
        convention <crn_name>_<nondim_metric>_<basis_type>_<method>.tex.
    nondim_metric : str or list of str, optional
        Nondimensionalisation metric(s) forwarded to CRNNondim. Allowed values
        are "deviation" and "maximum". A single string applies to all systems;
        a list/tuple must match systems_list.
    basis_type : str or list of str, optional
        CRNNondim exponent-basis type(s). Allowed values are "Polynomial" and
        "Laurent". Defaults to "Polynomial". A single value applies to all
        systems; a one-element list is also broadcast across multiple systems.
    verbose : bool or list of bool, optional
        Verbosity flag(s) controlling progress output during analysis.
    state_vars : sequence or per-system sequence of sequences, optional
        Optional species-order override(s), normalised per system and forwarded as
        state_vars_order. For a single system, a flat sequence is interpreted 
        as that system's desired species order. For multiple systems, 
        provide either a nested list/tuple of per-system orders or a 
        single flat order to broadcast. When provided, each order is forwarded 
        as state_vars_order. This reorders the output after chart selection;
        index-based tie-breaks use the original species order.
    cached_files : str or list of str or None, optional
        Optional pickle cache path(s) for CRNNondim results.
    cache_directory : str, optional
        Default cache directory used when a per-system cached file is not provided.
    dimensionally_consistent_sets : list of sets or per-system list, optional
        Partition of the state variables into sets with the same dimensions.
        If None, all state variables are assumed to have the same dimensions.
    n_jobs : int or None, optional
        Maximum CRNNondim assignment workers per system. None selects
        automatically; 1 runs serially. CRNNondim applies CPU and assignment
        limits. Systems are processed sequentially. Cached nondimensionalisations
        are reused without starting assignment workers.

    Returns
    -------
    dict
        If method does not include "Both", returns the usual result dictionary
        containing "latex_report" and "analysers".

        If method includes "Both", returns a dictionary with keys
        "monomial" and "magnitude", each containing a result dictionary
        like the non-"Both" case.
    """
    # Allow a single Mapping to be passed for convenience
    if isinstance(systems_list, Mapping):
        systems_list = [systems_list]

    n_systems = len(systems_list)
    state_vars_list = _normalise_state_vars_override(state_vars, n_systems)
    dimensional_sets_list = _normalise_dimensionally_consistent_sets_arg(
        dimensionally_consistent_sets, n_systems
    )
    systems_list = [dict(sys) for sys in systems_list]
    for i in range(n_systems):
        systems_list[i]["n_jobs"] = n_jobs
        if state_vars_list[i] is not None:
            systems_list[i]["state_vars_order"] = list(state_vars_list[i])

    # Validate and canonicalise method values up-front
    method_list = _normalise_per_system_arg(method, n_systems, "method")
    method_list = [_canonicalise_reduction_method(mth) for mth in method_list]

    nondim_metric_list = _normalise_per_system_arg(nondim_metric, n_systems, "nondim_metric")
    nondim_metric_list = [str(ndm).strip().lower() for ndm in nondim_metric_list]
    if any(ndm not in ("deviation", "maximum") for ndm in nondim_metric_list):
        raise ValueError("nondim_metric must be 'deviation' or 'maximum'.")
    basis_type_list = _normalise_basis_type_arg(basis_type, n_systems)

    def _combined_metric_slug(indices):
        vals = [nondim_metric_list[i] for i in indices]
        uniq = list(dict.fromkeys(vals))
        return uniq[0] if len(uniq) == 1 else "mixed"

    def _combined_report_basis_slug(indices):
        return _combined_basis_slug(basis_type_list, indices)
    
    out_path = determine_out_path(outdir=outdir)
    out_path.mkdir(parents=True, exist_ok=True)

    # "Both" path: run each required method pass and write separate reports
    if "Both" in method_list:
        solver_opts_list = _normalise_per_system_arg(solver_opts, n_systems, "solver_opts")
        verbose_list = _normalise_per_system_arg(verbose, n_systems, "verbose")
        cached_files_list = _normalise_per_system_arg(cached_files, n_systems, "cached_files")

        monomial_indices = [i for i, mth in enumerate(method_list) if mth in ("Monomial", "Both")]
        magnitude_indices = [i for i, mth in enumerate(method_list) if mth in ("Magnitude", "Both")]

        results: Dict[str, Any] = {}

        if monomial_indices:
            systems_mono = [systems_list[i] for i in monomial_indices]
            solver_mono = [solver_opts_list[i] for i in monomial_indices]
            verbose_mono = [verbose_list[i] for i in monomial_indices]
            cached_mono = [cached_files_list[i] for i in monomial_indices]
            methods_mono = ["Monomial"] * len(monomial_indices)

            res_mono = perform_analysis(
                systems_list=systems_mono,
                document_title=document_title,
                outdir=outdir,
                solver_opts=solver_mono,
                method=methods_mono,
                verbose=verbose_mono,
                nondim_metric=[nondim_metric_list[i] for i in monomial_indices],
                basis_type=[basis_type_list[i] for i in monomial_indices],
                cached_files=cached_mono,
                cache_directory=cache_directory,
                dimensionally_consistent_sets=[dimensional_sets_list[i] for i in monomial_indices],
            )

            mono_report = out_path / f"report_{_combined_metric_slug(monomial_indices)}_{_combined_report_basis_slug(monomial_indices)}_monomial.tex"
            tmp_report = out_path / "report.tex"
            if n_systems == 1:
                if tmp_report.exists():
                    tmp_report.unlink()
                if mono_report.exists():
                    mono_report.unlink()
            elif tmp_report.exists():
                tmp_report.replace(mono_report)
            else:
                mono_report.write_text(res_mono.get("latex_report", ""), encoding="utf-8")

            if "analysers" in res_mono:
                for analyser in res_mono["analysers"]:
                    write_codegen_artifacts(analyser, out_path)

            results["monomial"] = res_mono

        if magnitude_indices:
            systems_mag = [systems_list[i] for i in magnitude_indices]
            solver_mag = [solver_opts_list[i] for i in magnitude_indices]
            verbose_mag = [verbose_list[i] for i in magnitude_indices]
            cached_mag = [cached_files_list[i] for i in magnitude_indices]
            methods_mag = ["Magnitude"] * len(magnitude_indices)

            res_mag = perform_analysis(
                systems_list=systems_mag,
                document_title=document_title,
                outdir=outdir,
                solver_opts=solver_mag,
                method=methods_mag,
                verbose=verbose_mag,
                nondim_metric=[nondim_metric_list[i] for i in magnitude_indices],
                basis_type=[basis_type_list[i] for i in magnitude_indices],
                cached_files=cached_mag,
                cache_directory=cache_directory,
                dimensionally_consistent_sets=[dimensional_sets_list[i] for i in magnitude_indices],
            )

            mag_report = out_path / f"report_{_combined_metric_slug(magnitude_indices)}_{_combined_report_basis_slug(magnitude_indices)}_magnitude.tex"
            tmp_report = out_path / "report.tex"
            if n_systems == 1:
                if tmp_report.exists():
                    tmp_report.unlink()
                if mag_report.exists():
                    mag_report.unlink()
            elif tmp_report.exists():
                tmp_report.replace(mag_report)
            else:
                mag_report.write_text(res_mag.get("latex_report", ""), encoding="utf-8")

            if "analysers" in res_mag:
                for analyser in res_mag["analysers"]:
                    write_codegen_artifacts(analyser, out_path)

            results["magnitude"] = res_mag

        # Consolidated user-facing messages
        any_verbose = any(_normalise_per_system_arg(verbose, n_systems, "verbose"))
        if any_verbose:
            print("Code generation complete")
            print("\nAnalysis complete!")
        return results

    # Default path: behaviour unchanged (single-method analysis)
    result = perform_analysis(
        systems_list=systems_list,
        document_title=document_title,
        outdir=outdir,
        solver_opts=solver_opts,
        method=method_list if isinstance(method, (list, tuple)) else method_list[0],
        nondim_metric=nondim_metric,
        basis_type=basis_type_list,
        verbose=verbose,
        cached_files=cached_files,
        cache_directory=cache_directory,
        dimensionally_consistent_sets=dimensional_sets_list,
    )
    report_metric_slug = nondim_metric_list[0] if len(set(nondim_metric_list)) == 1 else "mixed"
    report_basis_slug = _combined_basis_slug(basis_type_list, list(range(n_systems)))
    report_method_slug = method_list[0].strip().lower() if len(set(method_list)) == 1 else "mixed"
    named_report = out_path / f"report_{report_metric_slug}_{report_basis_slug}_{report_method_slug}.tex"
    tmp_report = out_path / "report.tex"
    if n_systems == 1:
        if tmp_report.exists():
            tmp_report.unlink()
        if named_report.exists():
            named_report.unlink()
    elif tmp_report.exists():
        if named_report.exists():
            named_report.unlink()
        tmp_report.replace(named_report)
    else:
        named_report.write_text(result.get("latex_report", ""), encoding="utf-8")
    if "analysers" in result:
        for analyser in result["analysers"]:
            write_codegen_artifacts(analyser, out_path)

    verbose_list = _normalise_per_system_arg(verbose, n_systems, "verbose")
    if any(verbose_list):
        print("Code generation complete")
        print("\nAnalysis complete!")
    return result

