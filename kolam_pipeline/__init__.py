"""Kolam classification pipeline: data, models, benchmark and duplicate-audit tooling.

Every module is run from the repository root as::

    python -m kolam_pipeline.<subpackage>.<module> [args]

Subpackages: ``data`` (datasets & splits), ``models`` (architectures),
``benchmark`` (training, diagnostics, statistics), ``duplicates`` (leakage checks).
The one-command entry point is ``python -m kolam_pipeline.run_all``.
"""
