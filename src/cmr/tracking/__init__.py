"""Provides a generic layer for experiment tracking, tuning, comparison, and export.

This package has no domain-specific imports or metric definitions.
Other ML projects can reuse it directly.
"""
from __future__ import annotations

from .compare import (
    bootstrap_diff_ci,
    compare_runs_or_groups,
    compare_score_tables,
    format_comparison_markdown,
    paired_wilcoxon_comparison,
)
from .env import (
    collect_environment_tags,
    flatten_params,
    git_info,
    sha256_dict,
    sha256_file,
    total_ram_gb,
)
from .export import (
    export_report,
    plot_feature_distributions,
    plot_multi_run_curves,
    plot_optuna_history,
    plot_optuna_importance,
    plot_score_boxplot,
    sanitize_filename_component,
    write_csv_table,
    write_markdown_table,
)
from .groups import aggregate_seed_metrics, run_seed_group
from .logger import SafeTracker, configure_system_metrics, resolve_model_uri
from .store import (
    TrackingTarget,
    build_offline_ui_command,
    check_server_health,
    count_local_runs,
    ensure_local_store_dirs,
    launch_offline_ui,
    local_store_paths,
    read_configured_uri,
    resolve_local_root,
    resolve_tracking_uri,
    sqlite_uri_for_path,
    tracking_status,
)
from .sync import (
    OptunaMergeReport,
    SyncReport,
    can_cleanup_remote,
    check_run_dir_conflict,
    compute_file_hashes,
    import_runs_from_store,
    merge_optuna_db,
    sqlite_backup,
    sync_offline_runs,
    verify_checkpoint_manifest,
    verify_file_hashes,
)
from .tune import (
    TrialReporter,
    apply_params_to_config,
    run_optuna_study,
    sample_from_space,
)

__all__ = [
    "OptunaMergeReport",
    "SafeTracker",
    "SyncReport",
    "TrackingTarget",
    "TrialReporter",
    "aggregate_seed_metrics",
    "apply_params_to_config",
    "bootstrap_diff_ci",
    "build_offline_ui_command",
    "can_cleanup_remote",
    "check_run_dir_conflict",
    "check_server_health",
    "collect_environment_tags",
    "compare_runs_or_groups",
    "compare_score_tables",
    "compute_file_hashes",
    "configure_system_metrics",
    "count_local_runs",
    "ensure_local_store_dirs",
    "export_report",
    "flatten_params",
    "format_comparison_markdown",
    "git_info",
    "import_runs_from_store",
    "launch_offline_ui",
    "local_store_paths",
    "merge_optuna_db",
    "paired_wilcoxon_comparison",
    "plot_feature_distributions",
    "plot_multi_run_curves",
    "plot_optuna_history",
    "plot_optuna_importance",
    "plot_score_boxplot",
    "read_configured_uri",
    "resolve_local_root",
    "resolve_model_uri",
    "resolve_tracking_uri",
    "run_optuna_study",
    "run_seed_group",
    "sample_from_space",
    "sanitize_filename_component",
    "sha256_dict",
    "sha256_file",
    "sqlite_backup",
    "sqlite_uri_for_path",
    "sync_offline_runs",
    "total_ram_gb",
    "tracking_status",
    "verify_checkpoint_manifest",
    "verify_file_hashes",
    "write_csv_table",
    "write_markdown_table",
]
