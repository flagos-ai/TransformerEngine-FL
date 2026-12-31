#!/usr/bin/env bash
# Enflame-only coverage mode switch: Python-startup coverage.
#
# The Enflame CI image ships enflame_te_bootstrap.pth, which imports
# transformer_engine (and much of its pytorch stack) during interpreter
# startup, before pytest-cov can start tracing. The same image ships
# a1_coverage.pth, sorted before enflame_te_bootstrap.pth, which calls
# coverage.process_startup() when COVERAGE_PROCESS_START is set. Using that
# path records the import-time lines too.
#
# The shared workflow sets pytest-cov options via PYTEST_ADDOPTS; if they
# stay enabled pytest-cov takes over the coverage instance and drops the
# startup data (observed in the Enflame container). In process-start mode we
# strip the --cov* options from PYTEST_ADDOPTS and let the startup coverage
# write parallel fragments, which the existing aggregate job combines.

enflame_enable_process_start_coverage() {
    # Only relevant when the workflow enabled coverage for this job.
    if [ -z "${COVERAGE_FILE:-}" ]; then
        return 0
    fi

    local rc_file="${ENFLAME_COVERAGE_RC:-${RUNNER_TEMP:-/tmp}/enflame-coverage-process-start.rc}"
    cat > "$rc_file" <<'EOF'
[run]
parallel = true
source = transformer_engine
EOF
    export COVERAGE_PROCESS_START="$rc_file"

    # Drop pytest-cov options so they cannot take over the startup instance.
    local kept=()
    local arg
    if [ -n "${PYTEST_ADDOPTS:-}" ]; then
        for arg in ${PYTEST_ADDOPTS}; do
            case "$arg" in
                --cov|--cov=*|--cov-report*|--cov-append|--cov-branch|--cov-config*|--cov-fail-under*)
                    ;;
                *)
                    kept+=("$arg")
                    ;;
            esac
        done
        if [ "${#kept[@]}" -gt 0 ]; then
            export PYTEST_ADDOPTS="${kept[*]}"
        else
            unset PYTEST_ADDOPTS
        fi
    fi

    echo "Enflame startup coverage enabled: COVERAGE_FILE=$COVERAGE_FILE COVERAGE_PROCESS_START=$COVERAGE_PROCESS_START PYTEST_ADDOPTS=${PYTEST_ADDOPTS:-}"
}
