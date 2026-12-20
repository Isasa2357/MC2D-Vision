# Source this file in Bash before using uv run or uv sync in WSL.
if [[ -z "${WSL_DISTRO_NAME:-}" && $(uname -r) != *microsoft* ]]; then
    echo "This helper is for WSL only." >&2
    return 1
fi
_mc2d_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
if [[ -x "$_mc2d_root/.venv/bin/python" ]]; then
    source "$_mc2d_root/.venv/bin/activate" || return 1
elif [[ -x "$_mc2d_root/.venv-wsl/bin/python" ]]; then
    source "$_mc2d_root/.venv-wsl/bin/activate" || return 1
else
    echo "Run uv run setup_env.py first." >&2
    unset _mc2d_root
    return 1
fi
if [[ "$VIRTUAL_ENV" == "$_mc2d_root/.venv" ]]; then
    unset UV_PROJECT_ENVIRONMENT
else
    export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
fi
unset _mc2d_root
