#!/bin/sh
# Fails when a module of the core uses a module of a higher layer. Run it from any folder.
cd "$(dirname "$0")/crates/core/src" || exit 2
status=0

# Arguments: files of a layer, then the modules they must not use
check() {
    files=$1
    shift
    for module in "$@"; do
        # Matches crate::module, and module::item inside of a group such as crate::{Error, module::item}
        # shellcheck disable=SC2086
        if grep -nE "crate::$module\b|(^|[^:[:alnum:]_])$module::" $files; then
            echo "error: $files must not use $module" >&2
            status=1
        fi
    done
}

check "error.rs compact.rs dsp/*.rs" shapers recording analyses live findings result
check "shapers/*.rs" recording analyses live findings result
check "recording/*.rs" analyses live findings result
check "live.rs" analyses findings result
check "analyses/*.rs" live findings result
check "findings/*.rs" live result
exit $status
