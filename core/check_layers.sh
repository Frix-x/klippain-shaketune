#!/bin/sh
# Fails when a module of the core or of the runner uses a module of a higher layer. Run it from any folder.
root="$(dirname "$0")/crates"
status=0

# Arguments: crate, files of a layer, then the modules they must not use
check() {
    cd "$root/$1/src" || exit 2
    files=$2
    shift 2
    for module in "$@"; do
        # Matches crate::module, and module::item inside of a group such as crate::{Error, module::item}
        # shellcheck disable=SC2086
        if grep -nE "crate::$module\b|(^|[^:[:alnum:]_])$module::" $files; then
            echo "error: $files must not use $module" >&2
            status=1
        fi
    done
    cd "$OLDPWD" || exit 2
}

check core "error.rs compact.rs limits.rs dsp/*.rs" shapers ringing recording analyses live findings result decisions
check core "shapers/*.rs" ringing recording analyses live findings result decisions
check core "ringing/*.rs" recording analyses live findings result decisions
check core "recording/*.rs" analyses live findings result decisions
check core "live.rs" analyses findings result decisions
check core "analyses/*.rs" live findings result decisions
check core "findings/*.rs" live result decisions
check core "result.rs" decisions
# The decisions are made from stored results: they never read a recording
check core "decisions/*.rs" recording live findings result

# The check of the lines only knows the planner: it must not trust the code that writes the lines
talking="follow host journal recorder session printer events run propose"
check runner "error.rs machine.rs" moves planner gcode envelope sequence $talking
check runner "moves/*.rs planner.rs" gcode envelope sequence $talking
check runner "envelope.rs" moves gcode sequence $talking
check runner "gcode.rs" envelope sequence $talking
check runner "follow.rs host.rs journal.rs recorder.rs" gcode envelope sequence session printer run propose
check runner "sequence.rs session.rs" printer run propose
check runner "printer.rs" run propose
exit $status
