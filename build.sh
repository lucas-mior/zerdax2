#!/bin/sh -e

# shellcheck disable=SC2086

dir=$(dirname "$(readlink -f "$0")")
cd "$dir" || exit

# shellcheck source=./cbase/common.sh
. "./cbase/common.sh"

script=$(basename "$0")
common_build_parse_args "$@"

case "$mode" in
all|build|cfilter|check|clean|cross|csegments|debug|debug-fast|fast_feedback|install|libzerdax.so|perf|test|uninstall)
    ;;
*)
    common_build_unknown_mode
    ;;
esac

common_build_print_invocation "$script"

if [ "$mode" = perf ]; then
    if [ "$(uname -s)" != Linux ]; then
        error "perf mode requires Linux.\n"
        exit 1
    fi
    if ! common_command_exists perf; then
        error "perf is required for perf mode.\n"
        exit 1
    fi
    case "$target" in
    cfilter|csegments)
        perf_exe="bin/$target"
        ;;
    *)
        error "perf mode requires cfilter or csegments as target.\n"
        exit 1
        ;;
    esac
fi

PREFIX="${PREFIX:-/usr/local}"
DESTDIR="${DESTDIR:-/}"

src="c_filter.c"
lib="bin/libzerdax.so"
libflag="-shared"
cfilter="bin/cfilter"
csegments="bin/csegments"
mkdir -p bin

OS=$(uname -a)
CC=$(common_get_compiler "$mode")

if [ "$mode" = "cross" ]; then
    if [ "$target" != "all" ]; then
        OS="$target"
    fi
fi

case "$OS" in
*MINGW*|*MSYS*|*CYGWIN*|*mingw*|*msys*|*cygwin*|*windows*)
    ;;
*)
    CFLAGS="$CFLAGS -pthread"
    ;;
esac

CPPFLAGS="$CPPFLAGS -I$dir/cbase"

CFLAGS="$CFLAGS -std=c11"
CFLAGS="$CFLAGS -Wfatal-errors"

LDFLAGS="$LDFLAGS -lm"

case "$mode" in
debug)
    CFLAGS="$CFLAGS -g3 -Og -fPIC"
    CPPFLAGS="$CPPFLAGS -DDEBUGGING=1"
    ;;
debug-fast)
    CFLAGS="$CFLAGS -g2 -O2 -fPIC -flto -march=native -ftree-vectorize"
    CFLAGS="$CFLAGS -fsanitize-trap=undefined"
    CPPFLAGS="$CPPFLAGS -DDEBUGGING=1"
    ;;
build|all|libzerdax.so|cfilter|csegments|perf)
    CFLAGS="$CFLAGS -g3 -O2 -fPIC -flto -march=native -ftree-vectorize"
    if [ "$mode" = perf ]; then
        CFLAGS="$CFLAGS -fno-omit-frame-pointer"
    fi
    ;;
fast_feedback)
    CFLAGS="$CFLAGS -fPIC"
    ;;
cross)
    common_build_cross_all windows
    cross="$target"

    CFLAGS="$CFLAGS -O2"
    CFLAGS="$CFLAGS -fPIC"
    CFLAGS="$CFLAGS -target $cross"

    case "$cross" in
    *macos*)
        lib="bin/libzerdax.dylib"
        libflag="-dynamiclib"
        ;;
    *)
        ;;
    esac
    ;;
test|install|uninstall|clean)
    ;;
all|build|cfilter|check|clean|cross|csegments|debug|debug-fast|fast_feedback|install|libzerdax.so|perf|test|uninstall)
    ;;
*)
    common_build_unknown_mode
    ;;
esac

build_library () {
    common_build_tags
    trace_on
    $CC $CPPFLAGS $CFLAGS $libflag -o "$lib" $LDFLAGS "$src"
    trace_off
}

build_cfilter () {
    trace_on
    $CC -DTESTING_c_filter=1 $CPPFLAGS $CFLAGS -o "$cfilter" "c_filter.c" $LDFLAGS
    trace_off
}

build_csegments () {
    trace_on
    $CC $CPPFLAGS $CFLAGS -o "$csegments" "c_segments.c" $LDFLAGS
    trace_off
}

case "$mode" in
clean)
    trace_on
    rm -rf bin tags .tags.vim
    trace_off
    ;;
test)
    TEST_EXCLUDE_PATTERN='(^|/)cbase/' common_test "$target"
    exit
    ;;
check)
    (
        common_build_run_analyzers build
    )
    echo "static analysis finished."
    exit
    ;;
install)
    if [ ! -f "$lib" ] || [ ! -f "$cfilter" ] || [ ! -f "$csegments" ]; then
        "$0" build
    fi
    trace_on
    install -Dm755 "$lib" "${DESTDIR}${PREFIX}/lib/libzerdax.so"
    install -Dm755 "$cfilter" "${DESTDIR}${PREFIX}/bin/cfilter"
    install -Dm755 "$csegments" "${DESTDIR}${PREFIX}/bin/csegments"
    trace_off
    ;;
uninstall)
    trace_on
    rm -f "${DESTDIR}${PREFIX}/lib/libzerdax.so"
    rm -f "${DESTDIR}${PREFIX}/bin/cfilter"
    rm -f "${DESTDIR}${PREFIX}/bin/csegments"
    trace_off
    ;;
libzerdax.so)
    build_library
    ;;
cfilter)
    build_cfilter
    ;;
csegments)
    build_csegments
    ;;
all|build|cross|debug|debug-fast|fast_feedback|perf)
    build_library
    build_cfilter
    build_csegments
    ;;
esac

if [ "$mode" = perf ]; then
    perf_base=${perf_exe##*/}
    shift 2
    perf_out=${PERF_OUT:-${perf_base}.perf}
    perf_flags=${PERF_FLAGS:--F 999 -e cycles:u --call-graph fp}
    perf_stat_flags=${PERF_STAT_FLAGS:--r 2 -d -d}
    mkdir -p "$(dirname "$perf_out")"
    rm -f "$perf_out.data" "$perf_out.flat.txt" \
        "$perf_out.inclusive.txt" "$perf_out.callgraph.txt"

    trace_on
    perf record $perf_flags -o "$perf_out.data" \
        -- "$perf_exe" $PERF_ARGS "$@"
    perf report --stdio -i "$perf_out.data" --no-children \
        --sort=dso,symbol --percent-limit=0.1 -g none \
        > "$perf_out.flat.txt"
    perf report --stdio -i "$perf_out.data" --children \
        --sort=dso,symbol --percent-limit=0.5 -g none \
        > "$perf_out.inclusive.txt"
    perf report --stdio -i "$perf_out.data" --children \
        --percent-limit=1 -g graph,0.5,caller \
        > "$perf_out.callgraph.txt"
    trace_off
    printf '%s\n' "$perf_out.data" "$perf_out.flat.txt" \
        "$perf_out.inclusive.txt" "$perf_out.callgraph.txt"
    symbols=$(awk -v dso="$perf_base" '
        $1 ~ /^[0-9]+(\.[0-9]+)?%$/ && $2 == dso && \
                $3 == "[.]" && \
                $4 ~ /^[[:alpha:]_][[:alnum:]_.]*$/ {
            print $4
            if (++count == 10) exit
        }
    ' "$perf_out.flat.txt")
    for symbol in $symbols; do
        annotation="$perf_out.$symbol.annotate.txt"
        perf annotate --stdio --source -i "$perf_out.data" \
            "$symbol" > "$annotation"
        printf '%s\n' "$annotation"
    done

    if [ "${PERF_STAT:-1}" != 0 ]; then
        rm -f "$perf_out.stat.txt"
        trace_on
        perf stat $perf_stat_flags -o "$perf_out.stat.txt" \
            -- "$perf_exe" $PERF_ARGS "$@"
        trace_off
        echo "$perf_out.stat.txt"
    fi
fi
