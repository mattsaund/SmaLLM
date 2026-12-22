#!/bin/sh
# Install SmaLLM on Linux, macOS, a BSD, illumos, Solaris, Haiku, or anything
# like them.
#
#   curl -fsSL https://raw.githubusercontent.com/mattsaund/SmaLLM/main/install.sh | sh
#
# A BSD comes without curl, and with a program of its own that does the same:
# `fetch -qo -` on FreeBSD and DragonFly, `ftp -Vo -` on OpenBSD and NetBSD.
#
# Downloads the ready-made binary from the latest GitHub release and checks
# it against the release's SHA-256 list. Linux binaries are static, so they
# run on any distribution, unless the machine has a graphics card and Vulkan:
# then it is the one that uses them. When there is no binary for this machine, or this
# is run from inside a checkout, it builds from source with cargo.
#
# Every step prints a line, and one progress bar for the whole installation
# stays at the bottom of the screen.
#
# Anything SmaLLM needs that the machine lacks is installed along with it,
# after asking: curl, which `smallm pull` downloads with, and for a build
# from source, Rust and a C compiler. System packages come from the
# system's own package manager.
#
# To remove SmaLLM again, with its downloaded models:
#
#   curl -fsSL https://raw.githubusercontent.com/mattsaund/SmaLLM/main/install.sh | sh -s -- --uninstall
#
# `smallm uninstall` does the same. Add --yes to remove without being asked.
#
# Override anything with the environment:
#   SMALLM_REPO=...         git URL to clone
#   SMALLM_REF=...          branch or tag (default: main). A version tag like
#                           v0.1.0 installs that release
#   SMALLM_PREFIX=...       where the binary lands (default: ~/.local/bin, and
#                           ~/config/non-packaged/bin on Haiku)
#   SMALLM_FROM_SOURCE=1    build even where a download is available
#   SMALLM_RELEASES=...     where the files of the release are, SHA256SUMS among
#                           them. For a machine without internet, a folder:
#                           file:///media/usb/smallm
#   SMALLM_GPU=1 or 0       whether the Linux program should use GPUs
#   SMALLM_YES=1            answer yes to every question, for scripts

set -eu

REPO="${SMALLM_REPO:-https://github.com/mattsaund/SmaLLM.git}"
REF="${SMALLM_REF:-main}"
SYSTEM="$(uname -s)"

# Where programs go that belong to one person, and the manual's folder beside
# that. Haiku has places of its own, which it looks in without being told.
case "$SYSTEM" in
    Haiku) programs=config/non-packaged/bin manuals=documentation/man/man1 ;;
    *) programs=.local/bin manuals=share/man/man1 ;;
esac
PREFIX="${SMALLM_PREFIX:-$HOME/$programs}"

have() { command -v "$1" >/dev/null 2>&1; }

# Adds the folders that packages put their programs in, where they are not on
# the path: OmniOS's, SmartOS's, pkgsrc's and the BSDs'. Run again after a
# package was installed, which may be the first one in its folder.
find_packages() {
    for dir in /opt/ooce/bin /opt/local/bin /usr/pkg/bin /usr/local/bin; do
        case ":$PATH:" in
            *":$dir:"*) ;;
            *) [ ! -d "$dir" ] || PATH="$PATH:$dir" ;;
        esac
    done
    # illumos's sh is ksh93. It leaves out the folders that were not there when
    # it first used the path, until the path changes.
    whole_path=$PATH
    PATH=/usr/bin
    PATH=$whole_path
}
find_packages

# What there is to download with: curl, the program the BSD came with, or
# wget. `fetch` and `ftp` are other programs altogether anywhere else.
case "$SYSTEM" in
    FreeBSD | DragonFly) fetchers="curl fetch wget" ;;
    OpenBSD | NetBSD) fetchers="curl ftp wget" ;;
    *) fetchers="curl wget" ;;
esac
FETCHER=""
for program in $fetchers; do
    if have "$program"; then
        FETCHER=$program
        break
    fi
done

# download URL: writes what is at URL to standard output.
download() {
    case "$FETCHER" in
        curl) curl -fsSL "$1" ;;
        fetch) fetch -q -o - "$1" ;;
        ftp) ftp -V -o - "$1" ;;
        wget) wget -q -O - "$1" ;;
        *) return 1 ;;
    esac
}

# size_at URL: how many bytes there are at URL, from its headers alone. 0
# where the program at hand cannot ask.
size_at() {
    case "$FETCHER" in
        curl) curl -fsSIL "$1" 2>/dev/null | tr -d '\r' |
            awk 'tolower($1) == "content-length:" { size = $2 } END { print size + 0 }' ;;
        fetch) fetch -s "$1" 2>/dev/null | awk '{ size = $1 } END { print size + 0 }' ;;
        *) echo 0 ;;
    esac
}

# --- the screen ----------------------------------------------------------------
#
# A log that scrolls, and one progress bar under it. log() clears the bar,
# prints its line, and draws the bar again, so the bar stays on the last
# line however much is printed above it. Without a terminal on stderr there
# is no bar and no color, only the log.

LIVE=
if [ -t 2 ] && [ "${TERM:-}" != dumb ]; then
    LIVE=1
fi
if [ -n "$LIVE" ] && [ -z "${NO_COLOR:-}" ]; then
    GREEN=$(printf '\033[1;32m')
    YELLOW=$(printf '\033[1;33m')
    RESET=$(printf '\033[0m')
else
    GREEN=
    YELLOW=
    RESET=
fi
# How far along the whole installation is, and what it is doing.
PERCENT=0
ACTIVITY="starting"
# Width of the bar itself, in characters.
BAR_WIDTH=30

# $2 repeated $1 times.
repeat() {
    count=$1
    out=""
    while [ "$count" -gt 0 ]; do
        out="$out$2"
        count=$((count - 1))
    done
    printf '%s' "$out"
}

# Draws the bar on the last line, over the one that was there.
draw_bar() {
    [ -n "$LIVE" ] || return 0
    filled=$((PERCENT * BAR_WIDTH / 100))
    printf '\r\033[2K[%s%s] %3d%%  %s' \
        "$(repeat "$filled" '#')" "$(repeat $((BAR_WIDTH - filled)) '-')" "$PERCENT" "$ACTIVITY" >&2
}

# Takes the bar off the screen.
clear_bar() {
    [ -n "$LIVE" ] && printf '\r\033[2K' >&2
    return 0
}

# log TAG TEXT: one line of the log. The tag is a word like Downloading.
log() {
    clear_bar
    printf '%s%12s%s %s\n' "$GREEN" "$1" "$RESET" "$2" >&2
    draw_bar
}

# warn TAG TEXT: a log line about something that did not stop the install.
warn() {
    clear_bar
    printf '%s%12s%s %s\n' "$YELLOW" "$1" "$RESET" "$2" >&2
    draw_bar
}

# progress PERCENT ACTIVITY: moves the bar.
progress() {
    PERCENT=$1
    ACTIVITY=$2
    draw_bar
}

die() {
    clear_bar
    printf '%s%12s%s %s\n' "$YELLOW" "Failed" "$RESET" "$*" >&2
    exit 1
}

# A byte count for people: 1.2 MB.
human() {
    awk -v bytes="$1" 'BEGIN {
        if (bytes >= 1e9) printf "%.1f GB", bytes / 1e9
        else if (bytes >= 1e6) printf "%.1f MB", bytes / 1e6
        else if (bytes >= 1e3) printf "%.1f KB", bytes / 1e3
        else printf "%d B", bytes
    }'
}

# Seconds as minutes and seconds: 1:05.
clock() {
    printf '%d:%02d' $(($1 / 60)) $(($1 % 60))
}

# A short wait between redraws. Fractions of a second work with the sleep
# of GNU, macOS and BusyBox, and the whole second is the fallback.
nap() {
    sleep 0.2 2>/dev/null || sleep 1
}

# A yes-or-no question, where Enter means yes. It reads from the terminal
# rather than stdin, because piped from the web stdin is this script. With no
# terminal to ask, the answer is no, unless SMALLM_YES has it already.
ask() {
    clear_bar
    printf '%12s %s [Y/n] ' "" "$1" >&2
    if [ -n "${SMALLM_YES:-}" ]; then
        printf 'yes\n' >&2
        return 0
    fi
    if [ -t 0 ]; then reply_src=/dev/stdin; else reply_src=/dev/tty; fi
    { read -r reply < "$reply_src"; } 2>/dev/null || { reply=n; printf '\n' >&2; }
    case "${reply:-y}" in [Nn]*) return 1 ;; esac
}

# `mktemp -d` with no template is a GNU extension. macOS wants a template.
temp_dir() { mktemp -d 2>/dev/null || mktemp -d -t smallm; }

# Everything to clean up on the way out, however we leave.
WORK=""
cleanup() {
    clear_bar
    [ -n "$WORK" ] && rm -rf "$WORK"
    return 0
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# --- uninstall -----------------------------------------------------------------
#
# The program knows what it put where, so it removes itself. Its questions
# are read from the terminal, as this script's are. Options after
# --uninstall, such as --yes or --keep-models, are passed on to it.

if [ "${1:-}" = "--uninstall" ]; then
    shift
    if [ -x "$PREFIX/smallm" ] && "$PREFIX/smallm" help 2>/dev/null | grep -q uninstall; then
        if [ -t 0 ]; then
            "$PREFIX/smallm" uninstall "$@"
        elif ( : < /dev/tty ) 2>/dev/null; then
            "$PREFIX/smallm" uninstall "$@" < /dev/tty
        else
            "$PREFIX/smallm" uninstall "$@" < /dev/null
        fi
        exit $?
    fi
    manual="$(dirname "$PREFIX")/$manuals/smallm.1"
    if [ -e "$manual" ]; then
        rm -f "$manual"
        log "Removed" "$manual"
    fi
    if [ -e "$PREFIX/smallm" ]; then
        rm -f "$PREFIX/smallm"
        log "Removed" "$PREFIX/smallm"
    else
        log "Absent" "no smallm in $PREFIX"
    fi
    exit 0
fi

# --- what SmaLLM needs from the system -----------------------------------------
#
# pkg_install installs system packages with the system's package manager, as
# root. It runs in the foreground, so that whatever makes it root can ask for
# a password. It fails where there is no package manager it knows.

# The package manager this system has, by the name of its command.
package_manager() {
    case "$SYSTEM" in
        FreeBSD | DragonFly) managers="pkg" ;;
        OpenBSD) managers="pkg_add" ;;
        NetBSD) managers="pkgin" ;;
        SunOS) managers="pkgin pkg" ;;
        Haiku) managers="pkgman" ;;
        *) managers="apt-get dnf yum pacman zypper apk xbps-install" ;;
    esac
    for manager in $managers; do
        if have "$manager"; then
            echo "$manager"
            return 0
        fi
    done
    return 1
}

# package_name MANAGER NAME: what the manager calls `curl`, `rust` or `cc`,
# which stands for a C compiler.
package_name() {
    # Solaris and the systems on illumos name some packages their own way.
    family=
    case "$SYSTEM:$(cat /etc/release 2>/dev/null)" in
        SunOS:*OpenIndiana*) family=-openindiana ;;
        SunOS:*Solaris*) family=-solaris ;;
    esac
    case "$SYSTEM$family:$1:$2" in
        *:apt-get:cc) echo build-essential ;;
        *:apk:cc) echo build-base ;;
        *:pkgman:rust) echo rust_bin ;;
        SunOS-openindiana:pkg:cc) echo developer/gcc-14 ;;
        SunOS-openindiana:pkg:rust) echo developer/lang/rustc ;;
        # Two packages, for the compiler and for cargo.
        SunOS-solaris:pkg:rust) echo rustc cargo ;;
        SunOS:pkg:cc) echo gcc14 ;;
        SunOS-solaris:pkg:cc) echo gcc ;;
        *:cc) echo gcc ;;
        *) echo "$2" ;;
    esac
}

# Runs a command as root: directly when we are, and when we are not, through
# sudo, or OpenBSD's doas if it has been set up, or su, which nearly every
# system has.
as_root() {
    if [ "$(id -u)" = 0 ]; then
        "$@"
    elif have sudo; then
        sudo "$@"
    elif have doas && [ -f /etc/doas.conf ]; then
        doas "$@"
    elif have su && ( : < /dev/tty ) 2>/dev/null; then
        log "" "installing needs root's password"
        # One string for root's shell, of words that are ours: commands,
        # options and the names of packages.
        su root -c "$*" < /dev/tty
    else
        return 1
    fi
}

pkg_install() {
    clear_bar
    manager=$(package_manager) || return 1
    package=$(package_name "$manager" "$1")
    case "$manager" in
        apt-get) as_root apt-get update -qq && as_root apt-get install -y -qq "$package" ;;
        dnf | yum) as_root "$manager" install -y -q "$package" ;;
        pacman)
            # A new system has no list of the packages there are.
            if [ -z "$(ls /var/lib/pacman/sync 2>/dev/null)" ]; then
                as_root pacman -Sy || return 1
            fi
            as_root pacman -S --noconfirm --needed "$package"
            ;;
        zypper) as_root zypper --non-interactive install "$package" ;;
        apk) as_root apk add --quiet "$package" ;;
        xbps-install) as_root xbps-install -y "$package" ;;
        pkg_add) as_root pkg_add -I "$package" ;;
        pkgin) as_root pkgin -y install "$package" ;;
        pkgman) as_root pkgman install -y "$package" ;;
        pkg)
            if [ "$SYSTEM" = SunOS ]; then
                # As words: Solaris's Rust is two packages.
                # shellcheck disable=SC2086
                as_root pkg install $package
            else
                as_root pkg install -y "$package"
            fi
            ;;
        *) return 1 ;;
    esac || return 1
    find_packages
}

# need_curl: `smallm pull` downloads models with curl.
need_curl() {
    have curl && return 0
    warn "Missing" "curl, which smallm uses to download models."
    if ask "Install it with the system's package manager?" && pkg_install curl; then
        log "Installed" "curl"
    else
        warn "Without" "curl, 'smallm pull' cannot download. Install curl to use it."
    fi
}

# need_unpacker: programs and sources come as .tar.gz files. The smallest
# images of some Linux distributions have nothing to unpack one with.
need_unpacker() {
    for tool in tar gzip; do
        have "$tool" && continue
        warn "Missing" "$tool, which unpacks what is downloaded."
        ask "Install it with the system's package manager?" || return 1
        pkg_install "$tool" || return 1
        log "Installed" "$tool"
    done
}

# need_compiler: Rust links programs with the linker of a C compiler.
need_compiler() {
    { have cc || have gcc || have clang; } && return 0
    case "$SYSTEM" in
        Darwin) die "building needs Apple's command line tools: run 'xcode-select --install', then run this again" ;;
        # Theirs is a part of the system that can be left out when it is
        # installed, and no package.
        OpenBSD | NetBSD) die "building needs a C compiler: add the system's comp set, then run this again" ;;
    esac
    warn "Missing" "a C compiler, whose linker the Rust build uses."
    ask "Install one with the system's package manager?" ||
        die "a C compiler is needed: install gcc or clang, then run this again"
    pkg_install cc ||
        die "could not install one: install gcc or clang, then run this again"
    log "Installed" "a C compiler"
}

# --- steps that both routes share ------------------------------------------------

# fetch_to URL FILE FROM TO: downloads URL to FILE while the bar moves from
# FROM to TO percent. Logs what it fetches and how big it is.
fetch_to() {
    url=$1
    file=$2
    from=$3
    to=$4
    name=$(basename "$file")
    # The size comes first, so the bar has a measure.
    total=$(size_at "$url")
    if [ "$total" -gt 0 ]; then
        log "Downloading" "$name ($(human "$total"))"
    else
        log "Downloading" "$name"
    fi
    download "$url" > "$file" 2>/dev/null &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        got=0
        [ -f "$file" ] && got=$(wc -c < "$file" | tr -d ' ')
        if [ "$total" -gt 0 ]; then
            progress $((from + (to - from) * got / total)) \
                "downloading $name  $(human "$got") / $(human "$total")"
        else
            progress "$from" "downloading $name  $(human "$got")"
        fi
        nap
    done
    wait "$pid" || return 1
    got=$(wc -c < "$file" | tr -d ' ')
    log "Received" "$name, $(human "$got")"
    progress "$to" "downloaded $name"
}

# show_line LINE: one line that a tool printed, as a line of the log. cargo
# already writes a tag and its text. rustup writes `info:` and the text.
show_line() {
    line=$(printf '%s' "$1" | sed 's/^[[:space:]]*//')
    case "$line" in
        "") return 0 ;;
        info:*) log "Rust" "${line#info: }" ;;
        warning:*) warn "Warning" "${line#warning: }" ;;
        error:*) warn "Error" "${line#error: }" ;;
        *)
            word=${line%% *}
            case "$word" in
                Compiling | Finished | Downloading | Downloaded | Updating | Locking | Building | Checking | Fresh)
                    rest=${line#"$word"}
                    log "$word" "${rest# }"
                    ;;
                *) log "" "$line" ;;
            esac
            ;;
    esac
}

# run_logged FROM TO ACTIVITY COMMAND...: runs a command, shows each line it
# prints in the log, and moves the bar from FROM toward TO while it runs.
# Nothing measures how far along a build is, so the bar closes in on TO and
# slows down as it does: it is halfway there after a minute.
run_logged() {
    from=$1
    to=$2
    activity=$3
    shift 3
    output="$WORK/step.log"
    : > "$output"
    "$@" > "$output" 2>&1 &
    pid=$!
    shown=0
    started=$(date +%s)
    while :; do
        running=
        kill -0 "$pid" 2>/dev/null && running=1
        # Only whole lines: a line still being written waits for its end.
        lines=$(tr '\r' '\n' < "$output" | wc -l | tr -d ' ')
        if [ "$lines" -gt "$shown" ]; then
            tr '\r' '\n' < "$output" | sed -n "$((shown + 1)),${lines}p" > "$WORK/step.new"
            while IFS= read -r new_line; do
                show_line "$new_line"
            done < "$WORK/step.new"
            shown=$lines
        fi
        [ -n "$running" ] || break
        elapsed=$(($(date +%s) - started))
        progress $((from + (to - from) * elapsed / (elapsed + 60))) "$activity ($(clock "$elapsed"))"
        nap
    done
    # A last line without a line break.
    tail_line=$(tr '\r' '\n' < "$output" | sed -n "$((shown + 1)),\$p")
    [ -n "$tail_line" ] && show_line "$tail_line"
    wait "$pid"
}

# Put the binary at $1 in $PREFIX, over whatever smallm is already there.
# It is copied in beside the old one and renamed over it, which replaces a
# program even while it runs.
put_in_place() {
    mkdir -p "$PREFIX" &&
        cp "$1" "$PREFIX/.smallm.new" &&
        chmod +x "$PREFIX/.smallm.new" &&
        mv -f "$PREFIX/.smallm.new" "$PREFIX/smallm" ||
        { rm -f "$PREFIX/.smallm.new"; return 1; }
}

# Puts the manual page at $1 where `man` finds it, beside the folder the
# program is in. Releases before 0.7.1 have none, which stops nothing.
put_manual() {
    [ -f "$1" ] || return 0
    man_dir="$(dirname "$PREFIX")/$manuals"
    if mkdir -p "$man_dir" 2>/dev/null && cp "$1" "$man_dir/smallm.1" 2>/dev/null; then
        log "Installed" "the manual in $man_dir: 'man smallm'"
    else
        warn "Skipped" "the manual, since $man_dir cannot be written"
    fi
}

# What to say once there is a binary, from either route to one.
finish() {
    need_curl
    progress 100 "installed"
    version=$("$PREFIX/smallm" version 2>/dev/null || echo "smallm, unknown version")
    log "Installed" "$version in $PREFIX/smallm"
    clear_bar
    LIVE=
    case ":$PATH:" in
        *":$PREFIX:"*) ;;
        *)
            warn "Path" "$PREFIX is not on your PATH. Add it with:"
            # Nothing says which shell it is in a container.
            shell=${SHELL:-sh}
            case "${shell##*/}" in
                fish) log "" "fish_add_path $PREFIX" ;;
                zsh) log "" "echo 'export PATH=\"$PREFIX:\$PATH\"' >> ~/.zshrc" ;;
                bash) log "" "echo 'export PATH=\"$PREFIX:\$PATH\"' >> ~/.bashrc" ;;
                csh | tcsh) log "" "echo 'set path = ($PREFIX \$path)' >> ~/.cshrc" ;;
                # What the BSDs and the smallest systems have reads this one,
                # when someone logs in.
                *) log "" "echo 'export PATH=\"$PREFIX:\$PATH\"' >> ~/.profile" ;;
            esac
            ;;
    esac
    log "Next" "get a model:   smallm pull bartowski/SmolLM2-135M-Instruct-GGUF"
    log "" "chat with it:  smallm run SmolLM2-135M"
}

# --- a ready-made binary ---------------------------------------------------------
#
# Not when asked to build, and not for a branch: a branch today is not what
# any release was. A version tag names its release exactly, and `main` means
# the newest one.

# The SHA-256 of file $1, with whichever tool this system has.
sha256_of() {
    if have sha256sum; then
        sha256sum "$1" | cut -d' ' -f1
    elif have shasum; then
        shasum -a 256 "$1" | cut -d' ' -f1
    elif have sha256; then
        sha256 -q "$1"
    elif have openssl; then
        openssl dgst -sha256 "$1" | sed 's/.*= *//'
    else
        return 1
    fi
}

# True when the machine has a graphics card, a Vulkan loader, and a C library
# that is new enough for the program that uses them. A static program, which
# runs everywhere, cannot open a driver.
wants_gpu() {
    case "${SMALLM_GPU:-}" in
        0) return 1 ;;
        1) return 0 ;;
    esac
    card=
    for vendor in /sys/class/drm/card*/device/vendor; do
        # NVIDIA, AMD and Intel, on the bus.
        case "$(cat "$vendor" 2>/dev/null)" in 0x10de | 0x1002 | 0x8086) card=1 ;; esac
    done
    [ -n "$card" ] || return 1
    { ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null; } | grep -q 'libvulkan\.so\.1' || return 1
    libc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{ print $2 }')
    echo "${libc:-0}" | awk -F. '{ exit !($1 > 2 || ($1 == 2 && $2 >= 35)) }'
}

# checksum_of NAME: what the release's list says the file NAME has. Nothing
# where the list does not have it.
checksum_of() {
    awk -v name="$1" '$2 == name || $2 == "*" name { print $1 }' "$sums"
}

prebuilt() {
    [ -z "${SMALLM_FROM_SOURCE:-}" ] || return 1
    case "$REF" in
        main) release=latest/download ;;
        v[0-9]*) release="download/$REF" ;;
        *) return 1 ;;
    esac
    [ -n "$FETCHER" ] || return 1
    machine=$(uname -m)
    # NetBSD and FreeBSD name some machines by their family here.
    case "$machine" in evbarm | riscv) machine=$(uname -p) ;; esac
    case "$machine" in
        arm64 | aarch64) arch=aarch64 ;;
        # illumos names the kind of PC, and runs on 64-bit ones alone.
        x86_64 | amd64 | i86pc) arch=x86_64 ;;
        armv7l | armv7) arch=armv7 ;;
        armv6l | armv6) arch=arm ;;
        riscv64) arch=riscv64gc ;;
        *) return 1 ;;
    esac
    case "$SYSTEM" in
        Darwin) target="$arch-apple-darwin" ;;
        Linux)
            case "$arch" in
                armv7 | arm) target="$arch-unknown-linux-musleabihf" ;;
                riscv64gc) target="$arch-unknown-linux-musl" ;;
                *)
                    target="$arch-unknown-linux-musl"
                    if wants_gpu; then target="$arch-unknown-linux-gnu"; fi
                    ;;
            esac
            ;;
        FreeBSD) target="$arch-unknown-freebsd" ;;
        OpenBSD) target="$arch-unknown-openbsd" ;;
        NetBSD) target="$arch-unknown-netbsd" ;;
        DragonFly) target="$arch-unknown-dragonfly" ;;
        SunOS)
            # Solaris goes by the same name, and cannot run its programs.
            [ "$(uname -o 2>/dev/null)" = illumos ] || return 1
            target="$arch-unknown-illumos"
            ;;
        *) return 1 ;;
    esac
    slug=${REPO#https://github.com/}
    slug=${slug%.git}
    case "$slug" in *://* | */*/*) return 1 ;; */*) ;; *) return 1 ;; esac
    base="${SMALLM_RELEASES:-https://github.com/$slug/releases/$release}"

    log "Looking" "for a ready-made smallm for $target"
    progress 3 "looking for a release"
    WORK="$(temp_dir)" || return 1
    # The release's list of checksums comes first. It also says which
    # machines the release has a program for.
    sums="$WORK/SHA256SUMS"
    download "$base/SHA256SUMS" > "$sums" 2>/dev/null || : > "$sums"
    # Releases before 0.7.0 have none that uses GPUs.
    case "$target" in
        *-linux-gnu) [ -n "$(checksum_of "smallm-$target.tar.gz")" ] || target="$arch-unknown-linux-musl" ;;
    esac
    archive="smallm-$target.tar.gz"
    expected=$(checksum_of "$archive")
    if [ -s "$sums" ] && [ -z "$expected" ]; then
        warn "Missing" "no release has one for this machine, so it will be built from source"
        return 1
    fi
    need_unpacker || {
        warn "Failed" "nothing here can unpack it, so it will be built from source"
        return 1
    }
    fetch_to "$base/$archive" "$WORK/$archive" 5 90 || {
        warn "Failed" "the download broke off, so it will be built from source"
        return 1
    }
    if [ -n "$expected" ] && actual=$(sha256_of "$WORK/$archive"); then
        [ "$expected" = "$actual" ] ||
            die "the download does not match its checksum. Nothing was installed."
        log "Verified" "SHA-256 $(printf '%s' "$actual" | cut -c1-16)... matches the release"
    else
        warn "Unverified" "no checksum to compare with"
    fi

    progress 93 "unpacking"
    if ! tar -xzf "$WORK/$archive" -C "$WORK" smallm 2>/dev/null; then
        warn "Failed" "could not unpack it, so it will be built from source"
        return 1
    fi
    log "Unpacked" "smallm, $(human "$(wc -c < "$WORK/smallm" | tr -d ' ')")"
    if ! "$WORK/smallm" version >/dev/null 2>&1; then
        warn "Failed" "it does not run on this system, so it will be built from source"
        return 1
    fi
    progress 97 "installing"
    put_in_place "$WORK/smallm" || die "could not put smallm in $PREFIX"
    tar -xzf "$WORK/$archive" -C "$WORK" smallm.1 2>/dev/null && put_manual "$WORK/smallm.1"
    return 0
}

# True when the current folder is a checkout of this project.
in_checkout() {
    [ -f "./Cargo.toml" ] && grep -q '^name = "smallm"' ./Cargo.toml 2>/dev/null
}

# Running from inside a checkout means "build this", so a checkout never
# downloads.
if ! in_checkout && prebuilt; then
    finish
    exit 0
fi

# --- build from source -----------------------------------------------------------
#
# SmaLLM has no dependencies, so a build needs only the Rust toolchain and
# the linker that comes with a C compiler.

[ -n "$WORK" ] || WORK="$(temp_dir)" || die "could not make a temporary directory"

# The compiler comes first, since Rust's installer has a lot to say without one.
need_compiler
if ! have cargo; then
    if [ -x "$HOME/.cargo/bin/cargo" ]; then
        PATH="$HOME/.cargo/bin:$PATH"
    elif [ "$SYSTEM" != Linux ] && [ "$SYSTEM" != Darwin ]; then
        # rustup does not know every one of these systems, and their own
        # packages have a Rust made to work there.
        warn "Missing" "SmaLLM is written in Rust, and cargo is not installed."
        ask "Install it with the system's package manager?" ||
            die "cargo is required: install the rust package, then run this again"
        pkg_install rust || die "could not install Rust: install the rust package, then run this again"
        log "Installed" "Rust"
    else
        warn "Missing" "SmaLLM is written in Rust, and cargo is not installed."
        log "" "The Rust toolchain goes in ~/.rustup and ~/.cargo, and"
        log "" "'rustup self uninstall' removes it again."
        ask "Install it now?" || die "cargo is required: see https://rustup.rs"
        [ -n "$FETCHER" ] || die "curl is required to fetch rustup"
        fetch_to "https://sh.rustup.rs" "$WORK/rustup-init.sh" 5 8 ||
            die "could not download the Rust installer"
        run_logged 8 40 "installing Rust" sh "$WORK/rustup-init.sh" -y \
            --profile minimal --default-toolchain stable ||
            die "the Rust installer failed: the lines above say why"
        PATH="$HOME/.cargo/bin:$PATH"
    fi
fi
have cargo || die "cargo still not on PATH"
log "Found" "$(cargo --version 2>/dev/null || echo cargo)"

if in_checkout; then
    SRC="$(pwd)"
    log "Building" "the checkout in $SRC"
else
    SRC="$WORK/src"
    progress 42 "fetching the source"
    if have git; then
        run_logged 42 48 "fetching the source" git clone --depth 1 --branch "$REF" "$REPO" "$SRC" ||
            die "could not clone $REPO"
    else
        # Without git, GitHub serves the same files as an archive.
        case "$REPO" in
            https://github.com/*) ;;
            *) die "git is needed to fetch $REPO" ;;
        esac
        need_unpacker || die "tar and gzip are needed: install them, then run this again"
        slug=${REPO#https://github.com/}
        slug=${slug%.git}
        fetch_to "https://github.com/$slug/archive/$REF.tar.gz" "$WORK/source.tar.gz" 42 47 ||
            die "could not download the source"
        # All in one folder, whose name OpenBSD's tar cannot leave off.
        # illumos's puts a file of its own beside it and calls that a failure,
        # so gzip says whether the archive is whole.
        mkdir -p "$WORK/archive" &&
            (cd "$WORK/archive" && gzip -t ../source.tar.gz &&
                { tar -xzf ../source.tar.gz || true; } && mv ./*/ "$SRC") &&
            [ -f "$SRC/Cargo.toml" ] || die "could not unpack the source"
    fi
    log "Fetched" "$REPO ($REF), $(find "$SRC" -type f ! -path '*/.git/*' | wc -l | tr -d ' ') files"
fi

# A BSD gives a program less memory than it may ask for, and NetBSD's quarter
# of a gigabyte is not enough to compile in, so it is asked for first.
{ ulimit -d "$(ulimit -H -d)"; } 2>/dev/null || true
run_logged 50 97 "compiling" cargo build --release --locked --manifest-path "$SRC/Cargo.toml" --bin smallm ||
    die "the build failed: the lines above say why"
[ -x "$SRC/target/release/smallm" ] || die "the build finished without leaving a binary"
log "Built" "smallm, $(human "$(wc -c < "$SRC/target/release/smallm" | tr -d ' ')")"
progress 98 "installing"
put_in_place "$SRC/target/release/smallm" || die "could not put smallm in $PREFIX"
put_manual "$SRC/docs/smallm.1"
finish
