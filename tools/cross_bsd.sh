#!/bin/sh
# Builds for FreeBSD, OpenBSD or NetBSD on a Linux machine.
#
#   tools/cross_bsd.sh <target> <cargo command and arguments...>
#   tools/cross_bsd.sh aarch64-unknown-freebsd build --release -p smallm-program
#
# Rust has no ready-made standard library for most of these, so it is built
# along with the program. That takes a nightly compiler with its `rust-src`,
# named with RUSTUP_TOOLCHAIN where it is not the default one. clang and lld
# do the linking, against the libraries of the system itself: its base files
# are fetched once, held to a checksum, and kept in target/sysroots, or in
# the folder SMALLM_SYSROOTS names.
#
# What comes out runs on the version named below and on newer ones. OpenBSD is
# the exception: it keeps a program to the version it was linked for.
set -eu

fail() {
    echo "cross_bsd.sh: $1" >&2
    exit 1
}

[ $# -ge 2 ] || fail "usage: tools/cross_bsd.sh <target> <cargo command and arguments...>"
target=$1
shift

# The system behind each target: the name clang knows it by, where its files
# are, and their SHA-256. The checksums were held to each project's own list
# (FreeBSD's MANIFEST, OpenBSD's SHA256, NetBSD's SHA512) on 2026-12-22.
freebsd=https://download.freebsd.org/releases
openbsd=https://cdn.openbsd.org/pub/OpenBSD
netbsd=https://cdn.netbsd.org/pub/NetBSD
# NetBSD moves a version there when a newer one of its series is out.
netbsd_archive=https://archive.netbsd.org/pub/NetBSD-archive
case $target in
    x86_64-unknown-freebsd)
        triple=x86_64-unknown-freebsd14.5
        files="$freebsd/amd64/14.5-RELEASE/base.txz d16b68fe0e9e136ce67ab1084042c848bbffecd1eb295f206bd1c6785deb45a4"
        ;;
    aarch64-unknown-freebsd)
        triple=aarch64-unknown-freebsd14.5
        files="$freebsd/arm64/aarch64/14.5-RELEASE/base.txz 4b7a61ed4ddbd598b5048d5800898ba0d43dcba4cdb12ba58302e0202eaa26aa"
        ;;
    riscv64gc-unknown-freebsd)
        triple=riscv64-unknown-freebsd15.1
        files="$freebsd/riscv/riscv64/15.1-RELEASE/base.txz 2a655295d3536848fb1c07c4ab55142ea15043b928490f4be098a984d12e6828"
        ;;
    x86_64-unknown-openbsd)
        triple=x86_64-unknown-openbsd8.0
        files="$openbsd/8.0/amd64/base80.tgz ec4957f6fd81756412265a6d2f394268d61927c953ef0677a8a2b7dc1cd6afd2
               $openbsd/8.0/amd64/comp80.tgz 96b7bc6fbc1343383e643601a9a6bb25753cd3207add4e9a124f27dd44565b8f"
        ;;
    aarch64-unknown-openbsd)
        triple=aarch64-unknown-openbsd8.0
        files="$openbsd/8.0/arm64/base80.tgz 92cfeda3da21d14f10f0687d194a3a6ec99fbf89140f927369e37f917ca35ed9
               $openbsd/8.0/arm64/comp80.tgz 7552eaf6ee6c607a3fb174e0a77efcd40aa6c62540884069cf2dffc7b8c0c10d"
        ;;
    x86_64-unknown-netbsd)
        triple=x86_64-unknown-netbsd10.2
        files="$netbsd/NetBSD-10.2/amd64/binary/sets/base.tar.xz e1a9fff0d14140f5914a4052d02eb1a5aff6fc32b89637c84cefd550edfdba46
               $netbsd/NetBSD-10.2/amd64/binary/sets/comp.tar.xz c350a693c35bb9acddd4fe064d7fba25e2da8a8374cff045a7c3e3e6e488a331"
        ;;
    aarch64-unknown-netbsd)
        triple=aarch64-unknown-netbsd10.2
        files="$netbsd/NetBSD-10.2/evbarm-aarch64/binary/sets/base.tar.xz 4c9672f03f7c78162bbe670d162dda259678a8c5aebe3dc07ab862c58845bef7
               $netbsd/NetBSD-10.2/evbarm-aarch64/binary/sets/comp.tar.xz 72cb62a28693c9efb2736d4927c68eb1bfe42780abd19ca615367b2ba93346f2"
        ;;
    *) fail "no base files are known for $target" ;;
esac

command -v clang >/dev/null || fail "clang is needed to link"
command -v ld.lld >/dev/null || fail "lld is needed to link"

here=$(cd "$(dirname "$0")/.." && pwd)
root=${SMALLM_SYSROOTS:-$here/target/sysroots}/$target

# Fetches $1, whose SHA-256 is $2, to the file $3.
fetch() {
    archived=$(echo "$1" | sed "s|^$netbsd/|$netbsd_archive/|")
    curl -fsSL --retry 5 --retry-delay 5 -o "$3" "$1" \
        || curl -fsSL --retry 5 --retry-delay 5 -o "$3" "$archived" \
        || fail "cannot fetch $1"
    echo "$2  $3" | sha256sum -c --quiet - || fail "$1 is not the file it was"
}

# Unpacked to one side and moved into place whole, so that a run that was
# cut short leaves nothing that looks complete.
if [ ! -x "$root/cc" ]; then
    rm -rf "$root.part"
    mkdir -p "$root.part"
    echo "$files" | while read -r url sum; do
        file=$root.part/$(basename "$url")
        fetch "$url" "$sum" "$file"
        # Libraries and nothing else. Not every set has both folders.
        tar -xf "$file" -C "$root.part" ./usr/lib 2>/dev/null || true
        tar -xf "$file" -C "$root.part" ./lib 2>/dev/null || true
        rm -f "$file"
    done
    [ -d "$root.part/usr/lib" ] || fail "the base files of $target hold no libraries"
    # OpenBSD has libc.so.104.0 and no libc.so, which only its own linker
    # finds.
    case $target in
        *openbsd)
            for library in "$root.part"/usr/lib/lib*.so.*; do
                name=$(basename "$library")
                ln -sf "$name" "$root.part/usr/lib/${name%%.so.*}.so"
            done
            ;;
    esac
    # The linker as cargo calls it. Rust asks for /usr/lib on OpenBSD, which
    # here would be this machine's own, so that is left out.
    cat > "$root.part/cc" <<EOF
#!/bin/sh
count=\$#
while [ "\$count" -gt 0 ]; do
    argument=\$1
    shift
    count=\$((count - 1))
    if [ "\$argument" = -L ] && [ "\$1" = /usr/lib ]; then
        shift
        count=\$((count - 1))
        continue
    fi
    set -- "\$@" "\$argument"
done
exec clang --target=$triple --sysroot="$root" -fuse-ld=lld "\$@"
EOF
    chmod +x "$root.part/cc"
    rm -rf "$root"
    mv "$root.part" "$root"
fi

variable=CARGO_TARGET_$(echo "$target" | tr 'a-z-' 'A-Z_')_LINKER
export "$variable=$root/cc"

# The target goes right after the command, ahead of a `--`. Rust's own library
# is built too, in the way the caller names or as cargo sees fit.
command=$1
shift
# Tests catch panics, so Rust's library has to be built for that, whatever the
# program does with them.
[ "$command" != test ] || export CARGO_PROFILE_RELEASE_PANIC=unwind
case " $* " in
    *" build-std"* | *"-Zbuild-std"*) exec cargo "$command" --target "$target" "$@" ;;
    *) exec cargo "$command" --target "$target" -Z build-std "$@" ;;
esac
