# Platforms

Where SmaLLM runs, and how that is known. "Every test" is the whole suite,
which runs with every change to `main`: the kernels against their portable
definitions, small models against llama.cpp's results, and the program, the
server and the installer. A test that needs a big model runs on the
developer's machine before a release.

## Systems

| System | Processors | Tested with every change | Ready-made program |
|---|---|---|---|
| Linux | x86-64, ARM64 | Every test, on real machines | Yes, one with GPUs and one without |
| Linux | ARMv7, ARMv6, 64-bit RISC-V | Every test, emulated | Yes |
| Linux | 32-bit x86, 64-bit LoongArch, little-endian POWER | Every test, emulated but for x86 | No |
| macOS | Apple silicon | Every test, on a real machine | Yes |
| macOS | Intel | Built, and not run | Yes |
| Windows | x86-64, ARM64 | Every test, on real machines | Yes |
| FreeBSD 14.5 and 15.1 | x86-64 | Every test, in a virtual machine | Yes |
| FreeBSD | ARM64 | Kernels, threads, file mapping and the program, emulated | Yes |
| FreeBSD 15.1 | 64-bit RISC-V | The same | No |
| OpenBSD 8.0 | x86-64 | Every test, in a virtual machine | Yes, for this version alone |
| OpenBSD 8.0 | ARM64 | Kernels, threads, file mapping and the program, emulated | Yes, for this version alone |
| NetBSD 11.1 | x86-64 | Every test, in a virtual machine | Yes, for 10 and later |
| NetBSD 11.1 | ARM64 | Kernels, threads, file mapping and the program, emulated | Yes, for 10 and later |
| DragonFly BSD 6.4 | x86-64 | Every test, in a virtual machine | Yes |
| illumos: OmniOS, OpenIndiana | x86-64 | Every test, in virtual machines | Yes |
| Solaris 11.4 | x86-64 | Every test, in a virtual machine | No |
| Haiku R1 beta 6 | x86-64 | Every test, in a virtual machine | No |
| Android 14 | x86-64 | The engine's tests and the program, in the emulator | No |
| Android | ARM64 | Built, and not run | No |

`install.sh` takes the ready-made program where there is one, and builds
SmaLLM from source elsewhere. A build needs Rust 1.85 or newer and a C
compiler to link with, and nothing else.

It goes to `~/.local/bin`. On Haiku that is `~/config/non-packaged/bin`, which
the system looks in on its own. `SMALLM_PREFIX` names another folder.

The program for Linux is static, so it needs nothing of the distribution. The
installer does both on nine of them with every change, the download and the
build: Debian 13, Ubuntu 22.04, Fedora, AlmaLinux 9, Amazon Linux 2023, Arch
Linux, openSUSE Tumbleweed, Alpine Linux and Void Linux.

A machine without internet can install from a folder with a release's
`SHA256SUMS` and the package for that machine:

```sh
SMALLM_RELEASES=file:///media/usb/smallm sh install.sh
```

## Processors

| Processor | Kernels |
|---|---|
| x86-64 with AVX2 (Intel since 2013, AMD since 2015) | AVX2, with VNNI where there is some |
| x86-64 before that | Portable. Tested emulated, as a Core 2 of 2006. |
| ARM64 | NEON, with the dot product where there is one |
| 64-bit RISC-V with vectors of version 1.0 | RISC-V vectors, in registers of any size. Tested emulated, at 128, 256, 512 and 1024 bits. No board has run them yet. |
| 64-bit RISC-V without them, or with an older version | Portable |
| 32-bit ARM, 32-bit x86, LoongArch, POWER | Portable. Tested emulated, but for x86. |

`smallm bench` names the kernels it runs with.

RISC-V's vectors are used on Linux and Android, whose kernels say whether a
CPU has version 1.0. Chips with a draft of it, such as T-Head's C906 and
C910, run the portable kernels.

## GPUs

Metal on Apple silicon, and Vulkan everywhere else that has a driver for it.
Vulkan was measured on Linux with NVIDIA's cards, and tried with the Raspberry
Pi 5's GPU, which is slower than its CPU. Other cards, Windows and the BSDs are
untried. [PARITY.md](PARITY.md) has the measurements.

## What will not work

Big-endian machines, such as IBM Z and most SPARC. GGUF files are
little-endian, and the engine reads weights in place from the file, so it
refuses to be built for one.
