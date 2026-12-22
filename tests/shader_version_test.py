"""Check the oldest macOS that a built Metal library asks for.

Usage: python tests/shader_version_test.py MACOS LIBRARY...

A library's header names the oldest macOS it was linked for. A link without a
version names the building Mac's own, so such a library passes every test there
and can still fail to load on an older one.
"""
from pathlib import Path
import struct
import sys


def oldest_macos(library):
    """The macOS version in a .metallib header, as "MAJOR.MINOR"."""
    header = Path(library).read_bytes()[:16]
    if len(header) < 16 or header[:4] != b"MTLB":
        raise ValueError("not a Metal library")
    return "%d.%d" % struct.unpack_from("<HH", header, 12)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__.strip())
    want, failed = sys.argv[1], False
    for library in sys.argv[2:]:
        try:
            got = oldest_macos(library)
        except (OSError, ValueError) as error:
            print(f"{library}: {error}", file=sys.stderr)
            failed = True
            continue
        if got != want:
            print(f"{library}: needs macOS {got}, expected {want}", file=sys.stderr)
            failed = True
        else:
            print(f"{library}: loads on macOS {got} and later")
    sys.exit(failed)


if __name__ == "__main__":
    main()
