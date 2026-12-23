"""Compile the stage shaders for Apple GPUs that this Mac does not have.

Usage: python tools/older_gpu_kernels.py [--list] [--gpu NAME...] [--build DIR]

Reads the compiled shaders in DIR (build/ by default). Prints how many kernels
of each file use tensor operations (matmul2d), then has Apple's offline
compiler, metal-tt, turn every other kernel into machine code for each GPU.
Nothing runs on a GPU. Exits 1 if a kernel does not compile.

metal-tt cannot translate a kernel with a tensor operation for any GPU, the M5
included, so those are listed and not checked. A kernel that compiles can
still need more threads per group than the GPU allows it.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

GPUS = {"M1": "applegpu_g13g", "M2": "applegpu_g14g", "M3": "applegpu_g15g",
        "M4": "applegpu_g16g", "M5 Max": "applegpu_g17s"}
NAME = r'@("[^"]+"|[\w.$]+)'


def xcrun(*command):
    return subprocess.run(["xcrun", *map(str, command)], capture_output=True, text=True)


def kernels(air):
    """{kernel: whether it reaches a tensor operation} for one .air file."""
    done = xcrun("metal-opt", "-S", air, "-o", "-")
    if done.returncode:
        sys.exit(f"{air}: {done.stderr.strip()[:300]}")
    calls, function = {}, None
    for line in done.stdout.splitlines():
        start = re.match(r"define .*?" + NAME + r"\(", line)
        if start:
            function = start.group(1).strip('"')
            calls[function] = set()
        elif line.startswith("}"):
            function = None
        elif function:
            calls[function].update(n.strip('"') for n in re.findall(NAME, line))
    listed = re.search(r"^!air\.kernel = !\{([^}]*)\}", done.stdout, re.M)
    found = {}
    for node in re.findall(r"!(\d+)", listed.group(1)) if listed else ():
        kernel = re.search(rf"^!{node} = !\{{.*?{NAME}", done.stdout, re.M).group(1).strip('"')
        seen, todo = set(), [kernel]
        while todo:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                todo += calls.get(name, ())
        found[kernel] = any("tensorops_impl_matmul2d" in n and "run" in n for n in seen)
    return found


def translate(library, names, gpu):
    """metal-tt's complaint about these kernels on this GPU, or None."""
    script = {"pipeline_descriptors": {"compute_pipeline_descriptors": [
        {"compute_function_descriptor": f"file:{library}#{name}"} for name in names]}}
    with tempfile.TemporaryDirectory() as scratch:
        pipelines = Path(scratch, "kernels.mtl4-json")
        pipelines.write_text(json.dumps(script))
        done = xcrun("metal-tt", "-arch", GPUS[gpu], "-platform_version", "macos", "26.2", "26.2",
                     library, pipelines, "-o", Path(scratch, "out"))
    return (done.stderr or done.stdout).strip() if done.returncode else None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="also name the kernels with tensor operations")
    parser.add_argument("--gpu", nargs="+", choices=GPUS, default=list(GPUS))
    parser.add_argument("--build", type=Path, default=Path(__file__).resolve().parents[1] / "build")
    options = parser.parse_args()
    library = (options.build / "stages.metallib").resolve()
    symbols = xcrun("metal-nm", library)
    if symbols.returncode:
        sys.exit(f"{library}: {symbols.stderr.strip()[:300]}\nRun make build/stages.metallib first.")
    linked = {line.split()[-1].lstrip("_") for line in symbols.stdout.splitlines() if " T " in line}

    files = sorted(options.build.glob("*.air"))
    with ThreadPoolExecutor(4) as pool:
        shaders = dict(zip((f.stem for f in files), pool.map(kernels, files)))
    # Objects of the standalone libraries are in the same folder.
    shaders = {name: found for name, found in shaders.items() if linked.issuperset(found)}
    plain, tensor = [], 0
    for name, found in shaders.items():
        uses = [k for k in found if found[k]]
        plain += (k for k in found if not found[k])
        tensor += len(uses)
        print(f"{name:20} {len(uses):3} of {len(found):3} kernels use tensor operations")
        if options.list and uses:
            print("   ", " ".join(uses))
    print(f"{'total':20} {tensor:3} of {tensor + len(plain):3}, in "
          f"{sum(any(f.values()) for f in shaders.values())} of {len(shaders)} files")
    if len(linked) != tensor + len(plain):
        sys.exit(f"the library has {len(linked)} kernels: rebuild it")

    failed = False
    with ThreadPoolExecutor(2) as pool:
        for gpu, error in zip(options.gpu, pool.map(lambda g: translate(library, plain, g), options.gpu)):
            print(f"{gpu}: " + (f"does not compile\n{error[:2000]}" if error else
                                f"{len(plain)} kernels without tensor operations compile"))
            failed |= error is not None
    sys.exit(failed)


if __name__ == "__main__":
    main()
