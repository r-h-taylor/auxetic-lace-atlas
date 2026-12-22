"""Compile the C sources in this folder on first use (needs a C compiler)."""
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(name, shared=False):
    """Return the path of the compiled ``<name>.c``, building it if needed."""
    src = HERE / f"{name}.c"
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache = Path(os.environ.get("AUXETIC_LACE_CACHE", Path(tempfile.gettempdir()) / f"auxetic_lace_{os.getuid()}"))
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{name}_{tag}{'.so' if shared else ''}"
    if out.exists():
        return out
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("the topology tools need a C compiler (cc, gcc or clang)")
    tmp = out.with_name(f"{out.name}.{os.getpid()}")
    flags = ["-O3", "-w"] + (["-shared", "-fPIC"] if shared else [])
    subprocess.run([cc, *flags, "-o", str(tmp), str(src), "-lm"], check=True)
    os.replace(tmp, out)
    return out
