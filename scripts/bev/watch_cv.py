"""Windows: wait for the exact training process, then verify and aggregate Train CV."""
import ctypes
from ctypes import wintypes as w
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def wait_for(pid):
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = w.HANDLE
    k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    k.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
    k.CloseHandle.argtypes = [w.HANDLE]
    handle = k.OpenProcess(0x100000 | 0x1000, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        code = w.DWORD()
        print("Attached", pid, flush=True)
        if k.WaitForSingleObject(handle, 0xffffffff) != 0 or not k.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        if code.value:
            raise RuntimeError(f"training exit {code.value}")
    finally:
        k.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pid", type=int)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if run.parent != Path("data/training_runs").resolve() or not run.name.startswith("ab"):
        parser.error("expected a Train ablation run")
    cfg = json.loads((run / "run.json").read_text(encoding="utf8"))
    if cfg["args"].get("final") or cfg["args"]["fold"] != 0:
        parser.error("Train CV only")
    wait_for(args.pid)
    scripts = Path(__file__).resolve().parent
    if hashlib.sha256((scripts / "train.py").read_bytes()).hexdigest() != cfg["script_sha256"]:
        raise RuntimeError("training script changed")
    for i in range(1, 6):
        json.loads((run / f"fold-{i}/summary.json").read_text(encoding="utf8"))
    def call(script, *params):
        return subprocess.check_output([sys.executable, "-X", "utf8", scripts / script, *params])
    call("report.py", run)
    report = json.loads(call("compare_cv.py", run))
    if run.name == "ab01-mask-others":
        report["occupancy"] = json.loads(call("occupancy.py"))
    path = run / "paired.json"
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(path)


if __name__ == "__main__":
    main()
