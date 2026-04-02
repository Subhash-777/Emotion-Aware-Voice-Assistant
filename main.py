"""
main.py
=======
Section 12 — Unified launcher for Emotion Assistant.

Starts everything from one command:
    python main.py                        # backend + dashboard
    python main.py --backend-only         # backend only (no Vite)
    python main.py --dashboard-only       # dashboard only
    python main.py --device 1             # specific mic device
    python main.py --no-tts               # disable TTS (silent mode)
    python main.py --list-devices         # list mic devices and exit

What it manages:
    1. Pre-flight checks  — models, node_modules, ports
    2. Backend            — uvicorn backend.main_api:app
    3. Dashboard          — npm run dev (Vite)
    4. Shutdown           — Ctrl+C stops both cleanly

Architecture:
    main.py
    ├── preflight()         → checks models, node, ports
    ├── start_backend()     → subprocess: uvicorn
    ├── start_dashboard()   → subprocess: npm run dev
    ├── health_check()      → polls http://localhost:8000/
    └── shutdown()          → terminates both processes cleanly
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent
MODELS_DIR    = ROOT / "models"
DASHBOARD_DIR = ROOT / "dashboard"
OUTPUTS_DIR   = ROOT / "outputs"

BACKEND_HOST  = "0.0.0.0"
BACKEND_PORT  = 8000
DASHBOARD_PORT= 5173

IS_WINDOWS    = platform.system() == "Windows"

# ─── Required model files ─────────────────────────────────────────────────────
REQUIRED_MODELS = [
    "scaler.pkl",
    "pca.pkl",
]
# At least one of these must exist (zone classifier)
CLASSIFIER_MODELS = [
    "zone_classifier.pkl",
    "mlp_sklearn.pkl",
]

# ─── ANSI colours (Windows-safe fallback) ─────────────────────────────────────
try:
    if IS_WINDOWS:
        os.system("color")   # enable ANSI on Windows terminal
    RED    = "\033[91m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
except Exception:
    RED = GREEN = YELLOW = BLUE = CYAN = BOLD = RESET = ""


# ══════════════════════════════════════════════════════════════════════════════
# BANNER
# ══════════════════════════════════════════════════════════════════════════════

def print_banner(args: argparse.Namespace):
    print(f"\n{CYAN}{'═'*62}{RESET}")
    print(f"{BOLD}{CYAN}  🎙  Emotion Assistant  v1.0{RESET}")
    print(f"{CYAN}{'─'*62}{RESET}")
    print(f"  Backend   → http://localhost:{BACKEND_PORT}")
    print(f"  Dashboard → http://localhost:{DASHBOARD_PORT}")
    print(f"  API Docs  → http://localhost:{BACKEND_PORT}/docs")
    print(f"{CYAN}{'─'*62}{RESET}")
    print(f"  Mic device : {args.device}")
    print(f"  TTS        : {'disabled' if args.no_tts else 'enabled (Coqui)'}")
    print(f"  Mode       : "
          f"{'backend only' if args.backend_only else 'dashboard only' if args.dashboard_only else 'full stack'}")
    print(f"{CYAN}{'═'*62}{RESET}\n")


# ══════════════════════════════════════════════════════════════════════════════
# PRE-FLIGHT CHECKS
# ══════════════════════════════════════════════════════════════════════════════

def _check(label: str, ok: bool, msg: str = "", fatal: bool = False) -> bool:
    icon  = f"{GREEN}✅{RESET}" if ok else f"{RED}❌{RESET}"
    extra = f"  {YELLOW}→ {msg}{RESET}" if msg and not ok else ""
    print(f"  {icon}  {label}{extra}")
    if not ok and fatal:
        print(f"\n{RED}  Fatal error — cannot start. Fix above and retry.{RESET}\n")
        sys.exit(1)
    return ok


def preflight(args: argparse.Namespace) -> bool:
    print(f"{BOLD}  Pre-flight checks{RESET}")
    print(f"  {'─'*40}")
    all_ok = True

    # ── Model files ───────────────────────────────────────────────────────────
    for fname in REQUIRED_MODELS:
        ok = (MODELS_DIR / fname).exists()
        _check(f"Model: {fname}", ok,
               f"Run model_training.py first", fatal=not ok)

    clf_ok = any((MODELS_DIR / f).exists() for f in CLASSIFIER_MODELS)
    _check(f"Classifier (zone_classifier.pkl or mlp_sklearn.pkl)",
           clf_ok, "Run model_training.py first", fatal=True)

    # ── Python packages ───────────────────────────────────────────────────────
    packages = {
        "fastapi"      : "pip install fastapi",
        "uvicorn"      : "pip install uvicorn[standard]",
        "sounddevice"  : "pip install sounddevice",
        "librosa"      : "pip install librosa",
        "joblib"       : "pip install joblib",
        "TTS"          : "pip install TTS  (Coqui TTS)",
        "sklearn"      : "pip install scikit-learn",
    }
    for pkg, install_hint in packages.items():
        try:
            __import__(pkg)
            _check(f"Package: {pkg}", True)
        except ImportError:
            tts_optional = pkg == "TTS" and args.no_tts
            _check(f"Package: {pkg}", False,
                   install_hint, fatal=not tts_optional)
            if not tts_optional:
                all_ok = False

    # ── Node / npm (only needed for dashboard) ────────────────────────────────
    if not args.backend_only:
        node_ok = shutil.which("node") is not None
        npm_ok  = shutil.which("npm")  is not None
        _check("Node.js", node_ok, "Install from https://nodejs.org", fatal=False)
        _check("npm",     npm_ok,  "Install from https://nodejs.org", fatal=False)

        if node_ok and npm_ok:
            nm = DASHBOARD_DIR / "node_modules"
            if not nm.exists():
                print(f"\n  {YELLOW}⚡ node_modules missing — running npm install...{RESET}")
                result = subprocess.run(
                    ["npm", "install"],
                    cwd     = str(DASHBOARD_DIR),
                    capture_output = True,
                    text    = True,
                    shell   = IS_WINDOWS,
                )
                nm_ok = result.returncode == 0
                _check("npm install", nm_ok,
                       result.stderr[-300:] if not nm_ok else "")
                if not nm_ok:
                    all_ok = False
            else:
                _check("node_modules", True)
        else:
            all_ok = False

    # ── Output directory ──────────────────────────────────────────────────────
    OUTPUTS_DIR.mkdir(exist_ok=True)
    _check("outputs/ directory", True)

    # ── Port availability ─────────────────────────────────────────────────────
    import socket
    for port, name in [(BACKEND_PORT, "Backend :8000"),
                       (DASHBOARD_PORT, "Dashboard :5173")]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            in_use = s.connect_ex(("localhost", port)) == 0
        if in_use:
            print(f"  {YELLOW}⚠{RESET}  {name} — port {port} already in use "
                  f"(existing process will be used)")
        else:
            _check(f"Port {port} ({name})", True)

    print(f"  {'─'*40}")
    return all_ok


# ══════════════════════════════════════════════════════════════════════════════
# PROCESS LAUNCHERS
# ══════════════════════════════════════════════════════════════════════════════

def start_backend(args: argparse.Namespace) -> subprocess.Popen:
    env = os.environ.copy()
    env["AUDIO_DEVICE"] = str(args.device)
    env["PYTHONPATH"]   = str(ROOT)

    if args.no_tts:
        env["DISABLE_TTS"] = "1"

    cmd = [
        sys.executable, "-m", "uvicorn",
        "backend.main_api:app",
        "--host",     BACKEND_HOST,
        "--port",     str(BACKEND_PORT),
        "--log-level","info",
        "--no-access-log",   # cleaner output (access logged separately)
    ]

    print(f"\n  {GREEN}▶  Starting backend...{RESET}")
    print(f"     {CYAN}{' '.join(cmd)}{RESET}")

    proc = subprocess.Popen(
        cmd,
        cwd    = str(ROOT),
        env    = env,
        # Don't capture — let logs flow to terminal
        stdout = None,
        stderr = None,
        shell  = False,
    )
    return proc


def start_dashboard() -> subprocess.Popen:
    cmd = ["npm", "run", "dev"]
    print(f"\n  {GREEN}▶  Starting dashboard...{RESET}")
    print(f"     {CYAN}cd dashboard && npm run dev{RESET}")

    proc = subprocess.Popen(
        cmd,
        cwd    = str(DASHBOARD_DIR),
        stdout = None,
        stderr = None,
        shell  = IS_WINDOWS,
    )
    return proc


# ══════════════════════════════════════════════════════════════════════════════
# HEALTH CHECK
# ══════════════════════════════════════════════════════════════════════════════

def wait_for_backend(timeout: float = 60.0) -> bool:
    """
    Poll http://localhost:8000/ until it responds or timeout.
    Coqui TTS takes ~8s to load on first run — so we wait up to 60s.
    """
    import urllib.request, urllib.error

    deadline = time.time() + timeout
    attempt  = 0
    print(f"\n  Waiting for backend (Coqui TTS load ~8s) ", end="", flush=True)

    while time.time() < deadline:
        try:
            urllib.request.urlopen(
                f"http://localhost:{BACKEND_PORT}/",
                timeout=2
            )
            print(f"  {GREEN}✅ Backend ready{RESET}")
            return True
        except (urllib.error.URLError, ConnectionRefusedError, OSError):
            print(".", end="", flush=True)
            attempt += 1
            time.sleep(1.5)

    print(f"\n  {RED}❌ Backend did not start within {timeout}s{RESET}")
    return False


def print_ready_message():
    print(f"\n{GREEN}{'═'*62}{RESET}")
    print(f"{BOLD}{GREEN}  ✅  Emotion Assistant is running!{RESET}")
    print(f"{GREEN}{'─'*62}{RESET}")
    print(f"  🌐  Dashboard  →  {CYAN}http://localhost:{DASHBOARD_PORT}{RESET}")
    print(f"  🔌  Backend    →  {CYAN}http://localhost:{BACKEND_PORT}{RESET}")
    print(f"  📖  API Docs   →  {CYAN}http://localhost:{BACKEND_PORT}/docs{RESET}")
    print(f"  📊  Zone API   →  {CYAN}http://localhost:{BACKEND_PORT}/zone{RESET}")
    print(f"{GREEN}{'─'*62}{RESET}")
    print(f"  Press {BOLD}Ctrl+C{RESET} to stop everything cleanly.")
    print(f"{GREEN}{'═'*62}{RESET}\n")


# ══════════════════════════════════════════════════════════════════════════════
# DEVICE LISTING HELPER
# ══════════════════════════════════════════════════════════════════════════════

def list_devices():
    try:
        import sounddevice as sd
        print(f"\n{CYAN}{'═'*62}{RESET}")
        print(f"  Available Audio Input Devices")
        print(f"{'─'*62}")
        found = False
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                is_default = i == sd.default.device[0]
                marker     = f"  {GREEN}◄ default{RESET}" if is_default else ""
                print(
                    f"  [{i:2d}] {d['name']:<42} "
                    f"SR={int(d['default_samplerate'])}  "
                    f"ch={d['max_input_channels']}"
                    f"{marker}"
                )
                found = True
        if not found:
            print(f"  {RED}No input devices found.{RESET}")
        print(f"{'─'*62}")
        print(f"  Usage: python main.py --device <index>")
        print(f"{CYAN}{'═'*62}{RESET}\n")
    except ImportError:
        print(f"  {RED}sounddevice not installed — run: pip install sounddevice{RESET}")


# ══════════════════════════════════════════════════════════════════════════════
# SHUTDOWN HANDLER
# ══════════════════════════════════════════════════════════════════════════════

_processes: list[subprocess.Popen] = []


def shutdown(signum=None, frame=None):
    print(f"\n\n{YELLOW}  Shutting down Emotion Assistant...{RESET}")
    for proc in _processes:
        if proc.poll() is None:
            try:
                if IS_WINDOWS:
                    # Windows: terminate process group
                    subprocess.call(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    print(f"{GREEN}  ✅ Clean shutdown complete.{RESET}\n")
    sys.exit(0)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emotion Assistant — unified launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                        Start full stack (backend + dashboard)
  python main.py --device 1             Use mic device index 1
  python main.py --no-tts               Disable TTS output
  python main.py --backend-only         Backend only (no dashboard)
  python main.py --dashboard-only       Dashboard only (backend already running)
  python main.py --list-devices         List audio input devices
        """,
    )
    parser.add_argument("--device",         type=int,  default=0,
                        help="Mic device index (default: 0)")
    parser.add_argument("--no-tts",         action="store_true",
                        help="Disable TTS — run in silent/observe mode")
    parser.add_argument("--backend-only",   action="store_true",
                        help="Start backend only, skip dashboard")
    parser.add_argument("--dashboard-only", action="store_true",
                        help="Start dashboard only (backend assumed running)")
    parser.add_argument("--list-devices",   action="store_true",
                        help="List audio input devices and exit")
    parser.add_argument("--skip-checks",    action="store_true",
                        help="Skip pre-flight checks (faster restart)")
    parser.add_argument("--port",           type=int,  default=BACKEND_PORT,
                        help=f"Backend port (default: {BACKEND_PORT})")
    return parser.parse_args()


def main():
    global BACKEND_PORT
    args = parse_args()

    # ── List devices and exit ─────────────────────────────────────────────────
    if args.list_devices:
        list_devices()
        return

    # ── Override port if specified ────────────────────────────────────────────
    if args.port != BACKEND_PORT:
        BACKEND_PORT = args.port

    # ── Banner ────────────────────────────────────────────────────────────────
    print_banner(args)

    # ── Pre-flight ────────────────────────────────────────────────────────────
    if not args.skip_checks and not args.dashboard_only:
        ok = preflight(args)
        if not ok:
            print(f"\n{RED}  Pre-flight failed — fix errors above and retry.{RESET}\n")
            sys.exit(1)
        print(f"\n  {GREEN}All checks passed.{RESET}")

    # ── Register signal handlers ──────────────────────────────────────────────
    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Start processes ───────────────────────────────────────────────────────
    if not args.dashboard_only:
        backend_proc = start_backend(args)
        _processes.append(backend_proc)

        # Wait for backend to be healthy
        if not wait_for_backend(timeout=90.0):
            print(f"{RED}  Backend failed to start — check logs above.{RESET}")
            shutdown()

    if not args.backend_only:
        dashboard_proc = start_dashboard()
        _processes.append(dashboard_proc)
        time.sleep(2)   # give Vite a moment to bind

    # ── Print ready message ───────────────────────────────────────────────────
    print_ready_message()

    # ── Keep-alive loop ───────────────────────────────────────────────────────
    try:
        while True:
            # Check if any child process died unexpectedly
            for proc in list(_processes):
                if proc.poll() is not None:
                    name = "Backend" if proc == _processes[0] else "Dashboard"
                    code = proc.returncode
                    print(f"\n  {RED}⚠  {name} process exited (code={code}).{RESET}")
                    if name == "Backend":
                        print(f"  {YELLOW}Attempting backend restart...{RESET}")
                        _processes.remove(proc)
                        new_proc = start_backend(args)
                        _processes.append(new_proc)
                        if not wait_for_backend(timeout=90.0):
                            print(f"  {RED}Backend restart failed.{RESET}")
                            shutdown()
                        else:
                            print(f"  {GREEN}Backend restarted.{RESET}")
            time.sleep(3)

    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()