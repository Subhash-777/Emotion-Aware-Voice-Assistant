# verify_env.py
"""
Run with:  python verify_env.py
Checks every required library and prints version + status.
Exit code 0 = all OK.  Exit code 1 = one or more failures.
"""

import sys
import importlib

REQUIREMENTS = [
    # (import_name,          pip/conda package name,     version_attr)
    ("numpy",                "numpy",                    "__version__"),
    ("pandas",               "pandas",                   "__version__"),
    ("sklearn",              "scikit-learn",             "__version__"),
    ("torch",                "pytorch",                  "__version__"),
    ("torchaudio",           "torchaudio",               "__version__"),
    ("librosa",              "librosa",                  "__version__"),
    ("soundfile",            "soundfile",                "__version__"),
    ("matplotlib",           "matplotlib",               "__version__"),
    ("seaborn",              "seaborn",                  "__version__"),
    ("sounddevice",          "sounddevice",              "__version__"),
    ("pyaudio",              "pyaudio",                  "__version__"),
    ("whisper",              "openai-whisper",           "__version__"),
    ("faster_whisper",       "faster-whisper",           "__version__"),
    ("langdetect",           "langdetect",               "VERSION"),
    ("pyttsx3",              "pyttsx3",                  "__version__"),
    ("gtts",                 "gTTS",                     "__version__"),
    ("TTS",                  "TTS (Coqui)",               "__version__"),
    ("fastapi",              "fastapi",                  "__version__"),
    ("uvicorn",              "uvicorn",                  "__version__"),
    ("websockets",           "websockets",               "__version__"),
    ("multipart",            "python-multipart",         "__version__"),
    ("aiofiles",             "aiofiles",                 "__version__"),
    ("imbalanced_learn",     "imbalanced-learn",         "__version__"),  # imblearn
    ("tabulate",             "tabulate",                 "__version__"),
    ("colorama",             "colorama",                 "__version__"),
    ("tqdm",                 "tqdm",                     "__version__"),
    ("joblib",               "joblib",                   "__version__"),
    ("parselmouth",          "praat-parselmouth",        "__version__"),
]

# Some packages have a different top-level import name
IMPORT_OVERRIDES = {
    "imbalanced_learn": "imblearn",
    "pyaudio":          "pyaudio",
    "multipart":        "multipart",
}

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def check_package(import_name, pkg_label, version_attr):
    actual_import = IMPORT_OVERRIDES.get(import_name, import_name)
    try:
        mod = importlib.import_module(actual_import)
        version = getattr(mod, version_attr, "unknown")
        return True, version
    except ImportError as e:
        return False, str(e)

def main():
    print(f"\n{BOLD}{'='*65}{RESET}")
    print(f"{BOLD}  Emotion-Aware Voice Assistant — Environment Verification{RESET}")
    print(f"{BOLD}  Python {sys.version}{RESET}")
    print(f"{BOLD}{'='*65}{RESET}\n")

    col_w = [30, 22, 10]
    header = f"{'Package':<{col_w[0]}}{'Import Name':<{col_w[1]}}{'Status':<{col_w[2]}}Version"
    print(f"{BOLD}{header}{RESET}")
    print("-" * 75)

    failures = []
    for import_name, pkg_label, version_attr in REQUIREMENTS:
        ok, version = check_package(import_name, pkg_label, version_attr)
        actual_import = IMPORT_OVERRIDES.get(import_name, import_name)
        status_str = f"{GREEN}✓ OK{RESET}" if ok else f"{RED}✗ FAIL{RESET}"
        ver_str    = version if ok else f"{RED}{version}{RESET}"
        print(f"{pkg_label:<{col_w[0]}}{actual_import:<{col_w[1]}}{status_str:<{col_w[1]}}{ver_str}")
        if not ok:
            failures.append(pkg_label)

    print("-" * 75)

    # Extra: torch GPU check
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        device_name    = torch.cuda.get_device_name(0) if cuda_available else "CPU only"
        gpu_str = f"{GREEN}CUDA available — {device_name}{RESET}" if cuda_available \
                  else f"{YELLOW}No CUDA — running on CPU{RESET}"
        print(f"\n{'PyTorch device':<{col_w[0]}}{gpu_str}")
    except Exception:
        pass

    # Extra: sounddevice input devices
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        input_count  = sum(1 for d in devices if d["max_input_channels"] > 0)
        output_count = sum(1 for d in devices if d["max_output_channels"] > 0)
        print(f"{'Audio devices':<{col_w[0]}}{GREEN}Input: {input_count}  Output: {output_count}{RESET}")
    except Exception as e:
        print(f"{'Audio devices':<{col_w[0]}}{YELLOW}Warning: {e}{RESET}")

    print()
    if failures:
        print(f"{RED}{BOLD}[FAIL] {len(failures)} package(s) missing: {', '.join(failures)}{RESET}")
        print(f"{YELLOW}Re-run the install commands in Section 1.2 for the listed packages.{RESET}\n")
        sys.exit(1)
    else:
        print(f"{GREEN}{BOLD}[PASS] All {len(REQUIREMENTS)} packages verified successfully.{RESET}")
        print(f"{GREEN}Environment 'emotion_assistant' is ready.{RESET}\n")
        sys.exit(0)

if __name__ == "__main__":
    main()