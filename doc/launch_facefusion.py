#!/usr/bin/env python3
import os
import sys
import subprocess

FACEFUSION_DIR = "/Users/lalitmishra/facefusion"
VENV_PYTHON = os.path.join(FACEFUSION_DIR, "venv", "bin", "python")
FACEFUSION_SCRIPT = os.path.join(FACEFUSION_DIR, "facefusion.py")


def main():
    if not os.path.exists(FACEFUSION_SCRIPT):
        print(f"Error: Could not find FaceFusion at {FACEFUSION_SCRIPT}")
        sys.exit(1)

    if not os.path.exists(VENV_PYTHON):
        print(f"Error: Virtual environment Python not found at {VENV_PYTHON}")
        sys.exit(1)

    print("Select Execution Mode for M1 MacBook:")
    print("  1) CPU Safe Mode (Stable for long videos, 8 threads) [Default]")
    print("  2) CoreML GPU Mode (Faster, best without face_enhancer)")
    choice = input("Enter choice (1 or 2) [1]: ").strip()

    provider = "coreml" if choice == "2" else "cpu"

    cmd = [
        VENV_PYTHON,
        FACEFUSION_SCRIPT,
        "run",
        "--open-browser",
        "--execution-providers", provider,
        "--execution-thread-count", "8",
        "--video-memory-strategy", "strict"
    ]

    print(f"\nLaunching FaceFusion using '{provider}'...")
    print("Command:", " ".join(cmd))
    print("-" * 50)

    try:
        subprocess.run(cmd, cwd=FACEFUSION_DIR, check=True)
    except KeyboardInterrupt:
        print("\nFaceFusion stopped by user.")
    except subprocess.CalledProcessError as e:
        print(f"\nFaceFusion exited with error code {e.returncode}.")


if __name__ == "__main__":
    main()
