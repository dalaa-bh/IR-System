"""
Launch all micro-services + Streamlit frontend in parallel subprocesses.
Run from the project root:
  py start_services.py
Press Ctrl+C to stop everything.
"""
import subprocess
import sys
import os
import time
import signal
from pathlib import Path

# Ensure all child processes use UTF-8 (required on Windows to read ir_datasets files)
os.environ["PYTHONUTF8"] = "1"

# Re-launch with -X utf8 if not already in UTF-8 mode
if sys.flags.utf8_mode == 0:
    result = subprocess.run(
        [sys.executable, "-X", "utf8"] + sys.argv,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    sys.exit(result.returncode)

ROOT = Path(__file__).parent

SERVICES = [
    # (name, module_path, port)
    ("Preprocessing",        "services.preprocessing_service.app:app",      8001),
    ("Indexing",             "services.indexing_service.app:app",           8002),
    ("Retrieval",            "services.retrieval_service.app:app",          8003),
    ("Ranking/Evaluation",   "services.ranking_evaluation_service.app:app", 8004),
    ("Query Refinement",     "services.query_refinement_service.app:app",   8005),
    ("API Gateway",          "services.api_gateway.app:app",                8000),
]

procs = []


def start_service(name: str, module: str, port: int):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUTF8"] = "1"
    cmd = [
        sys.executable, "-X", "utf8", "-m", "uvicorn",
        module,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--log-level", "warning",
    ]
    p = subprocess.Popen(cmd, env=env, cwd=str(ROOT))
    print(f"  ✓ {name:<26} started on port {port}  (PID {p.pid})")
    return p


def start_frontend():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUTF8"] = "1"
    cmd = [sys.executable, "-X", "utf8", "-m", "streamlit", "run",
           str(ROOT / "frontend" / "app.py"),
           "--server.port", "8501",
           "--server.headless", "true"]
    p = subprocess.Popen(cmd, env=env, cwd=str(ROOT))
    print(f"  ✓ {'Streamlit Frontend':<26} started on port 8501  (PID {p.pid})")
    return p


def shutdown(signum=None, frame=None):
    print("\nShutting down …")
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    print("All services stopped.")
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    print("\n" + "=" * 55)
    print("  IR System – Starting all services")
    print("=" * 55)

    for name, module, port in SERVICES:
        procs.append(start_service(name, module, port))
        time.sleep(0.5)   # stagger startup

    time.sleep(1)
    procs.append(start_frontend())

    print("\n" + "=" * 55)
    print("  All services running.")
    print("  Frontend: http://localhost:8501")
    print("  Gateway:  http://localhost:8000/docs")
    print("  Press Ctrl+C to stop.")
    print("=" * 55 + "\n")

    # Keep alive
    try:
        while True:
            time.sleep(5)
            # Restart any crashed service
            for i, (name, module, port) in enumerate(SERVICES):
                p = procs[i]
                if p.poll() is not None:
                    print(f"  ⚠ {name} crashed – restarting …")
                    procs[i] = start_service(name, module, port)
    except KeyboardInterrupt:
        shutdown()
