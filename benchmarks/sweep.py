
import os
import sys
import time
import signal
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

import httpx


ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_DIR = ROOT / "benchmarks"

BASE_URL = "http://127.0.0.1:8000"

CONFIGURATIONS = [
    (4, 10),
    (8, 10),
    (16, 10),
    (8, 5),
    (8, 20)
]

STARTUP_TIMEOUT = 120

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

RESULTS_DIR = (
    BENCHMARK_DIR / "sweeps" / RUN_ID
)


def check_port():

    import socket

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    ) as sock:

        if sock.connect_ex(
            ("127.0.0.1", 8000)
        ) == 0:

            raise RuntimeError(
                "Port 8000 is already in use. "
                "Stop the existing server first."
            )


def start_server(batch_size, wait_ms, log_file):

    env = os.environ.copy()

    env["MAX_BATCH_SIZE"] = str(batch_size)
    env["MAX_WAIT_MS"] = str(wait_ms)

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--workers",
        "1",
        "--no-access-log"
    ]

    options = {}

    if os.name == "nt":
        options["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP
        )

    return subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        **options
    )


def wait_for_server(process):

    deadline = (
        time.monotonic() + STARTUP_TIMEOUT
    )

    while time.monotonic() < deadline:

        if process.poll() is not None:
            raise RuntimeError(
                "Server exited during startup. "
                "Check the server log."
            )

        try:
            response = httpx.get(
                BASE_URL + "/health",
                timeout=2.0
            )

            if (
                response.status_code == 200
                and response.json().get("status")
                == "healthy"
            ):
                return

        except httpx.HTTPError:
            pass

        time.sleep(0.5)

    raise TimeoutError(
        "Server startup timed out."
    )


def stop_server(process):

    if process.poll() is not None:
        return

    try:

        if os.name == "nt":
            process.send_signal(
                signal.CTRL_BREAK_EVENT
            )
        else:
            process.send_signal(
                signal.SIGINT
            )

        process.wait(timeout=30)

    except (subprocess.TimeoutExpired, OSError):

        process.terminate()

        try:
            process.wait(timeout=10)

        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_configuration(batch_size, wait_ms):

    name = f"batch{batch_size}_wait{wait_ms}"

    print("\n" + "=" * 60)
    print(f"Running configuration: {name}")
    print("=" * 60, flush=True)

    check_port()

    log_path = RESULTS_DIR / f"{name}.log"

    with open(
        log_path, "w", encoding="utf-8"
    ) as log_file:

        process = start_server(
            batch_size,
            wait_ms,
            log_file
        )

        try:

            wait_for_server(process)

            print("Server is ready.", flush=True)

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.comparison"
                ],
                cwd=ROOT,
                check=True
            )

            source = (
                BENCHMARK_DIR
                / "comparison_results.csv"
            )

            destination = (
                RESULTS_DIR / f"{name}.csv"
            )

            shutil.copy2(
                source,
                destination
            )

            print(
                f"Results saved: {destination}",
                flush=True
            )

        finally:

            print("Stopping server...", flush=True)

            stop_server(process)

    time.sleep(2)


def main():

    check_port()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    print("InferenceFlow Benchmark Sweep")
    print(f"Run ID: {RUN_ID}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print(f"Results directory: {RESULTS_DIR}")

    for batch_size, wait_ms in CONFIGURATIONS:

        run_configuration(
            batch_size,
            wait_ms
        )

    print("\n" + "=" * 60)
    print("Benchmark sweep completed.")
    print(f"All results saved in: {RESULTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
