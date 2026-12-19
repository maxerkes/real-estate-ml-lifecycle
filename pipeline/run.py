
import subprocess
import sys
import time

from src.config import ROOT_DIR


STAGES = [
    ("prepare", "src.data.prepare"),
    ("train", "src.models.train"),
    ("register", "src.models.register"),
    ("evaluate", "src.evaluation.evaluate"),
    ("validate", "src.evaluation.validate"),
    ("publish", "src.models.publish"),
]


def run_stage(name: str, module: str):

    print("\n" + "=" * 60, flush=True)
    print(f"Starting stage: {name}", flush=True)
    print("=" * 60, flush=True)

    start = time.perf_counter()

    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT_DIR,
        check=True
    )

    duration = time.perf_counter() - start

    print(
        f"Stage {name} completed "
        f"in {duration:.2f} seconds",
        flush=True
    )


def main():

    start = time.perf_counter()

    for name, module in STAGES:

        try:
            run_stage(name, module)

        except subprocess.CalledProcessError as error:

            print(
                f"\nPipeline FAILED at stage: {name}",
                flush=True
            )

            sys.exit(error.returncode)

    duration = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("Pipeline completed successfully")
    print(f"Total duration: {duration:.2f} seconds")
    print("=" * 60)


if __name__ == "__main__":
    main()
