"""Download the dataset at its pinned revision into a folder, for the image build.

    python3 download_data.py <repository> <revision> <folder>

The hub gives one address a fixed number of requests in each window of five minutes, and the
dataset is thousands of files, so a plain download is refused part of the way through (status
429). Here a request that is refused waits for the window to end and is made again, so the
download finishes without a token. A request that fails for a passing reason (a timeout, a
dropped connection, an error of the server) is made again a few times before the build gives up.
A file that is already in the folder is not asked for again, since the revision is a commit.
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import requests
from huggingface_hub import HfApi, hf_hub_download

Result = TypeVar("Result")

WORKERS = 8
WINDOW_SECONDS = 300  # how long the hub's window is, used when a refusal does not say
MARGIN_SECONDS = 5
MAX_WAITS = 12  # for one request, far more than a download needs
MAX_FAULTS = 5  # passing failures of one request before the build gives up
FAULT_SECONDS = 10
PASSING = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def chain(problem: BaseException) -> list[BaseException]:
    """The error and every error behind it: the hub's refusal is often the cause of the error
    raised, not the error itself."""
    errors = []
    seen: BaseException | None = problem
    while seen is not None and seen not in errors:
        errors.append(seen)
        seen = seen.__cause__ or seen.__context__
    return errors


def seconds_refused(problem: BaseException) -> float | None:
    """How long to wait when `problem` is the hub refusing for its request limit, else None. Its
    RateLimit header says when the window ends ("resolvers";r=0;t=139)."""
    for error in chain(problem):
        response = getattr(error, "response", None)
        if response is not None and response.status_code == 429:
            stated = re.search(r"\bt=(\d+)", response.headers.get("ratelimit", ""))
            return float(stated.group(1)) if stated else float(WINDOW_SECONDS)
    return None


def passing(problem: BaseException) -> bool:
    """Whether `problem` is a failure that another attempt may not meet: the connection, a
    timeout, or an error on the server's side. A file or a revision that is not there is not."""
    for error in chain(problem):
        response = getattr(error, "response", None)
        if response is not None and response.status_code >= 500:
            return True
        if isinstance(error, PASSING):
            return True
    return False


def patiently(request: Callable[[], Result], name: str) -> Result:
    """Make one request, again after each refusal for the request limit once the window has
    ended, and again a few times after a passing failure."""
    waits = 0
    faults = 0
    while True:
        try:
            return request()
        except Exception as problem:
            refused = seconds_refused(problem)
            if refused is not None and waits < MAX_WAITS:
                waits += 1
                time.sleep(refused + MARGIN_SECONDS)
            elif refused is None and passing(problem) and faults < MAX_FAULTS:
                faults += 1
                time.sleep(FAULT_SECONDS)
            else:
                print(f"{name}: giving up after {waits} refusals and {faults} failures", flush=True)
                raise


def download(repository: str, revision: str, folder: str, path: str) -> None:
    """One file into the folder."""
    patiently(
        lambda: hf_hub_download(repository, path, repo_type="dataset", revision=revision, local_dir=folder),
        path,
    )


def main() -> None:
    repository, revision, folder = sys.argv[1:4]
    listed = patiently(
        lambda: HfApi().list_repo_files(repository, repo_type="dataset", revision=revision),
        "the list of files",
    )
    paths = sorted(path for path in listed if path.startswith("data/"))
    print(f"{len(paths)} files to download", flush=True)

    started = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(download, repository, revision, folder, path) for path in paths]
        try:
            for done, future in enumerate(futures, 1):
                future.result()
                if done % 500 == 0 or done == len(paths):
                    print(f"{done} of {len(paths)} files after {time.time() - started:.0f} s", flush=True)
        except BaseException:
            # One file that cannot be had ends the build, without waiting for the rest.
            pool.shutdown(wait=False, cancel_futures=True)
            raise


if __name__ == "__main__":
    main()
