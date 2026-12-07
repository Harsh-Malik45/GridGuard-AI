from contextlib import contextmanager
from threading import BoundedSemaphore

from fastapi import HTTPException

from backend.config import (
    MAX_CONCURRENT_INFERENCE
)


inference_semaphore = BoundedSemaphore(
    MAX_CONCURRENT_INFERENCE
)


@contextmanager
def inference_slot():

    acquired = inference_semaphore.acquire(
        blocking=False
    )

    if not acquired:

        raise HTTPException(
            status_code=503,
            detail=(
                "Inference service is busy. "
                "Please try again shortly."
            ),
            headers={"Retry-After": "5"}
        )

    try:

        yield

    finally:

        inference_semaphore.release()