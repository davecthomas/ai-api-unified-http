# tests/video_fake.py

"""
A fake video client that answers with the library's own types.

The library hands a finished video back as a file it wrote into the
directory the request's properties named, not as bytes. A test double that
invents its own shape for that (a `data` attribute, a status of
"succeeded") passes against code that would fail on every real job, which
is how the job runner once shipped reading a field the library never had.
So this fake builds `AIVideoGenerationJob`, `AIVideoGenerationResult` and
`AIVideoArtifact`, and writes the file where the library would.
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from ai_api_unified import AIBaseVideoProperties
from ai_api_unified.ai_base import (
    AIVideoArtifact,
    AIVideoGenerationJob,
    AIVideoGenerationResult,
    AIVideoGenerationStatus,
)

OUTPUT_DIR_KEY: str = "resolved_output_dir"


def video_client(
    data: bytes | None = b"video-bytes",
    *,
    progress_percent: float | None = None,
    status: AIVideoGenerationStatus = AIVideoGenerationStatus.COMPLETED,
    error_message: str | None = None,
) -> MagicMock:
    """A video client whose one job finishes at once.

    Args:
        data: The finished video's bytes, written to a file as the library
            does. None for a result with no artifact.
        progress_percent: What the provider reports, or None for nothing.
        status: The job's terminal state.
        error_message: The provider's reason, for a failed job.

    Returns:
        MagicMock: The client. `client.output_dirs` lists the directory each
            submit was given, so a test can check it was removed.
    """
    client = MagicMock()
    client.output_dirs = []

    def submit(prompt: str, properties: AIBaseVideoProperties) -> AIVideoGenerationJob:
        assert properties.output_dir is not None, "the job names no directory"
        client.output_dirs.append(properties.output_dir)
        return AIVideoGenerationJob(
            job_id="job-1",
            provider_job_id="provider-job-1",
            status=status,
            progress_percent=progress_percent,
            error_message=error_message,
            provider_engine="openai",
            provider_metadata={OUTPUT_DIR_KEY: str(properties.output_dir)},
        )

    def download(job: AIVideoGenerationJob) -> AIVideoGenerationResult:
        artifacts: list[AIVideoArtifact] = []
        if data is not None:
            path: Path = Path(str(job.provider_metadata[OUTPUT_DIR_KEY])) / "video.mp4"
            path.write_bytes(data)
            artifacts.append(AIVideoArtifact(file_path=path, duration_seconds=4))
        return AIVideoGenerationResult(job=job, artifacts=artifacts)

    client.submit_video_generation = MagicMock(side_effect=submit)
    client.get_video_generation_job = MagicMock(side_effect=lambda job: job)
    client.download_video_result = MagicMock(side_effect=download)
    return client


def properties() -> Any:
    """The properties the route builds for a request that names none."""
    return AIBaseVideoProperties(download_outputs=True)
