"""NeMo Framework Docker subprocess interface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

from ecostral.config import NEMO_IMAGE, NEMO_CACHE_DIR, PROJECT_ROOT


class NeMoRunner:
    """
    Runs Python scripts inside the NeMo Framework Megatron Backend Docker container.

    Mounts the project directory at /workspace/ecostral so container scripts
    can import ecostral modules and access model/output directories.
    """

    def __init__(
        self,
        image: str = NEMO_IMAGE,
        shm_size: str = "16g",
        extra_volumes: Optional[dict[str, str]] = None,
        gpus: str = "all",
    ):
        self.image = image
        self.shm_size = shm_size
        self.gpus = gpus
        self.extra_volumes: dict[str, str] = extra_volumes or {}

    def run(
        self,
        script_path: str,
        args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
        timeout: int = 3600,
    ) -> subprocess.CompletedProcess:
        """
        Run `script_path` inside the NeMo container.

        Args:
            script_path: Absolute path to the Python script on the host.
            args: Additional CLI arguments passed to the script.
            env: Extra environment variables to inject into the container.
            timeout: Max runtime in seconds.

        Returns:
            CompletedProcess with returncode, stdout, stderr.
        """
        NEMO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        cmd = [
            "docker", "run", "--rm",
            f"--gpus={self.gpus}",
            f"--shm-size={self.shm_size}",
            "-v", f"{PROJECT_ROOT}:/workspace/ecostral",
            "-v", f"{NEMO_CACHE_DIR}:/root/.cache",
            "-e", "PYTHONPATH=/workspace/ecostral",
        ]

        for host_path, container_path in self.extra_volumes.items():
            cmd += ["-v", f"{host_path}:{container_path}"]

        if env:
            for k, v in env.items():
                cmd += ["-e", f"{k}={v}"]

        cmd.append(self.image)
        cmd += ["python3", script_path]
        if args:
            cmd += args

        print(f"[NeMoRunner] Executing: {' '.join(cmd)}", file=sys.stderr)

        result = subprocess.run(
            cmd,
            capture_output=False,
            timeout=timeout,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"NeMo container exited with code {result.returncode}.\n"
                f"Script: {script_path}"
            )
        return result

    def is_available(self) -> bool:
        """Check if Docker and the NeMo image are available."""
        try:
            result = subprocess.run(
                ["docker", "image", "inspect", self.image],
                capture_output=True,
                timeout=10,
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
