"""Run sharding contracts with an isolated JAX CPU topology."""

import os
import subprocess
import sys
import textwrap


def run_on_cpu_devices(count, code, *args, timeout=None, capture_output=False, **env):
    # JAX reads the device count at initialization, before the test can change it.
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        env=dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            XLA_FLAGS=f"--xla_force_host_platform_device_count={count}",
            **env,
        ),
        timeout=timeout,
        capture_output=capture_output,
        text=True,
        check=True,
    )
