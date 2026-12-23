"""Fail unless a pull request raises the version in pyproject.toml.

Usage: check_version.py BASE_PYPROJECT NEW_PYPROJECT
"""

import re
import sys
import tomllib
from pathlib import Path


def read_version(path: str) -> tuple[int, ...]:
    """Read a project's version.

    :param path: Path to a pyproject.toml file.
    :return: Major, minor and patch numbers.
    """
    version = tomllib.loads(Path(path).read_text())["project"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        sys.exit(f"Version {version!r} should look like 1.2.3.")
    # Compare as numbers: as text, 0.10.0 would sort below 0.9.0.
    return tuple(int(part) for part in version.split("."))


if __name__ == "__main__":
    base, new = (read_version(path) for path in sys.argv[1:3])
    names = [".".join(map(str, version)) for version in (base, new)]
    if new <= base:
        sys.exit(
            f"Version {names[1]} must be higher than {names[0]} on the target branch."
            " Run: uv version --bump patch (or minor, or major)"
        )
    print(f"Version goes from {names[0]} to {names[1]}.")
