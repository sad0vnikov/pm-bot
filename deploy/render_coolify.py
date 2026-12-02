"""Render a self-contained Compose definition with no secrets or Git build context."""

import base64
import gzip
import io
import tarfile
import tomllib
from pathlib import Path
from textwrap import indent, wrap

ROOT = Path(__file__).resolve().parents[1]
VARIABLES = (
    "TELEGRAM_BOT_TOKEN",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "GITHUB_APP_ID",
    "GITHUB_APP_PRIVATE_KEY_BASE64",
    "PROJECT_OPERATOR_ID",
)

DOCKERFILE = """\
FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
RUN install -d -m 0700 -o 10001 -g 10001 /data \\
    && install -o 10001 -g 10001 -m 0600 /dev/null /data/.keep
{requirements}
RUN python -m pip install --no-cache-dir --no-deps -r requirements.txt \\
    && python -m pip check
{source}
USER 10001:10001
CMD ["python", "-m", "pm_bot.main"]
"""


def locked_requirements() -> bytes:
    lock = tomllib.loads((ROOT / "poetry.lock").read_text())
    lines = []
    for package in lock["package"]:
        if "main" not in package["groups"]:
            continue
        spec = f"{package['name']}=={package['version']}"
        markers = package.get("markers")
        marker = markers.get("main") if isinstance(markers, dict) else markers
        lines.append(f"{spec}; {marker}" if marker else spec)
    return ("\n".join(lines) + "\n").encode()


def source_archive() -> bytes:
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w") as archive:
        for path in sorted((ROOT / "src/pm_bot").glob("*.py")):
            contents = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(ROOT).as_posix())
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))
    return gzip.compress(result.getvalue(), mtime=0)


def inline(data: bytes, destination: str) -> str:
    pieces = wrap(base64.b64encode(data).decode("ascii"), width=120)
    inputs = "".join(f" \\\n    '{piece}'" for piece in pieces)
    return f"RUN printf '%s'{inputs} \\\n    | base64 -d {destination}"


def compose() -> str:
    dockerfile = DOCKERFILE.format(
        requirements=inline(locked_requirements(), "> requirements.txt"),
        source=inline(source_archive(), "| tar -xz"),
    )
    dollar = "$"
    variables = "".join(f"      {key}: {dollar}{{{key}:?}}\n" for key in VARIABLES)
    return (
        "services:\n"
        "  pm-bot:\n"
        "    build:\n"
        "      context: .\n"
        "      dockerfile_inline: |-\n"
        f"{indent(dockerfile, '        ')}"
        "    environment:\n"
        f"{variables}"
        f"      BIND_ADMIN_USERNAME: {dollar}{{BIND_ADMIN_USERNAME:-}}\n"
        f"      PM_BOT_UPDATE_INTERVAL_MINUTES: {dollar}{{PM_BOT_UPDATE_INTERVAL_MINUTES:-60}}\n"
        "      PM_BOT_DATABASE: /data/bot.sqlite3\n"
        "    volumes:\n"
        "      - state:/data\n"
        "    init: true\n"
        "    restart: unless-stopped\n"
        "    stop_grace_period: 30s\n"
        "    cap_drop:\n"
        "      - ALL\n"
        "    security_opt:\n"
        "      - no-new-privileges:true\n"
        "volumes:\n"
        "  state:\n"
    )


if __name__ == "__main__":
    print(compose(), end="")
