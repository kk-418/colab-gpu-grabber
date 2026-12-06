"""Desktop and webhook notifications for GPU acquisition events."""

import json
import logging
import subprocess
import sys
import urllib.error
import urllib.request

from colab_grabber.constants import DEFAULT_WEBHOOK_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


def _ring_terminal_bell() -> None:
    """Emit terminal bell as a non-intrusive fallback alert."""
    sys.stdout.write("\a")
    sys.stdout.flush()


def notify_macos(title: str, message: str) -> bool:
    """Send a macOS notification center alert with Glass sound."""
    if sys.platform != "darwin":
        _ring_terminal_bell()
        return False

    script = (
        "on run argv\n"
        "  display notification (item 2 of argv) "
        'with title (item 1 of argv) sound name "Glass"\n'
        "end run"
    )
    try:
        completed = subprocess.run(
            ["osascript", "-e", script, title, message],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if completed.returncode == 0:
            return True
        logger.warning("osascript notification failed: %s", completed.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Failed to trigger macOS notification: %s", exc)

    _ring_terminal_bell()
    return False


def notify_webhook(
    webhook_url: str,
    title: str,
    message: str,
    payload: dict[str, str | int | float],
) -> bool:
    """Post a JSON notification payload to a Slack/Feishu/DingTalk/custom webhook."""
    body: dict[str, object] = {
        "title": title,
        "text": f"[{title}] {message}",
        "msg_type": "text",
        "content": {"text": f"[{title}] {message}"},
        "data": payload,
    }
    raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        webhook_url,
        data=raw_bytes,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request, timeout=DEFAULT_WEBHOOK_TIMEOUT_SECONDS
        ) as resp:
            status_code = int(resp.status)
            return 200 <= status_code < 300
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        logger.warning("Webhook notification failed: %s", exc)
        return False
