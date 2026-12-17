"""A 股股票策略独立飞书卡片发送模块（零外部项目耦合）。"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable

FEISHU_OPEN_ID = "ou_a6a198ce5e9f97430f257a04b502f49b"
DEFAULT_FEISHU_WEBHOOK = "https://open.larkoffice.com/open-apis/bot/v2/hook/688de167-8de9-4822-aa1c-4dd723a4ace6"
WEBHOOK_MAX_RETRIES = 3
WEBHOOK_RETRY_SLEEP_SECONDS = 1.5


def resolve_webhook_url(cli_webhook_url: str = "") -> str:
    return (
        cli_webhook_url
        or os.getenv("STOCK_MONITOR_WEBHOOK_URL")
        or os.getenv("DAILY_MONITOR_WEBHOOK_URL")
        or DEFAULT_FEISHU_WEBHOOK
    )


def build_channel_plan(*, disable_direct_feishu: bool, webhook_url: str) -> list[str]:
    channels: list[str] = []
    if not disable_direct_feishu:
        channels.append("direct")
    if webhook_url:
        channels.append("webhook")
    return channels


def normalize_delivery_progress(raw_progress: object, channels: list[str]) -> list[dict[str, bool]]:
    entry = {ch: False for ch in channels}
    if isinstance(raw_progress, list) and raw_progress and isinstance(raw_progress[0], dict):
        for ch in channels:
            entry[ch] = bool(raw_progress[0].get(ch, False))
    return [entry]


def progress_is_complete(progress: list[dict[str, bool]], channels: list[str]) -> bool:
    if not channels:
        return True
    return all(all(item.get(ch, False) for ch in channels) for item in progress)


def _send_direct_card(card: dict[str, object], repo_root: Path) -> None:
    lark_cli = repo_root / "scripts" / "lark-cli"
    env = os.environ.copy()
    path_parts = env.get("PATH", "").split(":") if env.get("PATH") else []
    preferred = ["/usr/local/bin", "/opt/homebrew/bin", str((Path.home() / ".nvm" / "current" / "bin").resolve())]
    env["PATH"] = ":".join(dict.fromkeys([*preferred, *path_parts]))
    subprocess.run(
        [
            str(lark_cli),
            "im",
            "+messages-send",
            "--as",
            "bot",
            "--user-id",
            FEISHU_OPEN_ID,
            "--msg-type",
            "interactive",
            "--content",
            json.dumps(card, ensure_ascii=False),
            "--idempotency-key",
            str(uuid.uuid4()),
        ],
        check=True,
        env=env,
    )


def _send_webhook_card(card: dict[str, object], webhook_url: str, log_fn: Callable[[str], None] | None = None) -> None:
    if not str(webhook_url).startswith(("http://", "https://")):
        return
    payload_text = json.dumps({"msg_type": "interactive", "card": card}, ensure_ascii=False)
    last_err: RuntimeError | None = None
    for attempt in range(1, WEBHOOK_MAX_RETRIES + 1):
        proc = subprocess.run(
            [
                "curl",
                "-sS",
                "-X",
                "POST",
                webhook_url,
                "-H",
                "Content-Type: application/json; charset=utf-8",
                "--data-binary",
                payload_text,
                "--connect-timeout",
                "10",
                "--max-time",
                "30",
                "-w",
                "\n%{http_code}",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"curl exit {proc.returncode}"
            last_err = RuntimeError(f"webhook send failed: {detail}")
        else:
            body, _, status_text = proc.stdout.rpartition("\n")
            if not status_text.isdigit() or int(status_text) >= 400:
                last_err = RuntimeError(f"webhook send failed: HTTP {status_text} {body.strip()}")
            else:
                result = json.loads(body)
                if result.get("code", 0) == 0:
                    return
                last_err = RuntimeError(f"webhook send failed: {result}")
                if result.get("code") != 11232:
                    raise last_err
        if attempt < WEBHOOK_MAX_RETRIES:
            if log_fn is not None:
                log_fn(f"webhook retry {attempt}/{WEBHOOK_MAX_RETRIES} after transient failure")
            time.sleep(WEBHOOK_RETRY_SLEEP_SECONDS)
    if last_err is not None:
        raise last_err


def send_interactive_card(
    card: dict[str, object],
    *,
    disable_direct_feishu: bool,
    webhook_url: str,
    repo_root: Path,
    progress_callback: Callable[[list[dict[str, bool]]], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, bool]]:
    channels = build_channel_plan(disable_direct_feishu=disable_direct_feishu, webhook_url=webhook_url)
    progress = [{ch: False for ch in channels}]
    direct_fail = 0
    webhook_fail = 0
    if "direct" in channels:
        try:
            _send_direct_card(card, repo_root=repo_root)
        except Exception as exc:
            direct_fail += 1
            if log_fn is not None:
                log_fn(f"direct feishu send failed: {exc}")
        else:
            progress[0]["direct"] = True
            if log_fn is not None:
                log_fn("direct feishu sent stock card")
            if progress_callback is not None:
                progress_callback(progress)
    if "webhook" in channels:
        try:
            _send_webhook_card(card, webhook_url, log_fn=log_fn)
        except Exception as exc:
            webhook_fail += 1
            if log_fn is not None:
                log_fn(f"webhook send failed: {exc}")
        else:
            progress[0]["webhook"] = True
            if log_fn is not None:
                log_fn("webhook sent stock card")
            if progress_callback is not None:
                progress_callback(progress)
    if log_fn is not None:
        log_fn(f"delivery summary: direct_failures={direct_fail}, webhook_failures={webhook_fail}")
    if channels and not any(progress[0].values()):
        raise RuntimeError("all delivery channels failed for stock card")
    return progress
