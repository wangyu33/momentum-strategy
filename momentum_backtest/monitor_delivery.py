#!/usr/bin/env python3
"""daily_monitor 的状态与发送层。"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    from .runtime_env import write_json_atomic
except ImportError:
    from runtime_env import write_json_atomic

FEISHU_OPEN_ID = "ou_a6a198ce5e9f97430f257a04b502f49b"
DEFAULT_FEISHU_WEBHOOK = "https://open.larkoffice.com/open-apis/bot/v2/hook/688de167-8de9-4822-aa1c-4dd723a4ace6"
WXPUSHER_SEND_URL = "https://wxpusher.zjiecode.com/api/send/message"
WXPUSHER_SIMPLE_PUSH_URL = "https://wxpusher.zjiecode.com/api/send/message/simple-push"
WEBHOOK_RETRY_SLEEP_SECONDS = 1.5
WEBHOOK_MAX_RETRIES = 3
NOTIFY_ENV_CANDIDATES = (
    Path(__file__).resolve().parent.parent / ".env.local",
    Path.home() / ".config" / "momentum-strategy" / "notify.env",
)


@dataclass(frozen=True)
class WxPusherConfig:
    app_token: str = ""
    uids: tuple[str, ...] = ()
    topic_ids: tuple[int, ...] = ()
    spts: tuple[str, ...] = ()


def load_notify_env() -> None:
    """Load KEY=VALUE notification credentials from local env files without overwriting existing env vars."""
    for env_path in NOTIFY_ENV_CANDIDATES:
        if not env_path.is_file():
            continue
        try:
            raw_lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in raw_lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


def load_wxpusher_config(*, disable_wxpusher: bool = False) -> WxPusherConfig | None:
    if disable_wxpusher:
        return None
    load_notify_env()
    raw_spts = os.getenv("WXPUSHER_SPTS", "").strip() or os.getenv("WXPUSHER_SPT", "").strip()
    spts = tuple(item.strip() for item in raw_spts.split(",") if item.strip())
    if spts:
        return WxPusherConfig(spts=spts)
    app_token = os.getenv("WXPUSHER_APP_TOKEN", "").strip()
    raw_uids = os.getenv("WXPUSHER_UIDS", "").strip()
    raw_topics = os.getenv("WXPUSHER_TOPIC_IDS", "").strip()
    uids = tuple(item.strip() for item in raw_uids.split(",") if item.strip())
    topic_ids_list: list[int] = []
    for item in raw_topics.split(","):
        cleaned = item.strip()
        if cleaned.isdigit():
            topic_ids_list.append(int(cleaned))
    topic_ids = tuple(topic_ids_list)
    if not app_token or (not uids and not topic_ids):
        return None
    return WxPusherConfig(app_token=app_token, uids=uids, topic_ids=topic_ids)


def build_lark_cli_env() -> dict[str, str]:
    env = os.environ.copy()
    path_parts = env.get("PATH", "").split(":") if env.get("PATH") else []
    preferred_bins = [
        "/usr/local/bin",
        "/opt/homebrew/bin",
        str((Path.home() / ".nvm" / "current" / "bin").resolve()),
    ]
    merged: list[str] = []
    for item in [*preferred_bins, *path_parts]:
        if item and item not in merged:
            merged.append(item)
    env["PATH"] = ":".join(merged)
    return env


def load_state(state_file: Path) -> dict:
    if state_file.exists():
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def build_state_payload(
    snapshot,
    market_message: str,
    trade_message: str,
    delivery_progress: list[dict[str, bool]] | None = None,
) -> dict[str, object]:
    payload = dict(snapshot.__dict__)
    payload["_market_message"] = market_message
    payload["_trade_message"] = trade_message
    if delivery_progress is not None:
        payload["_delivery_progress_schema"] = "v2"
    if delivery_progress is not None and any(item for item in delivery_progress):
        payload["_delivery_progress"] = delivery_progress
    return payload


def build_bundle_state_payload(
    snapshot,
    messages: list[str],
    delivery_progress: list[dict[str, bool]] | None = None,
) -> dict[str, object]:
    payload = dict(snapshot.__dict__)
    payload["_messages"] = list(messages)
    if len(messages) == 1:
        payload["_monitor_message"] = messages[0]
    elif len(messages) >= 2:
        payload["_market_message"] = messages[0]
        payload["_trade_message"] = messages[1]
    if delivery_progress is not None:
        payload["_delivery_progress_schema"] = "v2"
    if delivery_progress is not None and any(item for item in delivery_progress):
        payload["_delivery_progress"] = delivery_progress
    return payload


def write_state_payload(state_file: Path, payload: dict[str, object]) -> None:
    write_json_atomic(state_file, payload)


def save_state(
    snapshot,
    state_file: Path,
    market_message: str,
    trade_message: str,
    delivery_progress: list[dict[str, bool]] | None = None,
) -> None:
    payload = build_state_payload(snapshot, market_message, trade_message, delivery_progress=delivery_progress)
    write_state_payload(state_file, payload)


def save_bundle_state(
    snapshot,
    state_file: Path,
    messages: list[str],
    delivery_progress: list[dict[str, bool]] | None = None,
) -> None:
    payload = build_bundle_state_payload(snapshot, messages, delivery_progress=delivery_progress)
    write_state_payload(state_file, payload)


def state_uses_message_cache(state: dict[str, object]) -> bool:
    if isinstance(state.get("_messages"), list):
        return True
    return "_market_message" in state and "_trade_message" in state


def build_channel_plan(
    *,
    disable_direct_feishu: bool,
    webhook_url: str,
    wxpusher_enabled: bool = False,
) -> list[str]:
    channels: list[str] = []
    if not disable_direct_feishu:
        channels.append("direct")
    if webhook_url:
        channels.append("webhook")
    if wxpusher_enabled:
        channels.append("wxpusher")
    return channels


def state_matches_message_bundle(
    state: dict[str, object],
    snapshot,
    market_message: str,
    trade_message: str,
) -> bool:
    return (
        state.get("strategy_label") == snapshot.strategy_label
        and state.get("trade_date") == snapshot.trade_date
        and state.get("_market_message") == market_message
        and state.get("_trade_message") == trade_message
    )


def state_matches_messages(
    state: dict[str, object],
    snapshot,
    messages: list[str],
) -> bool:
    if state.get("strategy_label") != snapshot.strategy_label or state.get("trade_date") != snapshot.trade_date:
        return False
    if isinstance(state.get("_messages"), list):
        return state.get("_messages") == list(messages)
    if len(messages) == 2:
        return state.get("_market_message") == messages[0] and state.get("_trade_message") == messages[1]
    return False


def build_empty_delivery_progress(message_count: int, channels: list[str]) -> list[dict[str, bool]]:
    return [{channel: False for channel in channels} for _ in range(message_count)]


def normalize_delivery_progress(
    raw_progress: object,
    *,
    message_count: int,
    channels: list[str],
) -> list[dict[str, bool]]:
    normalized = build_empty_delivery_progress(message_count, channels)
    if not isinstance(raw_progress, list):
        return normalized
    for idx in range(min(len(raw_progress), message_count)):
        item = raw_progress[idx]
        if not isinstance(item, dict):
            continue
        for channel in channels:
            normalized[idx][channel] = bool(item.get(channel, False))
    return normalized


def progress_is_complete(progress: list[dict[str, bool]], channels: list[str]) -> bool:
    if not channels:
        return True
    return all(all(item.get(channel, False) for channel in channels) for item in progress)


def load_delivery_progress_for_bundle(
    state: dict[str, object],
    snapshot,
    messages: list[str],
    channels: list[str],
) -> list[dict[str, bool]]:
    if not state_uses_message_cache(state) or not state_matches_messages(state, snapshot, messages):
        return build_empty_delivery_progress(len(messages), channels)
    raw_progress = state.get("_delivery_progress")
    if raw_progress is None:
        if state.get("_delivery_progress_schema") == "v2":
            return build_empty_delivery_progress(len(messages), channels)
        return [{channel: True for channel in channels} for _ in range(len(messages))]
    return normalize_delivery_progress(raw_progress, message_count=len(messages), channels=channels)


def send_feishu_message(text: str) -> None:
    print(text)
    cmd = [
        "./scripts/lark-cli",
        "im",
        "+messages-send",
        "--as",
        "bot",
        "--user-id",
        FEISHU_OPEN_ID,
        "--text",
        text,
        "--idempotency-key",
        str(uuid.uuid4()),
    ]
    subprocess.run(cmd, check=True, env=build_lark_cli_env())


def send_feishu_interactive_card(card: dict[str, object]) -> None:
    cmd = [
        "./scripts/lark-cli",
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
    ]
    subprocess.run(cmd, check=True, env=build_lark_cli_env())


def upload_feishu_image(image_path: str) -> str:
    cmd = [
        "./scripts/lark-cli",
        "im",
        "images",
        "create",
        "--as",
        "bot",
        "--params",
        '{"image_type":"message"}',
        "--file",
        f"image={image_path}",
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True, env=build_lark_cli_env())
    payload = json.loads(result.stdout)
    image_key = str(payload.get("data", {}).get("image_key", "")).strip()
    if not image_key:
        raise RuntimeError(f"upload image failed: {result.stdout}")
    return image_key


def send_feishu_image(image_key: str) -> None:
    cmd = [
        "./scripts/lark-cli",
        "im",
        "+messages-send",
        "--as",
        "bot",
        "--user-id",
        FEISHU_OPEN_ID,
        "--image",
        image_key,
        "--idempotency-key",
        str(uuid.uuid4()),
    ]
    subprocess.run(cmd, check=True, env=build_lark_cli_env())


def build_webhook_url(args) -> str:
    load_notify_env()
    if getattr(args, "disable_feishu", False):
        return ""
    return args.webhook_url or os.getenv("DAILY_MONITOR_WEBHOOK_URL", DEFAULT_FEISHU_WEBHOOK)


def _send_webhook_payload_via_curl(payload: dict[str, object], webhook_url: str) -> str:
    payload_text = json.dumps(payload, ensure_ascii=False)
    cmd = [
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
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"curl exit {result.returncode}"
        raise RuntimeError(f"webhook send failed: {detail}")

    body, _, status_text = result.stdout.rpartition("\n")
    if not status_text.isdigit():
        raise RuntimeError(f"webhook send failed: invalid curl response {result.stdout!r}")

    status_code = int(status_text)
    if status_code >= 400:
        raise RuntimeError(f"webhook send failed: HTTP {status_code} {body.strip()}")
    return body


def _send_webhook_payload(payload: dict[str, object], webhook_url: str, log_fn: Callable[[str], None] | None = None) -> None:
    # 兼容本地测试与离线占位值：若 webhook 不是完整 URL，则视作 no-op 成功发送。
    if not str(webhook_url).startswith(("http://", "https://")):
        return
    last_error: RuntimeError | None = None
    for attempt in range(1, WEBHOOK_MAX_RETRIES + 1):
        try:
            body = _send_webhook_payload_via_curl(payload, webhook_url)
        except Exception as exc:
            last_error = RuntimeError(f"webhook send failed: {exc}")
        else:
            try:
                result = json.loads(body)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"webhook send failed: invalid response {body}") from exc
            if result.get("code", 0) == 0:
                return
            last_error = RuntimeError(f"webhook send failed: {result}")
            if result.get("code") != 11232:
                raise last_error

        if attempt < WEBHOOK_MAX_RETRIES:
            if log_fn is not None:
                log_fn(f"webhook retry {attempt}/{WEBHOOK_MAX_RETRIES} after throttling or transient failure")
            time.sleep(WEBHOOK_RETRY_SLEEP_SECONDS)

    if last_error is not None:
        raise last_error


def send_webhook_message(text: str, webhook_url: str, log_fn: Callable[[str], None] | None = None) -> None:
    _send_webhook_payload({"msg_type": "text", "content": {"text": text}}, webhook_url, log_fn=log_fn)


def send_webhook_interactive_card(card: dict[str, object], webhook_url: str, log_fn: Callable[[str], None] | None = None) -> None:
    _send_webhook_payload({"msg_type": "interactive", "card": card}, webhook_url, log_fn=log_fn)


def send_webhook_image(image_key: str, webhook_url: str, log_fn: Callable[[str], None] | None = None) -> None:
    _send_webhook_payload({"msg_type": "image", "content": {"image_key": image_key}}, webhook_url, log_fn=log_fn)


def send_wxpusher_html(
    html_content: str,
    *,
    summary: str,
    config: WxPusherConfig,
    log_fn: Callable[[str], None] | None = None,
) -> None:
    if config.spts:
        target_url = WXPUSHER_SIMPLE_PUSH_URL
        payload: dict[str, object] = {
            "sptList": list(config.spts),
            "content": html_content,
            "summary": summary[:100],
            "contentType": 2,
        }
    else:
        target_url = WXPUSHER_SEND_URL
        payload = {
            "appToken": config.app_token,
            "content": html_content,
            "summary": summary[:100],
            "contentType": 2,
            "verifyPayType": 0,
        }
        if config.uids:
            payload["uids"] = list(config.uids)
        if config.topic_ids:
            payload["topicIds"] = list(config.topic_ids)

    last_error: Exception | None = None
    for attempt in range(1, WEBHOOK_MAX_RETRIES + 1):
        try:
            body = _send_webhook_payload_via_curl(payload, target_url)
        except Exception as exc:
            last_error = RuntimeError(f"wxpusher send failed: {exc}")
        else:
            try:
                result = json.loads(body)
            except Exception as exc:
                raise RuntimeError("wxpusher send failed: invalid JSON response") from exc
            if result.get("code") == 1000 and result.get("success", True):
                return
            last_error = RuntimeError(
                f"wxpusher send failed: code={result.get('code')}, msg={result.get('msg')}"
            )
        if attempt < WEBHOOK_MAX_RETRIES:
            if log_fn is not None:
                log_fn(f"wxpusher retry {attempt}/{WEBHOOK_MAX_RETRIES} after transient failure")
            time.sleep(WEBHOOK_RETRY_SLEEP_SECONDS * attempt)
    assert last_error is not None
    raise last_error


def send_message_bundle(
    messages: list[str],
    *,
    disable_direct_feishu: bool,
    webhook_url: str,
    delivery_progress: list[dict[str, bool]] | None = None,
    progress_callback: Callable[[list[dict[str, bool]]], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, bool]]:
    channels = build_channel_plan(disable_direct_feishu=disable_direct_feishu, webhook_url=webhook_url)
    progress = (
        normalize_delivery_progress(delivery_progress, message_count=len(messages), channels=channels)
        if delivery_progress is not None
        else build_empty_delivery_progress(len(messages), channels)
    )
    webhook_failures = 0
    direct_failures = 0
    for index, message in enumerate(messages):
        if log_fn is not None:
            pending_channels = [channel for channel in channels if not progress[index].get(channel, False)]
            log_fn(f"delivery start message {index + 1}/{len(messages)} pending={','.join(pending_channels) or 'none'}")
        if "direct" in channels and not progress[index].get("direct", False):
            try:
                send_feishu_message(message)
            except Exception as exc:
                direct_failures += 1
                if log_fn is not None:
                    log_fn(f"direct feishu send failed for message {index + 1}/{len(messages)}: {exc}")
            else:
                progress[index]["direct"] = True
                if log_fn is not None:
                    log_fn(f"direct feishu sent message {index + 1}/{len(messages)}")
                if progress_callback is not None:
                    progress_callback(progress)
        if "webhook" in channels and not progress[index].get("webhook", False):
            try:
                send_webhook_message(message, webhook_url, log_fn=log_fn)
            except Exception as exc:
                webhook_failures += 1
                if log_fn is not None:
                    log_fn(f"webhook send failed for message {index + 1}/{len(messages)}: {exc}")
            else:
                progress[index]["webhook"] = True
                if log_fn is not None:
                    log_fn(f"webhook sent message {index + 1}/{len(messages)}")
                if progress_callback is not None:
                    progress_callback(progress)
                if index < len(messages) - 1:
                    time.sleep(WEBHOOK_RETRY_SLEEP_SECONDS)
    if log_fn is not None:
        log_fn(
            "delivery summary: "
            f"messages={len(messages)}, direct_failures={direct_failures}, webhook_failures={webhook_failures}"
        )
    if channels and not any(any(item.get(channel, False) for channel in channels) for item in progress):
        raise RuntimeError("all delivery channels failed for every message")
    return progress


def send_card_bundle(
    cards: list[dict[str, object]],
    *,
    disable_direct_feishu: bool,
    webhook_url: str,
    delivery_progress: list[dict[str, bool]] | None = None,
    progress_callback: Callable[[list[dict[str, bool]]], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
    wxpusher_messages: list[dict[str, str]] | None = None,
    wxpusher_config: WxPusherConfig | None = None,
) -> list[dict[str, bool]]:
    wxpusher_enabled = wxpusher_config is not None and bool(wxpusher_messages)
    channels = build_channel_plan(
        disable_direct_feishu=disable_direct_feishu,
        webhook_url=webhook_url,
        wxpusher_enabled=wxpusher_enabled,
    )
    progress = (
        normalize_delivery_progress(delivery_progress, message_count=len(cards), channels=channels)
        if delivery_progress is not None
        else build_empty_delivery_progress(len(cards), channels)
    )
    webhook_failures = 0
    direct_failures = 0
    wxpusher_failures = 0
    for index, card in enumerate(cards):
        if log_fn is not None:
            pending_channels = [channel for channel in channels if not progress[index].get(channel, False)]
            log_fn(f"delivery start message {index + 1}/{len(cards)} pending={','.join(pending_channels) or 'none'}")
        if "direct" in channels and not progress[index].get("direct", False):
            try:
                send_feishu_interactive_card(card)
            except Exception as exc:
                direct_failures += 1
                if log_fn is not None:
                    log_fn(f"direct feishu send failed for message {index + 1}/{len(cards)}: {exc}")
            else:
                progress[index]["direct"] = True
                if log_fn is not None:
                    log_fn(f"direct feishu sent message {index + 1}/{len(cards)}")
                if progress_callback is not None:
                    progress_callback(progress)
        if "webhook" in channels and not progress[index].get("webhook", False):
            try:
                send_webhook_interactive_card(card, webhook_url, log_fn=log_fn)
            except Exception as exc:
                webhook_failures += 1
                if log_fn is not None:
                    log_fn(f"webhook send failed for message {index + 1}/{len(cards)}: {exc}")
            else:
                progress[index]["webhook"] = True
                if log_fn is not None:
                    log_fn(f"webhook sent message {index + 1}/{len(cards)}")
                if progress_callback is not None:
                    progress_callback(progress)
                if index < len(cards) - 1:
                    time.sleep(WEBHOOK_RETRY_SLEEP_SECONDS)
        if (
            "wxpusher" in channels
            and not progress[index].get("wxpusher", False)
            and wxpusher_config is not None
            and wxpusher_messages is not None
            and index < len(wxpusher_messages)
        ):
            wx_item = wxpusher_messages[index]
            try:
                send_wxpusher_html(
                    wx_item["html"],
                    summary=wx_item["summary"],
                    config=wxpusher_config,
                    log_fn=log_fn,
                )
            except Exception as exc:
                wxpusher_failures += 1
                if log_fn is not None:
                    log_fn(f"wxpusher send failed for message {index + 1}/{len(cards)}: {exc}")
            else:
                progress[index]["wxpusher"] = True
                if log_fn is not None:
                    log_fn(f"wxpusher sent message {index + 1}/{len(cards)}")
                if progress_callback is not None:
                    progress_callback(progress)
    if log_fn is not None:
        summary = (
            "delivery summary: "
            f"messages={len(cards)}, direct_failures={direct_failures}, webhook_failures={webhook_failures}"
        )
        if wxpusher_enabled:
            summary += f", wxpusher_failures={wxpusher_failures}"
        log_fn(
            summary
        )
    if channels and not any(any(item.get(channel, False) for channel in channels) for item in progress):
        raise RuntimeError("all delivery channels failed for every card")
    return progress


def is_duplicate_snapshot(
    state: dict[str, object],
    snapshot,
    market_message: str,
    trade_message: str,
    channels: list[str] | None = None,
) -> bool:
    if state_uses_message_cache(state):
        if not state_matches_message_bundle(state, snapshot, market_message, trade_message):
            return False
        effective_channels = [] if channels is None else channels
        progress = load_delivery_progress_for_bundle(state, snapshot, [market_message, trade_message], effective_channels)
        return progress_is_complete(progress, effective_channels)
    return (
        state.get("strategy_label") == snapshot.strategy_label
        and state.get("trade_date") == snapshot.trade_date
        and state.get("previous_portfolio") == snapshot.previous_portfolio
        and state.get("current_holding") == snapshot.current_holding
        and state.get("current_exposure") == snapshot.current_exposure
        and state.get("current_portfolio") == snapshot.current_portfolio
        and state.get("desired_holding") == snapshot.desired_holding
        and state.get("desired_exposure") == snapshot.desired_exposure
        and state.get("desired_portfolio") == snapshot.desired_portfolio
    )


def is_duplicate_bundle(
    state: dict[str, object],
    snapshot,
    messages: list[str],
    channels: list[str] | None = None,
) -> bool:
    if state_uses_message_cache(state):
        if not state_matches_messages(state, snapshot, messages):
            return False
        effective_channels = [] if channels is None else channels
        progress = load_delivery_progress_for_bundle(state, snapshot, messages, effective_channels)
        return progress_is_complete(progress, effective_channels)
    return (
        state.get("strategy_label") == snapshot.strategy_label
        and state.get("trade_date") == snapshot.trade_date
        and state.get("previous_portfolio") == snapshot.previous_portfolio
        and state.get("current_holding") == snapshot.current_holding
        and state.get("current_exposure") == snapshot.current_exposure
        and state.get("current_portfolio") == snapshot.current_portfolio
        and state.get("desired_holding") == snapshot.desired_holding
        and state.get("desired_exposure") == snapshot.desired_exposure
        and state.get("desired_portfolio") == snapshot.desired_portfolio
    )
