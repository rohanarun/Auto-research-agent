"""Remaining-token and subscription quota detection for provider CLIs.

Mirrors ResearchCore's ProviderUsage.swift: inspects local CLI session telemetry
(Codex rollout logs, Claude session JSONL) and live CLI stream rate-limit events
without ever reading or copying provider credentials or auth files.
"""
from __future__ import annotations

import datetime
import json
import os
import time
from pathlib import Path

PROVIDERS = ("codex", "claude", "opencode", "antigravity")


def format_token_count(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def format_duration(seconds: float) -> str:
    total_minutes = int(seconds // 60)
    if total_minutes < 1:
        return "<1m"
    days = total_minutes // 1440
    hours = (total_minutes % 1440) // 60
    mins = total_minutes % 60
    if days > 0:
        return f"{days}d {hours}h" if hours > 0 else f"{days}d"
    if hours > 0:
        return f"{hours}h {mins}m" if mins > 0 else f"{hours}h"
    return f"{mins}m"


def window_label(minutes: int | None, fallback_key: str) -> str:
    if minutes and minutes > 0:
        if minutes == 300:
            return "5-hour window"
        if minutes == 10080:
            return "Weekly limit"
        if 40000 <= minutes <= 46080:
            return "Monthly limit"
        if minutes % 1440 == 0:
            days = minutes // 1440
            return "Daily limit" if days == 1 else f"{days}-day limit"
        if minutes % 60 == 0:
            return f"{minutes // 60}-hour window"
        return f"{minutes}-min window"
    mapping = {
        "five_hour": "5-hour window",
        "5h": "5-hour window",
        "seven_day": "Weekly limit",
        "7d": "Weekly limit",
        "weekly": "Weekly limit",
        "monthly": "Monthly limit",
        "thirty_day": "Monthly limit",
        "primary": "Primary window",
        "secondary": "Secondary window",
    }
    return mapping.get(fallback_key.lower(), fallback_key.replace("_", " ").title())


def _inferred_window_minutes(key: str) -> int | None:
    return {
        "five_hour": 300,
        "5h": 300,
        "seven_day": 10080,
        "seven_day_opus": 10080,
        "seven_day_sonnet": 10080,
        "7d": 10080,
        "weekly": 10080,
        "daily": 1440,
        "one_day": 1440,
        "monthly": 43200,
        "thirty_day": 43200,
    }.get(key.lower())


def _parse_epoch_or_iso(raw) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val / 1000.0 if val > 1_000_000_000_000 else val
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        try:
            val = float(text)
            return val / 1000.0 if val > 1_000_000_000_000 else val
        except ValueError:
            pass
        try:
            dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _float_val(raw) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _int_val(raw) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _enrich_window(window: dict, now_ts: float) -> dict:
    resets_at = window.get("resetsAt")
    is_reset = resets_at is not None and resets_at <= now_ts
    raw_used = max(0.0, min(100.0, float(window.get("usedPercent") or 0.0)))
    effective_used = 0.0 if is_reset else raw_used
    remaining = max(0.0, 100.0 - effective_used)
    remaining_seconds = max(0.0, resets_at - now_ts) if resets_at is not None else None
    minutes = window.get("windowMinutes")

    expiring = False
    if remaining_seconds is not None and remaining_seconds > 0 and remaining >= 20.0:
        if minutes and minutes > 0:
            total_seconds = float(minutes) * 60.0
            time_left_pct = (remaining_seconds / total_seconds) * 100.0
            near_end_threshold = 24 * 3600 if minutes >= 24 * 60 else 3600
            near_end = remaining_seconds <= near_end_threshold or time_left_pct <= 25.0
            expiring = near_end and (remaining - time_left_pct) >= 15.0
        else:
            expiring = remaining_seconds <= 24 * 3600

    formatted_reset = None
    if resets_at is not None:
        formatted_reset = "reset" if is_reset else f"resets in {format_duration(remaining_seconds)}"

    return {
        **window,
        "effectiveUsedPercent": round(effective_used, 1),
        "remainingPercent": round(remaining, 1),
        "isReset": is_reset,
        "isExpiringWithUnusedQuota": expiring,
        "formattedReset": formatted_reset,
    }


def decorate_snapshot(snapshot: dict, now_ts: float | None = None) -> dict:
    """Attach computed remaining %, reset countdowns, and expiring-quota hints."""
    now_ts = time.time() if now_ts is None else now_ts
    windows = [_enrich_window(w, now_ts) for w in (snapshot.get("windows") or [])]

    expiring_windows = [w for w in windows if w["isExpiringWithUnusedQuota"]]
    expiring = max(expiring_windows, key=lambda w: w.get("windowMinutes") or 0) if expiring_windows else None

    if expiring:
        primary = expiring
    else:
        active = [w for w in windows if not w["isReset"]]
        pool = active or windows
        primary = max(pool, key=lambda w: w.get("windowMinutes") or 0) if pool else None

    expiring_message = None
    if expiring and expiring.get("formattedReset"):
        pct = int(round(expiring["remainingPercent"]))
        expiring_message = f"{pct}% of {expiring['label'].lower()} unused · {expiring['formattedReset']}"

    if primary:
        pct = int(round(primary["remainingPercent"]))
        if primary["isReset"]:
            summary = f"{pct}% left · window reset"
        elif primary.get("formattedReset"):
            summary = f"{pct}% left · {primary['formattedReset']}"
        else:
            summary = f"{pct}% left"
    elif snapshot.get("hasUnlimitedCredits"):
        summary = "Unlimited credits"
    elif snapshot.get("creditsBalance"):
        summary = f"Credits: {snapshot['creditsBalance']}"
    elif (snapshot.get("recentTokens7d") or 0) > 0:
        parts = [f"{format_token_count(snapshot['recentTokens7d'])} tokens (7d)"]
        if (snapshot.get("recentTokens5h") or 0) > 0:
            parts.insert(0, f"{format_token_count(snapshot['recentTokens5h'])} (5h)")
        summary = " · ".join(parts)
    else:
        summary = "No local quota data yet"

    return {
        **snapshot,
        "windows": windows,
        "expiringMessage": expiring_message,
        "summary": summary,
    }


def parse_codex_rate_limits(rate_limits: dict, observed_at: float, source: str) -> dict | None:
    if not isinstance(rate_limits, dict):
        return None
    windows = []
    for key in ("primary", "secondary"):
        raw = rate_limits.get(key)
        if not isinstance(raw, dict):
            continue
        used = _float_val(raw.get("used_percent"))
        if used is None:
            continue
        minutes = _int_val(raw.get("window_minutes"))
        resets_at = _parse_epoch_or_iso(raw.get("resets_at"))
        windows.append({
            "id": key,
            "label": window_label(minutes, key),
            "usedPercent": max(0.0, min(100.0, used)),
            "windowMinutes": minutes,
            "resetsAt": resets_at,
        })
    credits = rate_limits.get("credits") if isinstance(rate_limits.get("credits"), dict) else {}
    unlimited = bool(credits.get("unlimited"))
    raw_balance = credits.get("balance")
    balance = None
    if isinstance(raw_balance, str) and raw_balance.strip():
        balance = raw_balance.strip()
    elif isinstance(raw_balance, (int, float)) and not isinstance(raw_balance, bool):
        balance = f"{float(raw_balance):.2f}"
    raw_plan = str(rate_limits.get("plan_type") or "").strip()
    plan_type = raw_plan[:1].upper() + raw_plan[1:] if raw_plan else None
    if not windows and not unlimited and balance is None:
        return None
    return {
        "provider": "codex",
        "planType": plan_type,
        "windows": windows,
        "creditsBalance": balance,
        "hasUnlimitedCredits": unlimited,
        "recentTokens5h": None,
        "recentTokens7d": None,
        "recentCost7dUSD": None,
        "lastObservedAt": observed_at,
        "source": source,
    }


def parse_claude_rate_limit_event(obj: dict, observed_at: float, source: str) -> dict | None:
    if not isinstance(obj, dict):
        return None
    info = obj.get("rate_limit_info") if isinstance(obj.get("rate_limit_info"), dict) else obj
    raw_type = str(info.get("rateLimitType") or info.get("rate_limit_type") or "window")
    status = str(info.get("status") or "")
    used = None
    util = _float_val(info.get("utilization"))
    if util is not None:
        used = util * 100.0 if util <= 1.0 else util
    else:
        pct = _float_val(info.get("used_percent"))
        if pct is None:
            pct = _float_val(info.get("usedPercent"))
        if pct is not None:
            used = pct
        elif status in ("rejected", "rate_limited"):
            used = 100.0
    if used is None:
        return None
    resets_at = _parse_epoch_or_iso(info.get("resetsAt") or info.get("resets_at"))
    minutes = _inferred_window_minutes(raw_type)
    return {
        "provider": "claude",
        "planType": None,
        "windows": [{
            "id": raw_type,
            "label": window_label(minutes, raw_type),
            "usedPercent": max(0.0, min(100.0, used)),
            "windowMinutes": minutes,
            "resetsAt": resets_at,
        }],
        "creditsBalance": None,
        "hasUnlimitedCredits": False,
        "recentTokens5h": None,
        "recentTokens7d": None,
        "recentCost7dUSD": None,
        "lastObservedAt": observed_at,
        "source": source,
    }


def _recent_jsonl_files(root: Path, limit: int, modified_after: float | None = None) -> list[Path]:
    if not root.is_dir():
        return []
    candidates: list[tuple[float, Path]] = []
    for path in root.rglob("*.jsonl"):
        try:
            st = path.stat()
        except OSError:
            continue
        if modified_after is not None and st.st_mtime < modified_after:
            continue
        candidates.append((st.st_mtime, path))
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return [path for _, path in candidates[:limit]]


def _read_tail_text(path: Path, max_bytes: int = 512 * 1024) -> str:
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
        return fh.read().decode("utf-8", errors="ignore")


def detect_codex(codex_home: Path | None = None, now_ts: float | None = None, max_files: int = 24) -> dict | None:
    now_ts = time.time() if now_ts is None else now_ts
    home = codex_home or Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    sessions_dir = home / "sessions"
    files = _recent_jsonl_files(sessions_dir, max_files)
    best_snapshot = None
    best_ts = -1.0
    cutoff_5h = now_ts - 5 * 3600
    cutoff_7d = now_ts - 7 * 24 * 3600
    tokens_5h = 0
    tokens_7d = 0

    for file in files:
        try:
            mtime = file.stat().st_mtime
            text = _read_tail_text(file)
        except OSError:
            continue
        file_rate_limit = None
        file_max_tokens = 0
        file_last_ts = None
        for line in text.splitlines():
            if "token_count" not in line and "rate_limits" not in line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            ts = _parse_epoch_or_iso(obj.get("timestamp")) or mtime
            payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj
            if payload.get("type") != "token_count" and "rate_limits" not in payload:
                continue
            info = payload.get("info")
            if isinstance(info, dict):
                total_usage = info.get("total_token_usage")
                if isinstance(total_usage, dict):
                    total = _int_val(total_usage.get("total_tokens"))
                    if total and total > file_max_tokens:
                        file_max_tokens = total
                    file_last_ts = ts
            rl = payload.get("rate_limits")
            if isinstance(rl, dict):
                file_rate_limit = (rl, ts)
        if file_max_tokens > 0 and file_last_ts is not None:
            if file_last_ts >= cutoff_7d:
                tokens_7d += file_max_tokens
            if file_last_ts >= cutoff_5h:
                tokens_5h += file_max_tokens
        if file_rate_limit is not None:
            rl, ts = file_rate_limit
            if ts > best_ts:
                parsed = parse_codex_rate_limits(rl, ts, "Codex local sessions")
                if parsed is not None:
                    best_ts = ts
                    best_snapshot = parsed

    if best_snapshot is not None:
        if tokens_5h > 0:
            best_snapshot["recentTokens5h"] = tokens_5h
        if tokens_7d > 0:
            best_snapshot["recentTokens7d"] = tokens_7d
        return best_snapshot
    if tokens_7d > 0:
        return {
            "provider": "codex",
            "planType": None,
            "windows": [],
            "creditsBalance": None,
            "hasUnlimitedCredits": False,
            "recentTokens5h": tokens_5h if tokens_5h > 0 else None,
            "recentTokens7d": tokens_7d,
            "recentCost7dUSD": None,
            "lastObservedAt": now_ts,
            "source": "Codex local sessions",
        }
    return None


def detect_claude(claude_home: Path | None = None, now_ts: float | None = None, max_files: int = 40) -> dict | None:
    now_ts = time.time() if now_ts is None else now_ts
    home = claude_home or Path(os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude"))
    projects_dir = home / "projects"
    cutoff_5h = now_ts - 5 * 3600
    cutoff_7d = now_ts - 7 * 24 * 3600
    files = _recent_jsonl_files(projects_dir, max_files, modified_after=cutoff_7d)
    windows_by_id: dict[str, tuple[dict, float]] = {}
    latest_rl_ts: float | None = None
    tokens_5h = 0
    tokens_7d = 0
    cost_7d = 0.0
    latest_usage_ts: float | None = None

    for file in files:
        try:
            mtime = file.stat().st_mtime
            text = _read_tail_text(file, max_bytes=2 * 1024 * 1024)
        except OSError:
            continue
        session_max_cost = 0.0
        session_recent = False
        for line in text.splitlines():
            is_rl = "rate_limit_event" in line or "rate_limit_info" in line
            is_usage = '"usage"' in line
            is_cost = '"cost-state"' in line
            if not (is_rl or is_usage or is_cost):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            ts = _parse_epoch_or_iso(obj.get("timestamp")) or mtime
            if is_rl:
                snap = parse_claude_rate_limit_event(obj, ts, "Claude local sessions")
                if snap:
                    for w in snap["windows"]:
                        existing = windows_by_id.get(w["id"])
                        if existing is None or ts >= existing[1]:
                            windows_by_id[w["id"]] = (w, ts)
                    if latest_rl_ts is None or ts > latest_rl_ts:
                        latest_rl_ts = ts
            if is_cost and obj.get("type") == "cost-state":
                usd = _float_val(obj.get("totalCostUSD"))
                if usd and usd > session_max_cost:
                    session_max_cost = usd
            if is_usage and obj.get("type") == "assistant":
                msg = obj.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
                    u = msg["usage"]
                    count = ((_int_val(u.get("input_tokens")) or 0)
                             + (_int_val(u.get("output_tokens")) or 0)
                             + (_int_val(u.get("cache_creation_input_tokens")) or 0)
                             + (_int_val(u.get("cache_read_input_tokens")) or 0))
                    if count > 0 and ts >= cutoff_7d:
                        tokens_7d += count
                        session_recent = True
                        if ts >= cutoff_5h:
                            tokens_5h += count
                        if latest_usage_ts is None or ts > latest_usage_ts:
                            latest_usage_ts = ts
        if session_recent:
            cost_7d += session_max_cost

    windows = sorted((w for w, _ in windows_by_id.values()), key=lambda w: w.get("windowMinutes") or 0)
    if not windows and tokens_7d == 0:
        return None
    return {
        "provider": "claude",
        "planType": None,
        "windows": windows,
        "creditsBalance": None,
        "hasUnlimitedCredits": False,
        "recentTokens5h": tokens_5h if tokens_5h > 0 else None,
        "recentTokens7d": tokens_7d if tokens_7d > 0 else None,
        "recentCost7dUSD": round(cost_7d, 4) if cost_7d > 0 else None,
        "lastObservedAt": latest_rl_ts or latest_usage_ts,
        "source": "Claude local sessions",
    }


def merge_snapshots(primary: dict | None, fallback: dict | None) -> dict | None:
    if primary is None:
        return fallback
    if fallback is None:
        return primary
    p_ts = primary.get("lastObservedAt") or -1.0
    f_ts = fallback.get("lastObservedAt") or -1.0
    use_fallback_windows = bool(fallback.get("windows")) and (not primary.get("windows") or f_ts > p_ts)
    return {
        "provider": primary["provider"],
        "planType": (fallback.get("planType") or primary.get("planType")) if use_fallback_windows
                    else (primary.get("planType") or fallback.get("planType")),
        "windows": fallback["windows"] if use_fallback_windows else primary["windows"],
        "creditsBalance": (fallback.get("creditsBalance") or primary.get("creditsBalance")) if use_fallback_windows
                          else (primary.get("creditsBalance") or fallback.get("creditsBalance")),
        "hasUnlimitedCredits": bool(primary.get("hasUnlimitedCredits") or fallback.get("hasUnlimitedCredits")),
        "recentTokens5h": primary.get("recentTokens5h") or fallback.get("recentTokens5h"),
        "recentTokens7d": primary.get("recentTokens7d") or fallback.get("recentTokens7d"),
        "recentCost7dUSD": primary.get("recentCost7dUSD") or fallback.get("recentCost7dUSD"),
        "lastObservedAt": max(p_ts, f_ts) if max(p_ts, f_ts) >= 0 else None,
        "source": fallback.get("source") if use_fallback_windows else primary.get("source"),
    }


def detect_all(codex_home: Path | None = None, claude_home: Path | None = None,
               cached: dict[str, dict] | None = None, now_ts: float | None = None) -> dict[str, dict]:
    now_ts = time.time() if now_ts is None else now_ts
    cached = cached or {}
    out: dict[str, dict] = {}
    for provider in PROVIDERS:
        if provider == "codex":
            local = detect_codex(codex_home=codex_home, now_ts=now_ts)
        elif provider == "claude":
            local = detect_claude(claude_home=claude_home, now_ts=now_ts)
        else:
            local = None
        merged = merge_snapshots(local, cached.get(provider))
        if merged is None:
            merged = {
                "provider": provider,
                "planType": None,
                "windows": [],
                "creditsBalance": None,
                "hasUnlimitedCredits": False,
                "recentTokens5h": None,
                "recentTokens7d": None,
                "recentCost7dUSD": None,
                "lastObservedAt": None,
                "source": ("Run a session to populate local quota telemetry"
                           if provider in ("codex", "claude")
                           else "CLI does not expose remaining subscription quota"),
            }
        out[provider] = decorate_snapshot(merged, now_ts=now_ts)
    return out
