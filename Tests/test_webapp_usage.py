import json
import tempfile
import time
import unittest
from pathlib import Path

from webapp import cli_runner, usage


class WebappUsageTests(unittest.TestCase):
    def test_codex_rollout_detects_remaining_and_expiring_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "sessions" / "2026" / "12" / "10"
            sdir.mkdir(parents=True)
            now_ts = 1_800_000_000.0
            reset_2h = int(now_ts + 2 * 3600)
            reset_10h = int(now_ts + 10 * 3600)
            line = json.dumps({
                "timestamp": "2026-12-10T10:00:00Z",
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {"total_token_usage": {"total_tokens": 125000}},
                    "rate_limits": {
                        "plan_type": "plus",
                        "primary": {"used_percent": 25.0, "window_minutes": 300, "resets_at": reset_2h},
                        "secondary": {"used_percent": 30.0, "window_minutes": 10080, "resets_at": reset_10h},
                        "credits": {"has_credits": False, "unlimited": False, "balance": None},
                    },
                },
            })
            (sdir / "rollout-test.jsonl").write_text(line + "\n", encoding="utf-8")
            raw = usage.detect_codex(codex_home=root, now_ts=now_ts)
            self.assertIsNotNone(raw)
            dec = usage.decorate_snapshot(raw, now_ts=now_ts)
            self.assertEqual(dec["planType"], "Plus")
            self.assertEqual(len(dec["windows"]), 2)
            self.assertAlmostEqual(dec["windows"][1]["remainingPercent"], 70.0)
            self.assertTrue(dec["windows"][1]["isExpiringWithUnusedQuota"])
            self.assertEqual(dec["expiringMessage"], "70% of weekly limit unused · resets in 10h")

    def test_claude_local_logs_detect_rate_limit_and_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "projects" / "-Users-test-repo"
            pdir.mkdir(parents=True)
            now_ts = time.time()
            reset_12h = int(now_ts + 12 * 3600)
            lines = [
                json.dumps({
                    "type": "assistant",
                    "timestamp": now_ts - 600,
                    "message": {
                        "usage": {
                            "input_tokens": 1000,
                            "output_tokens": 500,
                            "cache_creation_input_tokens": 2000,
                            "cache_read_input_tokens": 4500,
                        }
                    },
                }),
                json.dumps({
                    "type": "cost-state",
                    "timestamp": now_ts - 600,
                    "totalCostUSD": 1.25,
                }),
                json.dumps({
                    "type": "rate_limit_event",
                    "timestamp": now_ts - 600,
                    "rate_limit_info": {
                        "status": "allowed",
                        "rateLimitType": "seven_day",
                        "utilization": 0.25,
                        "resetsAt": reset_12h,
                    },
                }),
            ]
            (pdir / "session.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            raw = usage.detect_claude(claude_home=root, now_ts=now_ts)
            self.assertIsNotNone(raw)
            dec = usage.decorate_snapshot(raw, now_ts=now_ts)
            self.assertEqual(dec["recentTokens5h"], 8000)
            self.assertEqual(dec["recentTokens7d"], 8000)
            self.assertAlmostEqual(dec["recentCost7dUSD"], 1.25)
            self.assertAlmostEqual(dec["windows"][0]["remainingPercent"], 75.0)
            self.assertTrue(dec["windows"][0]["isExpiringWithUnusedQuota"])

    def test_cli_runner_decodes_live_rate_limit_events(self):
        claude_line = json.dumps({
            "type": "rate_limit_event",
            "rate_limit_info": {
                "status": "allowed",
                "rateLimitType": "five_hour",
                "utilization": 0.4,
                "resetsAt": 1800003600,
            },
        })
        events = cli_runner.decode(claude_line, "claude")
        self.assertEqual(len(events), 1)
        self.assertIn("usage", events[0])
        self.assertAlmostEqual(events[0]["usage"]["windows"][0]["usedPercent"], 40.0)

        codex_line = json.dumps({
            "type": "token_count",
            "rate_limits": {
                "plan_type": "pro",
                "primary": {"used_percent": 12.5, "window_minutes": 300, "resets_at": 1800003600},
            },
        })
        codex_events = cli_runner.decode(codex_line, "codex")
        self.assertEqual(len(codex_events), 1)
        self.assertIn("usage", codex_events[0])
        self.assertEqual(codex_events[0]["usage"]["planType"], "Pro")


if __name__ == "__main__":
    unittest.main()
