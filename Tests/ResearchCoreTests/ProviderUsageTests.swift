import XCTest
@testable import ResearchCore

final class ProviderUsageTests: XCTestCase {
    func testCodexRolloutDetectsRemainingQuotaAndExpiringUnusedTokens() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let sessionDir = root.appendingPathComponent("sessions/2026/12/10")
        try FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let resetIn10Hours = now.addingTimeInterval(10 * 3600).timeIntervalSince1970
        let resetIn2Hours = now.addingTimeInterval(2 * 3600).timeIntervalSince1970
        let rollout = sessionDir.appendingPathComponent("rollout-test.jsonl")
        let lines = [
            #"{"timestamp":"2026-12-10T10:00:00Z","type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"total_tokens":125000}},"rate_limits":{"plan_type":"plus","primary":{"used_percent":25.0,"window_minutes":300,"resets_at":\#(Int(resetIn2Hours))},"secondary":{"used_percent":30.0,"window_minutes":10080,"resets_at":\#(Int(resetIn10Hours))},"credits":{"has_credits":false,"unlimited":false,"balance":null}}}}"#
        ].joined(separator: "\n")
        try lines.write(to: rollout, atomically: true, encoding: .utf8)

        let snapshot = try XCTUnwrap(ProviderUsageDetector.detectCodex(codexHome: root, now: now))
        XCTAssertEqual(snapshot.provider, .codex)
        XCTAssertEqual(snapshot.planType, "Plus")
        XCTAssertEqual(snapshot.windows.count, 2)
        XCTAssertEqual(snapshot.windows[0].label, "5-hour window")
        XCTAssertEqual(snapshot.windows[0].remainingPercent(at: now), 75.0, accuracy: 0.1)
        XCTAssertEqual(snapshot.windows[1].label, "Weekly limit")
        XCTAssertEqual(snapshot.windows[1].remainingPercent(at: now), 70.0, accuracy: 0.1)
        XCTAssertTrue(snapshot.windows[1].isExpiringWithUnusedQuota(at: now))
        XCTAssertFalse(snapshot.windows[0].isExpiringWithUnusedQuota(at: now))
        XCTAssertEqual(snapshot.expiringWindow(at: now)?.id, "secondary")
        XCTAssertEqual(snapshot.expiringMessage(at: now), "70% of weekly limit unused · resets in 10h")
    }

    func testExpiredWindowReportsFullRemainingQuota() {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let expired = QuotaWindow(
            id: "secondary",
            label: "Weekly limit",
            usedPercent: 85,
            windowMinutes: 10080,
            resetsAt: now.addingTimeInterval(-60)
        )
        XCTAssertTrue(expired.isReset(at: now))
        XCTAssertEqual(expired.remainingPercent(at: now), 100)
        XCTAssertFalse(expired.isExpiringWithUnusedQuota(at: now))
        XCTAssertEqual(expired.formattedReset(at: now), "reset")
    }

    func testClaudeLocalLogsDetectRateLimitAndRecentTokens() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let projectDir = root.appendingPathComponent("projects/-Users-test-repo")
        try FileManager.default.createDirectory(at: projectDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let now = Date()
        let resetIn12Hours = Int(now.addingTimeInterval(12 * 3600).timeIntervalSince1970)
        let isoNow = ISO8601DateFormatter().string(from: now.addingTimeInterval(-600))
        let file = projectDir.appendingPathComponent("session.jsonl")
        let lines = [
            #"{"type":"assistant","timestamp":"\#(isoNow)","message":{"usage":{"input_tokens":1000,"output_tokens":500,"cache_creation_input_tokens":2000,"cache_read_input_tokens":4500}}}"#,
            #"{"type":"cost-state","timestamp":"\#(isoNow)","totalCostUSD":1.25}"#,
            #"{"type":"rate_limit_event","timestamp":"\#(isoNow)","rate_limit_info":{"status":"allowed","rateLimitType":"seven_day","utilization":0.25,"resetsAt":\#(resetIn12Hours)}}"#
        ].joined(separator: "\n")
        try lines.write(to: file, atomically: true, encoding: .utf8)

        let snapshot = try XCTUnwrap(ProviderUsageDetector.detectClaude(claudeHome: root, now: now))
        XCTAssertEqual(snapshot.provider, .claude)
        XCTAssertEqual(snapshot.recentTokens5h, 8000)
        XCTAssertEqual(snapshot.recentTokens7d, 8000)
        XCTAssertEqual(snapshot.recentCost7dUSD ?? 0, 1.25, accuracy: 0.001)
        XCTAssertEqual(snapshot.windows.count, 1)
        XCTAssertEqual(snapshot.windows[0].label, "Weekly limit")
        XCTAssertEqual(snapshot.windows[0].remainingPercent(at: now), 75.0, accuracy: 0.1)
        XCTAssertTrue(snapshot.windows[0].isExpiringWithUnusedQuota(at: now))
    }

    func testEventDecoderCapturesLiveRateLimitEvents() {
        let claudeLine = #"{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","rateLimitType":"five_hour","utilization":0.4,"resetsAt":1800003600}}"#
        let claudeEvents = EventDecoder.decode(claudeLine, provider: .claude)
        guard case .usage(let claudeSnap)? = claudeEvents.first else {
            return XCTFail("Expected Claude .usage event, got \(claudeEvents)")
        }
        XCTAssertEqual(claudeSnap.provider, .claude)
        XCTAssertEqual(claudeSnap.windows.first?.usedPercent ?? -1, 40.0, accuracy: 0.1)

        let codexLine = #"{"type":"token_count","rate_limits":{"plan_type":"pro","primary":{"used_percent":12.5,"window_minutes":300,"resets_at":1800003600}}}"#
        let codexEvents = EventDecoder.decode(codexLine, provider: .codex)
        guard case .usage(let codexSnap)? = codexEvents.first else {
            return XCTFail("Expected Codex .usage event, got \(codexEvents)")
        }
        XCTAssertEqual(codexSnap.provider, .codex)
        XCTAssertEqual(codexSnap.planType, "Pro")
        XCTAssertEqual(codexSnap.windows.first?.usedPercent ?? -1, 12.5, accuracy: 0.1)
    }

    func testMergePrefersFresherLiveWindowsWhileKeepingLocalTokenTotals() {
        let older = Date(timeIntervalSince1970: 1_800_000_000)
        let newer = older.addingTimeInterval(300)
        let local = ProviderUsageSnapshot(
            provider: .claude,
            windows: [],
            recentTokens5h: 50_000,
            recentTokens7d: 250_000,
            lastObservedAt: older,
            source: "Claude local sessions"
        )
        let live = ProviderUsageSnapshot(
            provider: .claude,
            windows: [QuotaWindow(id: "five_hour", label: "5-hour window", usedPercent: 20, windowMinutes: 300, resetsAt: newer.addingTimeInterval(3600))],
            lastObservedAt: newer,
            source: "Claude live stream"
        )
        let merged = ProviderUsageDetector.merge(primary: local, fallback: live)
        XCTAssertEqual(merged?.windows.count, 1)
        XCTAssertEqual(merged?.recentTokens5h, 50_000)
        XCTAssertEqual(merged?.recentTokens7d, 250_000)
        XCTAssertEqual(merged?.source, "Claude live stream")
    }
}
