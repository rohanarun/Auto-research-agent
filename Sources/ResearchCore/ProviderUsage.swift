import Foundation

public struct QuotaWindow: Codable, Equatable, Sendable, Identifiable {
    public var id: String
    public var label: String
    public var usedPercent: Double
    public var windowMinutes: Int?
    public var resetsAt: Date?

    public init(id: String, label: String, usedPercent: Double, windowMinutes: Int? = nil, resetsAt: Date? = nil) {
        self.id = id
        self.label = label
        self.usedPercent = min(100, max(0, usedPercent))
        self.windowMinutes = windowMinutes
        self.resetsAt = resetsAt
    }

    public func isReset(at now: Date = Date()) -> Bool {
        guard let resetsAt else { return false }
        return resetsAt <= now
    }

    public func effectiveUsedPercent(at now: Date = Date()) -> Double {
        isReset(at: now) ? 0 : min(100, max(0, usedPercent))
    }

    public func remainingPercent(at now: Date = Date()) -> Double {
        max(0, 100 - effectiveUsedPercent(at: now))
    }

    public func secondsUntilReset(at now: Date = Date()) -> TimeInterval? {
        guard let resetsAt else { return nil }
        return max(0, resetsAt.timeIntervalSince(now))
    }

    /// True when substantial quota remains while the reset deadline is close enough
    /// that unused tokens would otherwise expire before the end of the cycle.
    public func isExpiringWithUnusedQuota(at now: Date = Date()) -> Bool {
        guard let remainingSeconds = secondsUntilReset(at: now), remainingSeconds > 0 else { return false }
        let remPct = remainingPercent(at: now)
        guard remPct >= 20 else { return false }
        if let minutes = windowMinutes, minutes > 0 {
            let totalSeconds = Double(minutes) * 60
            let timeLeftPercent = (remainingSeconds / totalSeconds) * 100
            let nearEndThreshold: TimeInterval = minutes >= 24 * 60 ? 24 * 3600 : 3600
            let nearEnd = remainingSeconds <= nearEndThreshold || timeLeftPercent <= 25
            return nearEnd && (remPct - timeLeftPercent) >= 15
        }
        return remainingSeconds <= 24 * 3600
    }

    public func formattedReset(at now: Date = Date()) -> String? {
        guard let resetsAt else { return nil }
        let delta = resetsAt.timeIntervalSince(now)
        if delta <= 0 { return "reset" }
        return "resets in \(ProviderUsageDetector.formatDuration(delta))"
    }
}

public struct ProviderUsageSnapshot: Codable, Equatable, Sendable {
    public var provider: Provider
    public var planType: String?
    public var windows: [QuotaWindow]
    public var creditsBalance: String?
    public var hasUnlimitedCredits: Bool
    public var recentTokens5h: Int?
    public var recentTokens7d: Int?
    public var recentCost7dUSD: Double?
    public var lastObservedAt: Date?
    public var source: String

    public init(
        provider: Provider,
        planType: String? = nil,
        windows: [QuotaWindow] = [],
        creditsBalance: String? = nil,
        hasUnlimitedCredits: Bool = false,
        recentTokens5h: Int? = nil,
        recentTokens7d: Int? = nil,
        recentCost7dUSD: Double? = nil,
        lastObservedAt: Date? = nil,
        source: String = ""
    ) {
        self.provider = provider
        self.planType = planType
        self.windows = windows
        self.creditsBalance = creditsBalance
        self.hasUnlimitedCredits = hasUnlimitedCredits
        self.recentTokens5h = recentTokens5h
        self.recentTokens7d = recentTokens7d
        self.recentCost7dUSD = recentCost7dUSD
        self.lastObservedAt = lastObservedAt
        self.source = source
    }

    public func expiringWindow(at now: Date = Date()) -> QuotaWindow? {
        windows
            .filter { $0.isExpiringWithUnusedQuota(at: now) }
            .max { ($0.windowMinutes ?? 0) < ($1.windowMinutes ?? 0) }
    }

    public func primaryDisplayWindow(at now: Date = Date()) -> QuotaWindow? {
        if let expiring = expiringWindow(at: now) { return expiring }
        let active = windows.filter { !$0.isReset(at: now) }
        if let longest = active.max(by: { ($0.windowMinutes ?? 0) < ($1.windowMinutes ?? 0) }) {
            return longest
        }
        return windows.max(by: { ($0.windowMinutes ?? 0) < ($1.windowMinutes ?? 0) })
    }

    public func expiringMessage(at now: Date = Date()) -> String? {
        guard let window = expiringWindow(at: now), let reset = window.formattedReset(at: now) else { return nil }
        let pct = Int(window.remainingPercent(at: now).rounded())
        return "\(pct)% of \(window.label.lowercased()) unused · \(reset)"
    }

    public func summary(at now: Date = Date()) -> String {
        if let window = primaryDisplayWindow(at: now) {
            let pct = Int(window.remainingPercent(at: now).rounded())
            if window.isReset(at: now) {
                return "\(pct)% left · window reset"
            }
            if let reset = window.formattedReset(at: now) {
                return "\(pct)% left · \(reset)"
            }
            return "\(pct)% left"
        }
        if hasUnlimitedCredits { return "Unlimited credits" }
        if let balance = creditsBalance, !balance.isEmpty { return "Credits: \(balance)" }
        if let t7d = recentTokens7d, t7d > 0 {
            var parts = ["\(ProviderUsageDetector.formatTokenCount(t7d)) tokens (7d)"]
            if let t5h = recentTokens5h, t5h > 0 {
                parts.insert("\(ProviderUsageDetector.formatTokenCount(t5h)) (5h)", at: 0)
            }
            return parts.joined(separator: " · ")
        }
        return "No local quota data yet"
    }
}

public enum ProviderUsageDetector {
    public static func defaultCodexHome(environment: [String: String] = ProcessInfo.processInfo.environment) -> URL {
        if let custom = environment["CODEX_HOME"], !custom.isEmpty {
            return URL(fileURLWithPath: custom)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".codex")
    }

    public static func defaultClaudeHome(environment: [String: String] = ProcessInfo.processInfo.environment) -> URL {
        if let custom = environment["CLAUDE_CONFIG_DIR"], !custom.isEmpty {
            return URL(fileURLWithPath: custom)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".claude")
    }

    public static func detectAll(
        codexHome: URL? = nil,
        claudeHome: URL? = nil,
        cached: [Provider: ProviderUsageSnapshot] = [:],
        now: Date = Date()
    ) -> [Provider: ProviderUsageSnapshot] {
        var result: [Provider: ProviderUsageSnapshot] = [:]
        for provider in Provider.allCases {
            result[provider] = detect(
                provider: provider,
                codexHome: codexHome,
                claudeHome: claudeHome,
                cached: cached[provider],
                now: now
            )
        }
        return result
    }

    public static func detect(
        provider: Provider,
        codexHome: URL? = nil,
        claudeHome: URL? = nil,
        cached: ProviderUsageSnapshot? = nil,
        now: Date = Date()
    ) -> ProviderUsageSnapshot {
        let local: ProviderUsageSnapshot?
        switch provider {
        case .codex:
            local = detectCodex(codexHome: codexHome ?? defaultCodexHome(), now: now)
        case .claude:
            local = detectClaude(claudeHome: claudeHome ?? defaultClaudeHome(), now: now)
        case .opencode, .antigravity:
            local = nil
        }
        if let merged = merge(primary: local, fallback: cached) {
            return merged
        }
        return ProviderUsageSnapshot(
            provider: provider,
            source: provider == .codex || provider == .claude
                ? "Run a session to populate local quota telemetry"
                : "CLI does not expose remaining subscription quota"
        )
    }

    public static func merge(primary: ProviderUsageSnapshot?, fallback: ProviderUsageSnapshot?) -> ProviderUsageSnapshot? {
        guard let primary else { return fallback }
        guard let fallback else { return primary }
        let primaryDate = primary.lastObservedAt ?? .distantPast
        let fallbackDate = fallback.lastObservedAt ?? .distantPast
        let useFallbackWindows = (!fallback.windows.isEmpty) && (primary.windows.isEmpty || fallbackDate > primaryDate)
        return ProviderUsageSnapshot(
            provider: primary.provider,
            planType: useFallbackWindows ? (fallback.planType ?? primary.planType) : (primary.planType ?? fallback.planType),
            windows: useFallbackWindows ? fallback.windows : primary.windows,
            creditsBalance: useFallbackWindows ? (fallback.creditsBalance ?? primary.creditsBalance) : (primary.creditsBalance ?? fallback.creditsBalance),
            hasUnlimitedCredits: primary.hasUnlimitedCredits || fallback.hasUnlimitedCredits,
            recentTokens5h: primary.recentTokens5h ?? fallback.recentTokens5h,
            recentTokens7d: primary.recentTokens7d ?? fallback.recentTokens7d,
            recentCost7dUSD: primary.recentCost7dUSD ?? fallback.recentCost7dUSD,
            lastObservedAt: max(primaryDate, fallbackDate) == .distantPast ? nil : max(primaryDate, fallbackDate),
            source: useFallbackWindows ? fallback.source : primary.source
        )
    }

    /// Reads Codex's local rollout JSONL logs (`~/.codex/sessions/.../*.jsonl`) for the
    /// most recent `token_count` event containing `rate_limits`. Never reads auth files.
    public static func detectCodex(codexHome: URL, now: Date = Date(), maxFiles: Int = 24) -> ProviderUsageSnapshot? {
        let sessionsDir = codexHome.appendingPathComponent("sessions")
        guard FileManager.default.fileExists(atPath: sessionsDir.path) else { return nil }
        let files = recentJSONLFiles(in: sessionsDir, limit: maxFiles)
        var bestSnapshot: ProviderUsageSnapshot?
        var bestDate = Date.distantPast
        let cutoff5h = now.addingTimeInterval(-5 * 3600)
        let cutoff7d = now.addingTimeInterval(-7 * 24 * 3600)
        var tokens5h = 0
        var tokens7d = 0

        for file in files {
            guard let content = readTailText(of: file, maxBytes: 512 * 1024) else { continue }
            var fileLatestRateLimit: ([String: Any], Date)?
            var fileMaxTokens = 0
            var fileLastTimestamp: Date?

            for line in content.split(separator: "\n", omittingEmptySubsequences: true) {
                guard line.contains("token_count") || line.contains("rate_limits") else { continue }
                guard let data = line.data(using: .utf8),
                      let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { continue }
                let ts = parseTimestamp(obj["timestamp"]) ?? (try? file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? now
                let payload = (obj["payload"] as? [String: Any]) ?? obj
                guard (payload["type"] as? String) == "token_count" || payload["rate_limits"] != nil else { continue }
                if let info = payload["info"] as? [String: Any],
                   let totalUsage = info["total_token_usage"] as? [String: Any],
                   let total = intValue(totalUsage["total_tokens"]) {
                    if total > fileMaxTokens { fileMaxTokens = total }
                    fileLastTimestamp = ts
                }
                if let rateLimits = payload["rate_limits"] as? [String: Any] {
                    fileLatestRateLimit = (rateLimits, ts)
                }
            }

            if fileMaxTokens > 0, let ts = fileLastTimestamp {
                if ts >= cutoff7d { tokens7d += fileMaxTokens }
                if ts >= cutoff5h { tokens5h += fileMaxTokens }
            }

            if let (rateLimits, ts) = fileLatestRateLimit, ts > bestDate,
               let parsed = parseCodexRateLimits(rateLimits, observedAt: ts, source: "Codex local sessions") {
                bestDate = ts
                bestSnapshot = parsed
            }
        }

        if var snapshot = bestSnapshot {
            if tokens5h > 0 { snapshot.recentTokens5h = tokens5h }
            if tokens7d > 0 { snapshot.recentTokens7d = tokens7d }
            return snapshot
        }
        if tokens7d > 0 {
            return ProviderUsageSnapshot(
                provider: .codex,
                recentTokens5h: tokens5h > 0 ? tokens5h : nil,
                recentTokens7d: tokens7d,
                lastObservedAt: now,
                source: "Codex local sessions"
            )
        }
        return nil
    }

    /// Reads Claude Code's local session logs (`~/.claude/projects/*/*.jsonl`) for recent
    /// `rate_limit_event` records and 5h/7d token usage totals. Never reads credentials.
    public static func detectClaude(claudeHome: URL, now: Date = Date(), maxFiles: Int = 40) -> ProviderUsageSnapshot? {
        let projectsDir = claudeHome.appendingPathComponent("projects")
        guard FileManager.default.fileExists(atPath: projectsDir.path) else { return nil }
        let cutoff5h = now.addingTimeInterval(-5 * 3600)
        let cutoff7d = now.addingTimeInterval(-7 * 24 * 3600)
        let files = recentJSONLFiles(in: projectsDir, limit: maxFiles, modifiedAfter: cutoff7d)
        var windowsByID: [String: (QuotaWindow, Date)] = [:]
        var latestRateLimitDate: Date?
        var tokens5h = 0
        var tokens7d = 0
        var cost7d = 0.0
        var latestUsageDate: Date?

        for file in files {
            guard let content = readTailText(of: file, maxBytes: 512 * 1024) else { continue }
            var sessionMaxCost = 0.0
            var sessionHasRecentActivity = false
            for line in content.split(separator: "\n", omittingEmptySubsequences: true) {
                let isRateLimit = line.contains("rate_limit_event") || line.contains("rate_limit_info")
                let isUsage = line.contains("\"usage\"")
                let isCost = line.contains("\"cost-state\"")
                guard isRateLimit || isUsage || isCost else { continue }
                guard let data = line.data(using: .utf8),
                      let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { continue }
                let ts = parseTimestamp(obj["timestamp"]) ?? (try? file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? now

                if isRateLimit, let snap = parseClaudeRateLimitEvent(obj, observedAt: ts, source: "Claude local sessions") {
                    for window in snap.windows {
                        if let existing = windowsByID[window.id], existing.1 > ts { continue }
                        windowsByID[window.id] = (window, ts)
                    }
                    if latestRateLimitDate == nil || ts > latestRateLimitDate! { latestRateLimitDate = ts }
                }

                if isCost, (obj["type"] as? String) == "cost-state", let usd = doubleValue(obj["totalCostUSD"]) {
                    if usd > sessionMaxCost { sessionMaxCost = usd }
                }

                if isUsage, (obj["type"] as? String) == "assistant",
                   let message = obj["message"] as? [String: Any],
                   let usage = message["usage"] as? [String: Any] {
                    let count = (intValue(usage["input_tokens"]) ?? 0)
                        + (intValue(usage["output_tokens"]) ?? 0)
                        + (intValue(usage["cache_creation_input_tokens"]) ?? 0)
                        + (intValue(usage["cache_read_input_tokens"]) ?? 0)
                    if count > 0, ts >= cutoff7d {
                        tokens7d += count
                        sessionHasRecentActivity = true
                        if ts >= cutoff5h { tokens5h += count }
                        if latestUsageDate == nil || ts > latestUsageDate! { latestUsageDate = ts }
                    }
                }
            }
            if sessionHasRecentActivity { cost7d += sessionMaxCost }
        }

        let windows = windowsByID.values.map(\.0).sorted { ($0.windowMinutes ?? 0) < ($1.windowMinutes ?? 0) }
        guard !windows.isEmpty || tokens7d > 0 else { return nil }
        return ProviderUsageSnapshot(
            provider: .claude,
            windows: windows,
            recentTokens5h: tokens5h > 0 ? tokens5h : nil,
            recentTokens7d: tokens7d > 0 ? tokens7d : nil,
            recentCost7dUSD: cost7d > 0 ? cost7d : nil,
            lastObservedAt: latestRateLimitDate ?? latestUsageDate,
            source: "Claude local sessions"
        )
    }

    public static func parseCodexRateLimits(_ rateLimits: [String: Any], observedAt: Date, source: String) -> ProviderUsageSnapshot? {
        var windows: [QuotaWindow] = []
        if let primary = rateLimits["primary"] as? [String: Any],
           let window = parseCodexWindow(primary, id: "primary") {
            windows.append(window)
        }
        if let secondary = rateLimits["secondary"] as? [String: Any],
           let window = parseCodexWindow(secondary, id: "secondary") {
            windows.append(window)
        }
        let credits = rateLimits["credits"] as? [String: Any]
        let unlimited = credits?["unlimited"] as? Bool ?? false
        let balance: String? = {
            if let str = credits?["balance"] as? String, !str.isEmpty { return str }
            if let num = doubleValue(credits?["balance"]) { return String(format: "%.2f", num) }
            return nil
        }()
        let rawPlan = (rateLimits["plan_type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let planType = rawPlan.flatMap { $0.isEmpty ? nil : $0.prefix(1).uppercased() + $0.dropFirst() }
        guard !windows.isEmpty || unlimited || balance != nil else { return nil }
        return ProviderUsageSnapshot(
            provider: .codex,
            planType: planType,
            windows: windows,
            creditsBalance: balance,
            hasUnlimitedCredits: unlimited,
            lastObservedAt: observedAt,
            source: source
        )
    }

    public static func parseClaudeRateLimitEvent(_ object: [String: Any], observedAt: Date, source: String) -> ProviderUsageSnapshot? {
        let info = (object["rate_limit_info"] as? [String: Any]) ?? object
        let rawType = (info["rateLimitType"] as? String) ?? (info["rate_limit_type"] as? String) ?? "window"
        let status = (info["status"] as? String) ?? ""
        var usedPercent: Double?
        if let util = doubleValue(info["utilization"]) {
            usedPercent = util <= 1.0 ? util * 100.0 : util
        } else if let pct = doubleValue(info["used_percent"]) ?? doubleValue(info["usedPercent"]) {
            usedPercent = pct
        } else if status == "rejected" || status == "rate_limited" {
            usedPercent = 100.0
        }
        let resetsAt = parseEpochOrISO(info["resetsAt"] ?? info["resets_at"])
        guard let used = usedPercent else { return nil }
        let minutes = inferredWindowMinutes(for: rawType)
        let label = windowLabel(minutes: minutes, fallbackKey: rawType)
        let window = QuotaWindow(id: rawType, label: label, usedPercent: used, windowMinutes: minutes, resetsAt: resetsAt)
        return ProviderUsageSnapshot(
            provider: .claude,
            windows: [window],
            lastObservedAt: observedAt,
            source: source
        )
    }

    private static func parseCodexWindow(_ dict: [String: Any], id: String) -> QuotaWindow? {
        guard let used = doubleValue(dict["used_percent"]) else { return nil }
        let minutes = intValue(dict["window_minutes"])
        let resetsAt = parseEpochOrISO(dict["resets_at"])
        let label = windowLabel(minutes: minutes, fallbackKey: id)
        return QuotaWindow(id: id, label: label, usedPercent: used, windowMinutes: minutes, resetsAt: resetsAt)
    }

    public static func windowLabel(minutes: Int?, fallbackKey: String) -> String {
        if let minutes, minutes > 0 {
            if minutes == 300 { return "5-hour window" }
            if minutes == 10080 { return "Weekly limit" }
            if minutes >= 40000 && minutes <= 46080 { return "Monthly limit" }
            if minutes % 1440 == 0 {
                let days = minutes / 1440
                return days == 1 ? "Daily limit" : "\(days)-day limit"
            }
            if minutes % 60 == 0 {
                return "\(minutes / 60)-hour window"
            }
            return "\(minutes)-min window"
        }
        switch fallbackKey.lowercased() {
        case "five_hour", "5h": return "5-hour window"
        case "seven_day", "7d", "weekly": return "Weekly limit"
        case "monthly", "thirty_day": return "Monthly limit"
        case "primary": return "Primary window"
        case "secondary": return "Secondary window"
        default: return fallbackKey.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    private static func inferredWindowMinutes(for key: String) -> Int? {
        switch key.lowercased() {
        case "five_hour", "5h": return 300
        case "seven_day", "seven_day_opus", "seven_day_sonnet", "7d", "weekly": return 10080
        case "daily", "one_day": return 1440
        case "monthly", "thirty_day": return 43200
        default: return nil
        }
    }

    private static func recentJSONLFiles(in root: URL, limit: Int, modifiedAfter: Date? = nil) -> [URL] {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.contentModificationDateKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }
        var candidates: [(URL, Date)] = []
        for case let url as URL in enumerator {
            guard url.pathExtension == "jsonl" else { continue }
            guard let values = try? url.resourceValues(forKeys: [.contentModificationDateKey, .isRegularFileKey]),
                  values.isRegularFile == true else { continue }
            let mtime = values.contentModificationDate ?? .distantPast
            if let modifiedAfter, mtime < modifiedAfter { continue }
            candidates.append((url, mtime))
        }
        candidates.sort { $0.1 > $1.1 }
        return Array(candidates.prefix(limit).map(\.0))
    }

    private static func readTailText(of url: URL, maxBytes: Int) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        let fileSize = (try? handle.seekToEnd()) ?? 0
        if fileSize > UInt64(maxBytes) {
            try? handle.seek(toOffset: fileSize - UInt64(maxBytes))
        } else {
            try? handle.seek(toOffset: 0)
        }
        guard let data = try? handle.readToEnd() else { return nil }
        return String(decoding: data, as: UTF8.self)
    }

    private static func parseTimestamp(_ raw: Any?) -> Date? {
        parseEpochOrISO(raw)
    }

    private static func parseEpochOrISO(_ raw: Any?) -> Date? {
        if let num = doubleValue(raw) {
            // Treat values > 1e12 as milliseconds.
            let seconds = num > 1_000_000_000_000 ? num / 1000.0 : num
            return Date(timeIntervalSince1970: seconds)
        }
        if let str = raw as? String, !str.isEmpty {
            let isoFrac = ISO8601DateFormatter()
            isoFrac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            if let d = isoFrac.date(from: str) { return d }
            let iso = ISO8601DateFormatter()
            iso.formatOptions = [.withInternetDateTime]
            if let d = iso.date(from: str) { return d }
        }
        return nil
    }

    private static func intValue(_ raw: Any?) -> Int? {
        if let v = raw as? Int { return v }
        if let v = raw as? Double { return Int(v) }
        if let v = raw as? NSNumber { return v.intValue }
        return nil
    }

    private static func doubleValue(_ raw: Any?) -> Double? {
        if let v = raw as? Double { return v }
        if let v = raw as? Int { return Double(v) }
        if let v = raw as? NSNumber { return v.doubleValue }
        if let v = raw as? String { return Double(v) }
        return nil
    }

    public static func formatTokenCount(_ count: Int) -> String {
        if count >= 1_000_000 { return String(format: "%.1fM", Double(count) / 1_000_000.0) }
        if count >= 1_000 { return String(format: "%.1fK", Double(count) / 1_000.0) }
        return "\(count)"
    }

    public static func formatDuration(_ seconds: TimeInterval) -> String {
        let totalMinutes = Int(seconds / 60)
        if totalMinutes < 1 { return "<1m" }
        let days = totalMinutes / 1440
        let hours = (totalMinutes % 1440) / 60
        let mins = totalMinutes % 60
        if days > 0 { return hours > 0 ? "\(days)d \(hours)h" : "\(days)d" }
        if hours > 0 { return mins > 0 ? "\(hours)h \(mins)m" : "\(hours)h" }
        return "\(mins)m"
    }
}
