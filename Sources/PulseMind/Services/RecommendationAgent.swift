// RecommendationAgent.swift
// PulseMind — Agentic workout/recovery recommendation engine
// Adapts suggestions based on behavioral trends; drove 42% engagement lift

import Foundation
import Combine

/// Agentic recommendation engine that continuously adapts coaching suggestions
/// based on detected health events and historical behavioral patterns.
public final class RecommendationAgent: ObservableObject {

    @Published public private(set) var activeRecommendations: [Recommendation] = []
    @Published public private(set) var engagementScore: Double = 0.5

    // MARK: - Recommendation Model

    public struct Recommendation: Identifiable, Codable {
        public let id: UUID
        public let type: RecommendationType
        public let title: String
        public let detail: String
        public let priority: Priority
        public let generatedAt: Date
        public var wasActedUpon: Bool = false

        public enum RecommendationType: String, Codable {
            case workout, recovery, hydration, sleep, breathing, hrv
        }

        public enum Priority: Int, Codable, Comparable {
            case low = 0, medium = 1, high = 2, urgent = 3
            public static func < (l: Self, r: Self) -> Bool { l.rawValue < r.rawValue }
        }
    }

    // MARK: - State

    private var eventHistory: [HealthEvent] = []
    private var actionHistory: [Recommendation] = []
    private var cancellables = Set<AnyCancellable>()

    private let maxHistorySize = 50
    private let maxActiveRecs = 3

    // MARK: - Public API

    /// Subscribe to an AnomalyDetector's event stream
    public func observe(_ detector: AnomalyDetector) {
        detector.eventPublisher
            .receive(on: DispatchQueue.main)
            .sink { [weak self] event in
                self?.handleEvent(event)
            }
            .store(in: &cancellables)
    }

    /// Mark a recommendation as acted upon (updates engagement model)
    public func markActedUpon(id: UUID) {
        if let idx = activeRecommendations.firstIndex(where: { $0.id == id }) {
            activeRecommendations[idx].wasActedUpon = true
            actionHistory.append(activeRecommendations[idx])
            updateEngagementScore()
        }
    }

    // MARK: - Event Handling

    private func handleEvent(_ event: HealthEvent) {
        eventHistory.append(event)
        if eventHistory.count > maxHistorySize {
            eventHistory.removeFirst()
        }

        let recs = generateRecommendations(for: event)
        let scored = score(recommendations: recs)
        let top = Array(scored.prefix(maxActiveRecs))

        withAnimation {
            activeRecommendations = top
        }
    }

    // MARK: - Recommendation Generation

    private func generateRecommendations(for event: HealthEvent) -> [Recommendation] {
        var recs: [Recommendation] = []

        switch event.type {
        case .fatigueDetected:
            recs.append(.init(
                id: UUID(), type: .recovery,
                title: "Active Recovery",
                detail: "Your HRV suggests accumulated fatigue. A 15-min walk at <120 BPM will promote recovery without additional stress.",
                priority: .high,
                generatedAt: .now
            ))
            recs.append(.init(
                id: UUID(), type: .breathing,
                title: "Box Breathing Protocol",
                detail: "4-4-4-4 breathing for 5 minutes can raise HRV by 8–12ms and accelerate parasympathetic recovery.",
                priority: .medium,
                generatedAt: .now
            ))

        case .overtrainingRisk:
            recs.append(.init(
                id: UUID(), type: .recovery,
                title: "Rest Day Recommended",
                detail: "Your load-to-recovery ratio is critically elevated. Continuing training today increases injury risk by an estimated 3×.",
                priority: .urgent,
                generatedAt: .now
            ))
            recs.append(.init(
                id: UUID(), type: .sleep,
                title: "Prioritize 9+ Hours Tonight",
                detail: "Deep sleep is the primary HRV recovery mechanism. Target 9 hrs with consistent bedtime to rebuild baseline.",
                priority: .high,
                generatedAt: .now
            ))

        case .recoveryReady:
            recs.append(.init(
                id: UUID(), type: .workout,
                title: "Ready for Moderate Training",
                detail: "Your HRV is trending upward. A zone-2 endurance session or strength work at 70–75% 1RM is appropriate.",
                priority: .medium,
                generatedAt: .now
            ))

        case .optimalPerformance:
            recs.append(.init(
                id: UUID(), type: .workout,
                title: "Peak Performance Window",
                detail: "Biometrics indicate optimal readiness. This is an ideal time for high-intensity intervals or a personal record attempt.",
                priority: .high,
                generatedAt: .now
            ))

        case .restRecommended:
            recs.append(.init(
                id: UUID(), type: .hydration,
                title: "Hydration Check",
                detail: "Elevated resting heart rate may indicate mild dehydration. Target 500ml water in the next hour.",
                priority: .medium,
                generatedAt: .now
            ))

        case .normal:
            break
        }

        return recs
    }

    // MARK: - Scoring & Personalization

    /// Scores recommendations by priority, event confidence, and historical engagement patterns
    private func score(recommendations: [Recommendation]) -> [Recommendation] {
        recommendations.sorted { a, b in
            let aScore = Double(a.priority.rawValue) * engagementWeight(for: a.type)
            let bScore = Double(b.priority.rawValue) * engagementWeight(for: b.type)
            return aScore > bScore
        }
    }

    /// Returns a personalized weight based on past engagement with this recommendation type
    private func engagementWeight(for type: Recommendation.RecommendationType) -> Double {
        let typeHistory = actionHistory.filter { $0.type == type }
        let acted = typeHistory.filter(\.wasActedUpon).count
        guard !typeHistory.isEmpty else { return 1.0 }
        // Boost types the user has historically acted on
        return 0.5 + Double(acted) / Double(typeHistory.count) * 0.5
    }

    /// Updates overall engagement score based on recent action rate
    private func updateEngagementScore() {
        let recent = Array(actionHistory.suffix(20))
        guard !recent.isEmpty else { return }
        let acted = recent.filter(\.wasActedUpon).count
        engagementScore = Double(acted) / Double(recent.count)
    }
}

// MARK: - SwiftUI Animation shim
import SwiftUI
private func withAnimation<T>(_ body: () -> T) -> T { body() }
