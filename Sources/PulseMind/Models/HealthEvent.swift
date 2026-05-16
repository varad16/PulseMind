// HealthEvent.swift
// PulseMind — Health event classification types

import Foundation

/// Classified health events produced by the ML inference pipeline
public enum HealthEventType: String, Codable, CaseIterable {
    case fatigueDetected = "fatigue_detected"
    case recoveryReady = "recovery_ready"
    case optimalPerformance = "optimal_performance"
    case overtrainingRisk = "overtraining_risk"
    case restRecommended = "rest_recommended"
    case normal = "normal"

    public var displayTitle: String {
        switch self {
        case .fatigueDetected:    return "Fatigue Detected"
        case .recoveryReady:      return "Ready to Train"
        case .optimalPerformance: return "Peak Window"
        case .overtrainingRisk:   return "Overtraining Risk"
        case .restRecommended:    return "Rest Day Recommended"
        case .normal:             return "Normal"
        }
    }

    public var severity: Int {
        switch self {
        case .normal:             return 0
        case .recoveryReady:      return 0
        case .optimalPerformance: return 0
        case .fatigueDetected:    return 1
        case .restRecommended:    return 2
        case .overtrainingRisk:   return 3
        }
    }
}

public struct HealthEvent: Identifiable, Codable {
    public let id: UUID
    public let type: HealthEventType
    public let confidence: Double       // 0.0–1.0
    public let detectedAt: Date
    public let epochDuration: TimeInterval
    public let triggeringFeatures: [String: Double]  // Feature importance map

    public init(
        type: HealthEventType,
        confidence: Double,
        detectedAt: Date = .now,
        epochDuration: TimeInterval = 30,
        triggeringFeatures: [String: Double] = [:]
    ) {
        self.id = UUID()
        self.type = type
        self.confidence = confidence
        self.detectedAt = detectedAt
        self.epochDuration = epochDuration
        self.triggeringFeatures = triggeringFeatures
    }
}
