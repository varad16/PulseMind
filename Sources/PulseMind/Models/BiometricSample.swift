// BiometricSample.swift
// PulseMind — Core biometric data model

import Foundation
import CoreML

/// Represents a single timestamped biometric reading from wearable sensors.
/// Designed to be lightweight for high-frequency on-device collection.
public struct BiometricSample: Codable, Identifiable {
    public let id: UUID
    public let timestamp: Date

    // Heart metrics
    public let heartRate: Double          // BPM
    public let hrv: Double                // RMSSD in ms
    public let spo2: Double?              // Peripheral oxygen saturation (%)

    // Motion metrics
    public let accelerometerX: Double     // G-force
    public let accelerometerY: Double
    public let accelerometerZ: Double
    public let stepCadence: Double        // Steps/min

    // Derived
    public var accelerometerMagnitude: Double {
        sqrt(accelerometerX * accelerometerX +
             accelerometerY * accelerometerY +
             accelerometerZ * accelerometerZ)
    }

    public init(
        heartRate: Double,
        hrv: Double,
        spo2: Double? = nil,
        accelerometerX: Double,
        accelerometerY: Double,
        accelerometerZ: Double,
        stepCadence: Double,
        timestamp: Date = .now
    ) {
        self.id = UUID()
        self.timestamp = timestamp
        self.heartRate = heartRate
        self.hrv = hrv
        self.spo2 = spo2
        self.accelerometerX = accelerometerX
        self.accelerometerY = accelerometerY
        self.accelerometerZ = accelerometerZ
        self.stepCadence = stepCadence
    }
}

/// A 30-second epoch of aggregated biometric samples — the unit fed to Core ML.
public struct BiometricEpoch: Codable {
    public let samples: [BiometricSample]
    public let windowStart: Date
    public let windowEnd: Date

    // Statistical features extracted for ML inference
    public var meanHeartRate: Double { samples.map(\.heartRate).mean() }
    public var sdnnHRV: Double { samples.map(\.hrv).standardDeviation() }
    public var rmssdHRV: Double { samples.map(\.hrv).rmssd() }
    public var meanAccelMagnitude: Double { samples.map(\.accelerometerMagnitude).mean() }
    public var cadenceVariance: Double { samples.map(\.stepCadence).variance() }
    public var stepEntropy: Double { samples.map(\.stepCadence).shannonEntropy() }

    public init(samples: [BiometricSample]) {
        self.samples = samples
        self.windowStart = samples.first?.timestamp ?? .now
        self.windowEnd = samples.last?.timestamp ?? .now
    }

    /// Converts epoch features into MLMultiArray for Core ML input
    public func toMLFeatureArray() throws -> MLMultiArray {
        let features: [Double] = [
            meanHeartRate,
            sdnnHRV,
            rmssdHRV,
            meanAccelMagnitude,
            cadenceVariance,
            stepEntropy
        ]
        let array = try MLMultiArray(shape: [6], dataType: .double)
        for (i, value) in features.enumerated() {
            array[i] = NSNumber(value: value)
        }
        return array
    }
}

// MARK: - Array Statistical Extensions

extension Array where Element == Double {
    func mean() -> Double {
        guard !isEmpty else { return 0 }
        return reduce(0, +) / Double(count)
    }

    func variance() -> Double {
        guard count > 1 else { return 0 }
        let m = mean()
        return map { pow($0 - m, 2) }.reduce(0, +) / Double(count - 1)
    }

    func standardDeviation() -> Double {
        sqrt(variance())
    }

    /// Root Mean Square of Successive Differences — key HRV metric
    func rmssd() -> Double {
        guard count > 1 else { return 0 }
        let diffs = zip(self, dropFirst()).map { pow($1 - $0, 2) }
        return sqrt(diffs.reduce(0, +) / Double(diffs.count))
    }

    /// Shannon entropy over discretized values — measures motion irregularity
    func shannonEntropy() -> Double {
        guard !isEmpty else { return 0 }
        let bins = 10
        let minVal = min() ?? 0
        let maxVal = max() ?? 1
        let range = maxVal - minVal + 1e-9

        var counts = [Int](repeating: 0, count: bins)
        for val in self {
            let bin = min(Int((val - minVal) / range * Double(bins)), bins - 1)
            counts[bin] += 1
        }

        return counts
            .map { Double($0) / Double(count) }
            .filter { $0 > 0 }
            .map { -$0 * log2($0) }
            .reduce(0, +)
    }
}
