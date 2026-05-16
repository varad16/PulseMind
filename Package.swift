// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PulseMind",
    platforms: [.watchOS(.v9), .iOS(.v17)],
    products: [
        .library(name: "PulseMind", targets: ["PulseMind"]),
    ],
    targets: [
        .target(
            name: "PulseMind",
            dependencies: [],
            path: "Sources/PulseMind"
        ),
        .testTarget(
            name: "PulseMindTests",
            dependencies: ["PulseMind"],
            path: "Tests/PulseMindTests"
        ),
    ]
)
