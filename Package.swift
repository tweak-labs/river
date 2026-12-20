// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "river",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "Q4Metal", targets: ["Q4Metal"]),
        .executable(name: "river", targets: ["q4metal-cli"])
    ],
    targets: [
        .target(
            name: "Q4Metal",
            path: "Sources/Q4Metal",
            swiftSettings: [
                .unsafeFlags(["-O"])
            ]
        ),
        .executableTarget(
            name: "q4metal-cli",
            dependencies: ["Q4Metal"],
            path: "Sources/q4metal-cli",
            swiftSettings: [
                .unsafeFlags(["-O"])
            ]
        )
    ]
)
