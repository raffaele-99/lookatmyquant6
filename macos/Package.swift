// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LookAtMyQuant",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "LookAtMyQuantCore",
            targets: ["LookAtMyQuantCore"]
        ),
        .executable(
            name: "LookAtMyQuantApp",
            targets: ["LookAtMyQuantApp"]
        ),
    ],
    targets: [
        .target(
            name: "LookAtMyQuantCore",
            path: "Sources/LookAtMyQuantCore"
        ),
        .executableTarget(
            name: "LookAtMyQuantApp",
            dependencies: ["LookAtMyQuantCore"],
            path: "Sources/LookAtMyQuantApp"
        ),
        .testTarget(
            name: "LookAtMyQuantCoreTests",
            dependencies: ["LookAtMyQuantCore"],
            path: "Tests/LookAtMyQuantCoreTests"
        ),
    ]
)
