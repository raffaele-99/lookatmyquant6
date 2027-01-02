// swift-tools-version: 6.0
import PackageDescription

let objcCxxSettings: [CXXSetting] = [
    .unsafeFlags(["-O3", "-fobjc-arc", "-std=c++20"]),
]

let cSettings: [CSetting] = [
    .unsafeFlags(["-O3"]),
]

let metalLinkerSettings: [LinkerSetting] = [
    .linkedFramework("Metal"),
    .linkedFramework("Foundation"),
    .linkedFramework("IOSurface"),
    .linkedLibrary("c++"),
]

let package = Package(
    name: "Anvil",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "AnvilCore",
            targets: ["AnvilCore"]
        ),
        .library(
            name: "AnvilEngine",
            targets: ["AnvilEngine"]
        ),
        .library(
            name: "AnvilServer",
            targets: ["AnvilServer"]
        ),
        .executable(
            name: "anvil",
            targets: ["AnvilCLI"]
        ),
        .executable(
            name: "AnvilApp",
            targets: ["AnvilApp"]
        ),
    ],
    targets: [
        .target(
            name: "CAnvilMetalCore",
            path: "Sources/CAnvilMetalCore",
            resources: [
                .copy("Shaders"),
            ],
            publicHeadersPath: "include",
            cSettings: cSettings,
            cxxSettings: objcCxxSettings,
            linkerSettings: metalLinkerSettings
        ),
        .target(
            name: "CAnvilGlimmer",
            dependencies: ["CAnvilMetalCore"],
            path: "Sources/CAnvilGlimmer",
            resources: [
                .copy("Shaders"),
            ],
            publicHeadersPath: "include",
            cSettings: cSettings,
            cxxSettings: objcCxxSettings,
            linkerSettings: metalLinkerSettings
        ),
        .target(
            name: "CAnvilQwen4",
            dependencies: ["CAnvilMetalCore"],
            path: "Sources/CAnvilQwen4",
            resources: [
                .copy("Shaders"),
            ],
            publicHeadersPath: "include",
            cSettings: cSettings,
            cxxSettings: objcCxxSettings,
            linkerSettings: metalLinkerSettings
        ),
        .target(
            name: "CAnvilMistral5",
            dependencies: ["CAnvilMetalCore"],
            path: "Sources/CAnvilMistral5",
            resources: [
                .copy("Shaders"),
            ],
            publicHeadersPath: "include",
            cSettings: cSettings,
            cxxSettings: objcCxxSettings,
            linkerSettings: metalLinkerSettings
        ),
        .target(
            name: "AnvilCore",
            path: "Sources/AnvilCore"
        ),
        .target(
            name: "AnvilEngine",
            dependencies: [
                "AnvilCore",
                "CAnvilMetalCore",
                "CAnvilGlimmer",
                "CAnvilQwen4",
                "CAnvilMistral5",
            ],
            path: "Sources/AnvilEngine"
        ),
        .target(
            name: "AnvilServer",
            dependencies: [
                "AnvilCore",
                "AnvilEngine",
            ],
            path: "Sources/AnvilServer"
        ),
        .executableTarget(
            name: "AnvilCLI",
            dependencies: [
                "AnvilCore",
                "AnvilEngine",
                "AnvilServer",
            ],
            path: "Sources/AnvilCLI"
        ),
        .executableTarget(
            name: "AnvilApp",
            dependencies: [
                "AnvilCore",
                "AnvilEngine",
                "AnvilServer",
            ],
            path: "Sources/AnvilApp",
            resources: [
                .copy("Design/AnvilMetalStage.metal"),
            ]
        ),
        .testTarget(
            name: "AnvilAppTests",
            dependencies: ["AnvilApp", "AnvilCore"],
            path: "Tests/AnvilAppTests"
        ),
        .testTarget(
            name: "AnvilCoreTests",
            dependencies: ["AnvilCore"],
            path: "Tests/AnvilCoreTests"
        ),
        .testTarget(
            name: "AnvilEngineTests",
            dependencies: ["AnvilEngine", "AnvilCore"],
            path: "Tests/AnvilEngineTests"
        ),
        .testTarget(
            name: "AnvilServerTests",
            dependencies: ["AnvilServer", "AnvilEngine", "AnvilCore"],
            path: "Tests/AnvilServerTests"
        ),
    ],
    swiftLanguageModes: [.v6],
    cxxLanguageStandard: .cxx20
)
