// swift-tools-version:5.9
// Depend on "Fstt" for the Swift API or "CFstt" for the C API. Model files are not bundled; see README.md.
import PackageDescription

let package = Package(
    name: "fstt",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "Fstt", targets: ["Fstt"]),
        .library(name: "CFstt", targets: ["CFstt"]),
    ],
    targets: [
        .target(
            name: "CFstt",
            path: "src",
            publicHeadersPath: "include",
            cSettings: [.define("ACCELERATE_NEW_LAPACK"), .headerSearchPath("core"), .headerSearchPath("stt")],
            linkerSettings: [.linkedFramework("Accelerate")]
        ),
        .target(name: "Fstt", dependencies: ["CFstt"], path: "swift/Fstt"),
        .executableTarget(name: "fstt-swift-example", dependencies: ["Fstt"], path: "examples/swift"),
    ]
)
