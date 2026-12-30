import CoreGraphics
import Foundation

guard CommandLine.arguments.count == 2, let processID = Int32(CommandLine.arguments[1]) else {
    fputs("usage: smoke-release-macos.swift <pid>\n", stderr)
    exit(2)
}

let deadline = Date().addingTimeInterval(30)
while Date() < deadline {
    let windows = CGWindowListCopyWindowInfo(.optionOnScreenOnly, kCGNullWindowID) as? [[String: Any]] ?? []
    for window in windows {
        guard
            let ownerValue = window[kCGWindowOwnerPID as String] as? NSNumber,
            ownerValue.int32Value == processID,
            let layerValue = window[kCGWindowLayer as String] as? NSNumber,
            layerValue.intValue == 0,
            let bounds = window[kCGWindowBounds as String] as? [String: Any],
            let widthValue = bounds["Width"] as? NSNumber,
            let heightValue = bounds["Height"] as? NSNumber,
            widthValue.doubleValue >= 850,
            heightValue.doubleValue >= 500
        else { continue }
        let title = window[kCGWindowName as String] as? String ?? "(untitled)"
        print("PASS visible Zeedle window: \(title) \(widthValue.intValue)x\(heightValue.intValue)")
        exit(0)
    }
    Thread.sleep(forTimeInterval: 0.25)
}

fputs("No visible Zeedle window appeared within 30 seconds\n", stderr)
exit(1)
