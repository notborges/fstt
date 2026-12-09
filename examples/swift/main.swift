// Transcribe any audio file AVFoundation can read (wav, m4a, mp3, ...) with the Swift API.
//   swift run -c release fstt-swift-example models/cohere-nano.q8.fstt clip.m4a [language]
import AVFoundation
import Foundation
import Fstt

/// Reads an audio file and converts it to 16 kHz mono float samples.
func loadSamples(_ url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url)
    let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(Fstt.sampleRate), channels: 1,
                               interleaved: false)!
    let converter = AVAudioConverter(from: file.processingFormat, to: target)!
    let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
    try file.read(into: input)
    let ratio = target.sampleRate / file.processingFormat.sampleRate
    let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: AVAudioFrameCount(Double(input.frameLength) * ratio) + 1024)!
    var fed = false
    var error: NSError?
    converter.convert(to: output, error: &error) { _, status in
        if fed { status.pointee = .endOfStream; return nil }
        fed = true
        status.pointee = .haveData
        return input
    }
    if let error { throw error }
    return Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    print("usage: fstt-swift-example model.fstt audio-file [language]")
    exit(1)
}
do {
    let engine = try Fstt(modelPath: args[1], threads: 8)
    let samples = try loadSamples(URL(fileURLWithPath: args[2]))
    let text = try engine.transcribe(samples, language: args.count > 3 ? args[3] : nil)
    print(text)
    let s = engine.lastStats
    FileHandle.standardError.write("\(engine.info)\n\(String(format: "%.1f ms (encoder %.1f, decoder %.1f), %d tokens", s.total, s.encoder, s.decoder, s.tokens))\n".data(using: .utf8)!)
} catch {
    FileHandle.standardError.write("error: \(error)\n".data(using: .utf8)!)
    exit(1)
}
