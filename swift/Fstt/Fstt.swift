import CFstt

/// Swift wrapper around the fstt C engine. One instance is not thread-safe: use it from one thread or actor
/// at a time, or create one instance per thread (they share the mapped model file).
public final class Fstt {
    public enum Failure: Error {
        case load(String)
        case transcription
        case vocabulary(String)
    }

    /// Timing of the last transcription, in milliseconds.
    public struct Stats {
        public let total, frontEnd, encoder, decoder: Double
        public let tokens: Int
    }

    public static let sampleRate = Int(FSTT_SAMPLE_RATE)

    fileprivate let handle: OpaquePointer

    /// Loads (memory-maps) a `.fstt` model. Loading is fast; weights are paged in on first use.
    public init(modelPath: String, threads: Int = 8, useSME: Bool = true) throws {
        var err = [CChar](repeating: 0, count: 256)
        guard let h = fstt_load(modelPath, &err, err.count) else {
            throw Failure.load(String(cString: err))
        }
        handle = h
        fstt_set_threads(h, Int32(threads))
        fstt_set_sme(h, useSME ? 1 : 0)
    }

    deinit { fstt_free(handle) }

    /// Room for the text of `samples` of audio: speech stays well under 64 bytes of UTF-8 per second.
    fileprivate static func textCapacity(samples: Int) -> Int { samples / sampleRate * 64 + 4096 }

    /// Transcribes 16 kHz mono float samples in [-1, 1], of any length. Audio longer than 35 s is cut at pauses.
    /// - Parameters:
    ///   - language: ISO 639-1 code such as "en" or "pt", or nil to let the model detect it.
    ///   - clean: true drops fillers, false starts and repetitions; false gives a verbatim transcript.
    ///   Parakeet models ignore both.
    public func transcribe(_ samples: [Float], language: String? = nil, clean: Bool = true) throws -> String {
        var out = [CChar](repeating: 0, count: Self.textCapacity(samples: samples.count))
        let n = samples.withUnsafeBufferPointer { pcm in
            fstt_transcribe(handle, pcm.baseAddress, Int32(pcm.count), language, clean ? 1 : 0, &out, out.count)
        }
        guard n >= 0 else { throw Failure.transcription }
        return String(cString: out)
    }

    /// Names, terms and phrases to prefer when the audio is close to them, written as they should appear. Each one
    /// is matched as a whole: it changes the text only where the complete phrase fits.
    /// - Parameter boost: how strongly to prefer them; the default suits most lists. Raise it for a word the model
    ///   keeps missing, lower it if a phrase shows up where it was not said.
    public func setVocabulary(_ phrases: [String], boost: Float = Float(FSTT_DEFAULT_BOOST)) throws {
        fstt_vocab_clear(handle)
        for p in phrases { try addVocabulary(p, boost: boost) }
    }

    /// Adds one phrase to the vocabulary, with its own boost.
    public func addVocabulary(_ phrase: String, boost: Float = Float(FSTT_DEFAULT_BOOST)) throws {
        guard fstt_vocab_add(handle, phrase, boost) == 0 else { throw Failure.vocabulary(phrase) }
    }

    /// Starts a live dictation. Feed audio while it is recorded, call `preview()` while recording and `transcribe()`
    /// once at the end; see `Stream`.
    public func startStream(language: String? = nil, clean: Bool = true) throws -> Stream {
        try Stream(engine: self, language: language, clean: clean)
    }

    /// Keeps the worker threads busy for about `milliseconds` so the CPU clocks ramp up. Apple Silicon needs about
    /// 40 ms of load after idle. Call it when a transcription is about to start.
    public func warm(milliseconds: Double = 40) { fstt_warm(handle, milliseconds) }

    public var threads: Int = 8 {
        didSet { fstt_set_threads(handle, Int32(threads)) }
    }

    public var lastStats: Stats {
        let s = fstt_last_stats(handle)!.pointee
        return Stats(total: s.total_ms, frontEnd: s.mel_ms + s.sub_ms, encoder: s.enc_ms, decoder: s.xkv_ms + s.dec_ms,
                     tokens: Int(s.n_tokens))
    }

    /// Model shape, weight type and kernels in use.
    public var info: String { String(cString: fstt_info(handle)) }
}

extension Fstt {
    /// A live dictation. Every result is exactly what `Fstt.transcribe` returns for all the audio fed so far, and each
    /// result makes the next one faster with Cohere Transcribe. Uses its engine: do not run other transcriptions on
    /// that engine at the same time.
    public final class Stream {
        private let engine: Fstt
        private let stream: OpaquePointer
        private var samplesFed = 0

        fileprivate init(engine: Fstt, language: String?, clean: Bool) throws {
            guard let s = fstt_stream_start(engine.handle, language, clean ? 1 : 0) else { throw Failure.transcription }
            self.engine = engine
            stream = s
        }

        deinit { fstt_stream_free(stream) }

        /// Appends 16 kHz mono float samples in [-1, 1]. Only copies them; `transcribe()` does the work.
        public func feed(_ samples: [Float]) throws {
            let r = samples.withUnsafeBufferPointer { fstt_stream_feed(stream, $0.baseAddress, Int32($0.count)) }
            guard r == 0 else { throw Failure.transcription }
            samplesFed += samples.count
        }

        /// Threads for `preview()`, at most the engine's. 0 (the default) means half of the engine's threads: previews
        /// take a little longer and use much less CPU.
        public var previewThreads = 0 {
            didSet { fstt_stream_set_preview_threads(stream, Int32(previewThreads)) }
        }

        /// Transcribes all the audio fed so far on every thread of the engine.
        public func transcribe() throws -> String { try run(fstt_stream_transcribe) }

        /// Transcribes all the audio fed so far on the preview threads. Returns the last result again, without work,
        /// when no audio arrived since.
        public func preview() throws -> String { try run(fstt_stream_preview) }

        private func run(_ fn: (OpaquePointer?, UnsafeMutablePointer<CChar>?, Int) -> Int32) throws -> String {
            var out = [CChar](repeating: 0, count: Fstt.textCapacity(samples: samplesFed))
            guard fn(stream, &out, out.count) >= 0 else { throw Failure.transcription }
            return String(cString: out)
        }
    }
}
