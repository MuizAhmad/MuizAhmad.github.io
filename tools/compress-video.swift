// Makes a small copy of a video for the site. Uses only what macOS has built in, and leaves out metadata such as location.
// Usage: swift tools/compress-video.swift <in> <out.mp4> <width> <kbps> [cover=from,to,height ...] [mute=from,to ...]
//   cover  paints the top of the picture black between two times (seconds); height is a share of the picture, 0 to 1
//   mute   silences the sound between two times (seconds)
// Example: swift tools/compress-video.swift content/videos/robotic-end-effector/ordering_system_demo.mp4 public/videos/robotic-end-effector.mp4 1280 600
import AVFoundation
import CoreImage

let args = CommandLine.arguments
guard args.count >= 5, let width = Double(args[3]), let kbps = Double(args[4]) else {
  print("Usage: swift tools/compress-video.swift <in> <out.mp4> <width> <kbps> [cover=from,to,height] [mute=from,to]")
  exit(1)
}
let options = args.dropFirst(5).map { $0.split(separator: "=") }
func values(_ name: String) -> [[Double]] {
  options.filter { $0[0] == name }.map { $0[1].split(separator: ",").map { Double($0)! } }
}
let covers = values("cover"), mutes = values("mute")

let asset = AVURLAsset(url: URL(fileURLWithPath: args[1]))
let out = URL(fileURLWithPath: args[2])
try? FileManager.default.removeItem(at: out)
let picture = try await asset.loadTracks(withMediaType: .video)[0]
let sound = try await asset.loadTracks(withMediaType: .audio).first
let (natural, turn) = try await picture.load(.naturalSize, .preferredTransform)
let shown = CGRect(origin: .zero, size: natural).applying(turn)
let scale = width / abs(shown.width)
let size = CGSize(width: width, height: (abs(shown.height) * scale / 2).rounded() * 2)

let frames = try await AVMutableVideoComposition.videoComposition(with: asset) { request in
  let t = request.compositionTime.seconds
  var image = request.sourceImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale), highQualityDownsample: true)
  for c in covers where t >= c[0] && t < c[1] {
    // Core Image counts from the bottom.
    let bar = CGRect(x: 0, y: size.height * (1 - c[2]), width: size.width, height: size.height * c[2])
    image = CIImage(color: .black).cropped(to: bar).composited(over: image)
  }
  request.finish(with: image.cropped(to: CGRect(origin: .zero, size: size)), context: nil)
}
frames.renderSize = size
frames.frameDuration = CMTime(value: 1, timescale: 30)

let reader = try AVAssetReader(asset: asset), writer = try AVAssetWriter(outputURL: out, fileType: .mp4)
writer.directoryForTemporaryFiles = FileManager.default.temporaryDirectory
writer.shouldOptimizeForNetworkUse = true   // starts playing before it has all arrived
writer.metadata = []

let videoOut = AVAssetReaderVideoCompositionOutput(videoTracks: [picture], videoSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
videoOut.videoComposition = frames
let videoIn = AVAssetWriterInput(mediaType: .video, outputSettings: [
  AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: size.width, AVVideoHeightKey: size.height,
  AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: kbps * 1000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel, AVVideoMaxKeyFrameIntervalDurationKey: 4],
])
reader.add(videoOut)
writer.add(videoIn)
var lanes: [(AVAssetReaderOutput, AVAssetWriterInput)] = [(videoOut, videoIn)]
if let sound {
  let mix = AVMutableAudioMix(), volume = AVMutableAudioMixInputParameters(track: sound)
  let at = { (s: Double) in CMTime(seconds: s, preferredTimescale: 44100) }
  for m in mutes {
    volume.setVolumeRamp(fromStartVolume: 1, toEndVolume: 0, timeRange: CMTimeRange(start: at(m[0] - 0.03), end: at(m[0])))
    volume.setVolumeRamp(fromStartVolume: 0, toEndVolume: 1, timeRange: CMTimeRange(start: at(m[1]), end: at(m[1] + 0.03)))
  }
  mix.inputParameters = [volume]
  let audioOut = AVAssetReaderAudioMixOutput(audioTracks: [sound], audioSettings: nil)
  audioOut.audioMix = mix
  let audioIn = AVAssetWriterInput(mediaType: .audio, outputSettings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVNumberOfChannelsKey: 1, AVSampleRateKey: 44100, AVEncoderBitRateKey: 80000])
  reader.add(audioOut)
  writer.add(audioIn)
  lanes.append((audioOut, audioIn))
}
guard reader.startReading(), writer.startWriting() else { fatalError("\(String(describing: reader.error ?? writer.error))") }
writer.startSession(atSourceTime: .zero)
let group = DispatchGroup()
for (i, (from, to)) in lanes.enumerated() {
  group.enter()
  var done = false
  to.requestMediaDataWhenReady(on: DispatchQueue(label: "lane\(i)")) {
    while to.isReadyForMoreMediaData && !done {
      if let sample = from.copyNextSampleBuffer() { to.append(sample) } else { done = true; to.markAsFinished(); group.leave() }
    }
  }
}
await withCheckedContinuation { next in group.notify(queue: .global()) { next.resume() } }
await writer.finishWriting()
guard reader.status == .completed, writer.status == .completed else { fatalError("\(String(describing: reader.error ?? writer.error))") }
let bytes = try FileManager.default.attributesOfItem(atPath: out.path)[.size] as! Int
print(String(format: "%@  %.0fx%.0f  %.1f MB", args[2], size.width, size.height, Double(bytes) / 1e6))
