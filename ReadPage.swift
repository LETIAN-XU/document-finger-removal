import Foundation
import Vision
let image = FileHandle.standardInput.readDataToEndOfFile()
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["zh-Hans","en-US"]
request.usesLanguageCorrection = true
request.minimumTextHeight = 0.008
try VNImageRequestHandler(data:image, options:[:]).perform([request])
let items = (request.results ?? []).compactMap { ob -> [String:Any]? in
    guard let candidate = ob.topCandidates(1).first else { return nil }
    let b = ob.boundingBox
    return ["text":candidate.string, "box":[b.minX, 1-b.maxY, b.width,b.height]]
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject:items))
