To use the iOS binding in Xcode, use the workflow artifact `kenlm-mobile-ios`.

1. Download the artifact from GitHub Actions.

It should contain:

```text
KenLMMobile.xcframework
Sources/KenLM.swift
include/kenlm_mobile.h
```

2. Add the XCFramework to Xcode.

Drag `KenLMMobile.xcframework` into your app project. In the dialog, enable:

```text
Copy items if needed
Add to target
```

Then check:

`Target -> General -> Frameworks, Libraries, and Embedded Content`

It should show `KenLMMobile.xcframework`.

3. Add the Swift wrapper.

Drag `Sources/KenLM.swift` into your app target.

4. Expose the C header to Swift.

Create or update your app bridging header, for example:

```objc
#import "kenlm_mobile.h"
```

Then set:

`Target -> Build Settings -> Objective-C Bridging Header`

to the bridging header path, for example:

```text
YourApp/YourApp-Bridging-Header.h
```

Also make sure Xcode can find the header:

`Target -> Build Settings -> Header Search Paths`

Add the folder containing `kenlm_mobile.h`.

5. Add a KenLM model file.

Add your `.arpa` or binary KenLM model to the app bundle. Then load it:

```swift
let url = Bundle.main.url(forResource: "model", withExtension: "arpa")!
let model = try KenLMModel(path: url.path)

let score = try model.score("hello world")
```

For CTC ASR output:

```swift
let result = try model.decodeCtc(
    emissions: logProbs,
    timeSteps: frameCount,
    labels: labels,
    wordDelimiter: "|",
    config: KenLMCtcConfig(
        blankIndex: 0,
        beamWidth: 32,
        lmWeight: 0.5
    )
)

print(result.text)
```

For SentencePiece or BPE pieces, which mark the start of a word with a prefix
such as `"▁"`, pass that prefix as `wordDelimiter`: a label that starts with it
ends the previous word and starts a new one with the rest of the label. Pass
`""` for labels the language model should not see, such as language tags.

`emissions` must be a flat `[Float]` of log probabilities with shape:

```text
timeSteps * labels.count
```

row-major order: all label log-probs for frame 0, then frame 1, etc.
