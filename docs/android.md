To use the Android binding, download `kenlm-android-VERSION.zip` from the GitHub
releases, or the `kenlm-mobile-android` artifact of the Mobile Bindings workflow.

It should contain something like:

```text
jniLibs/arm64-v8a/libkenlm_mobile.so
jniLibs/armeabi-v7a/libkenlm_mobile.so
jniLibs/x86/libkenlm_mobile.so
jniLibs/x86_64/libkenlm_mobile.so
kotlin/KenlmModel.kt
include/kenlm_mobile.h
```

1. Copy native libraries into your Android app:

```text
app/src/main/jniLibs/arm64-v8a/libkenlm_mobile.so
app/src/main/jniLibs/armeabi-v7a/libkenlm_mobile.so
app/src/main/jniLibs/x86/libkenlm_mobile.so
app/src/main/jniLibs/x86_64/libkenlm_mobile.so
```

2. Copy the Kotlin wrapper into your source tree:

```text
app/src/main/java/com/rustedbytes/kenlm/KenlmModel.kt
```

3. Add your KenLM model file.

Put your `.arpa` or binary model in assets:

```text
app/src/main/assets/model.arpa
```

Android native code needs a filesystem path, so copy the asset to internal storage before loading:

```kotlin
fun copyAssetToFile(context: Context, assetName: String): File {
    val outFile = File(context.filesDir, assetName)
    if (!outFile.exists()) {
        context.assets.open(assetName).use { input ->
            outFile.outputStream().use { output ->
                input.copyTo(output)
            }
        }
    }
    return outFile
}
```

4. Load and score:

```kotlin
val modelFile = copyAssetToFile(context, "model.arpa")

KenlmModel(modelFile.absolutePath).use { model ->
    val score = model.score("hello world")
    val ppl = model.perplexity("hello world")
}
```

5. Use with CTC ASR output:

```kotlin
val result = model.decodeCtc(
    emissions = logProbs,
    timeSteps = frameCount,
    labels = labels,
    wordDelimiter = "|",
    config = CtcConfig(
        blankIndex = 0,
        beamWidth = 32,
        lmWeight = 0.5f,
    ),
)

Log.d("ASR", result.text)
```

`emissions` must be a flat `FloatArray` of log probabilities:

```text
timeSteps * labels.size
```

row-major order:

```text
frame0_label0, frame0_label1, ...
frame1_label0, frame1_label1, ...
```

The `labels` array must match your CTC model output indices exactly. For example:

```kotlin
val labels = arrayOf("<blank>", "a", "b", "c", "|")
```

`wordDelimiter` is the label that marks word boundaries, commonly `"|"` or `" "`.

Models with SentencePiece or BPE pieces mark the start of a word inside the
pieces instead, such as `"▁word"`. Pass that marker as `wordDelimiter`: a label
that starts with it ends the previous word and starts a new one with the rest
of the label. Labels the language model should not see, such as language tags,
can be passed as `""`; the text of the labels must match the words of the
language model (case, punctuation).

```kotlin
val labels = arrayOf("<pad>", "▁при", "віт", "▁", "!")
model.decodeCtc(logProbs, frameCount, labels, wordDelimiter = "▁")
```
