## 0.10.1

- No changes. Released together with `executorch_flutter` 0.10.1.

## 0.10.0

### Changed

- Upgraded to ExecuTorch 1.7.0. Re-export models with ExecuTorch 1.7.0. Inputs
  that are larger than the size a model was exported for, or laid out in an
  incompatible way, now fail with an error on every dimension, and integer
  floor division and modulo of negative numbers now round as in Python.
- Half-precision (FP16) models on Vulkan give slightly different outputs than
  with 1.6.0, because ExecuTorch now rounds more in FP16 there. In our tests on
  photos, MobileNet's top prediction agreed with the CPU about as often as before.

### Fixed

- `ExecuTorchLLM`: a prompt no longer fails to prefill when the model's
  `forward` accepts fewer tokens at once than its `get_max_seq_len`. It is now
  split into chunks that fit.
- `ExecuTorchLLM`: models that mix sliding-window and full attention, and say so
  in their metadata, now stop at the context limit instead of writing past it.

## 0.9.1

### Added

- `validateGenConfig(config)` returns why a `GenConfig` can't be used, or
  null. `ExecuTorchLLM.generate` runs it first on every platform.

### Changed

- `ExecuTorchLLM.load` loads the model before it returns, on a helper
  isolate, so `isLoaded` is true once it has, and a model that can't run
  fails at load (with `ExecuTorchModelException`, or
  `ExecuTorchMemoryException` when memory runs out) instead of on the first
  `generate`.
- `generate` checks `GenConfig` before any output: a temperature outside
  `[0, 1]` (the range the runner accepts, now stated in the docs), a
  `maxNewTokens` or `seqLen` of 0, below -1 or beyond 32 bits, or a
  `numBos`/`numEos` outside 0–127 fails at once with
  `ExecuTorchValidationException`.
- `reset()` during a generation now applies when the generation ends instead
  of blocking the calling isolate until then.

### Fixed

- `ExecuTorchLLM.generate` no longer fails with a `FormatException` when a
  token ends partway through a multi-byte character, which byte-level
  tokenizers do for emoji and many non-Latin scripts. Such characters now
  arrive whole, in the piece that completes them.
- Cancelling a generation, calling `stop()`, or disposing while the prompt is
  still being processed now stops it. Before, the runner cleared the stop
  request when generation began and produced up to `maxNewTokens` tokens
  anyway, and `dispose()` waited for all of them.

## 0.9.0

### Changed

- Upgraded to ExecuTorch 1.6.0 (skipping 1.5.1).

### Fixed

- Builds with Xcode 27 no longer fail with "The macOS deployment target
  'MACOSX_DEPLOYMENT_TARGET' is set to 11.0, but the range of supported
  deployment target versions is 12.0 to …". The native library's Apple
  deployment target was fixed at macOS 11.0 (14.0 with MLX) and iOS 13.0,
  below what Xcode 27 accepts (macOS 12.0, iOS 15.0), so every iOS build and
  every macOS build without MLX failed. It now rises to the lowest target the
  installed SDK supports; older Xcode versions keep the previous targets.

## 0.8.0

### Changed

- Upgraded to ExecuTorch 1.5.0 (skipping 1.4.1).

### Fixed

- Turning `llm: true` back off now takes effect on the next build. The setting
  was only ever passed to the native build when on, so a previously configured
  build kept it cached and went on requesting an `-llm` prebuilt — which fails
  with "No pre-built binary published" for backend combinations that have no
  LLM variant, such as `xnnpack` + `metal`. Until now the only way out was
  `flutter clean`. Switching from `build_mode: "local"` back to `"prebuilt"`
  had the same problem and is fixed the same way.

## 0.7.2

### Fixed

- macOS builds no longer fail with a 404 on a `macos-x86_64-...-metal`
  prebuilt. Metal was enabled by default for all of macOS, but it builds
  against PyTorch, which ships no macOS x86_64 wheels — so it is
  Apple-Silicon only and no Intel artifact exists. Since a universal macOS
  build compiles an x86_64 slice too, this broke Apple-Silicon developers who
  never asked for Intel support. Metal is now gated on arm64, and each slice
  gets the backends it can actually run.
  Thanks @dariyooo ([#53](https://github.com/abdelaziz-mahdy/executorch_flutter/issues/53)).
- A missing prebuilt now says which backend combination was requested and why
  it does not exist, instead of reading like a network failure. The suggested
  `build_mode: "source"` fallback also named `executorch_flutter:`, a key
  rejected since 0.6.0, so following it produced a second error.

## 0.7.1

### Fixed

- macOS Vulkan builds no longer fail with `install_name_tool: ... larger
  updated load commands do not fit`. The bundled `libMoltenVK.dylib` was
  copied from Homebrew, which links it without room to grow its install name,
  so relocating it into an app was impossible. It is now linked from
  MoltenVK's own static library with that headroom reserved, and the build
  refuses to package any bundled library lacking it.
  Thanks @dariyooo ([#51](https://github.com/abdelaziz-mahdy/executorch_flutter/issues/51)).
  - macOS Vulkan variants now require **macOS 12+**, the floor MoltenVK 1.4.x
    is compiled against. Other variants keep their macOS 11 target.

## 0.7.0

### Added

- `Tokenizer` turns text into token ids and back, without a model attached.
  Encoder models — embeddings, classification, retrieval — feed token ids to
  `forward()` and have no generation loop to borrow one from, so until now
  there was no way to tokenize for them. Supports HuggingFace `tokenizer.json`
  built on BPE, SentencePiece, TikToken and llama2.c, detected automatically.
  Thanks @dariyooo ([#45](https://github.com/abdelaziz-mahdy/executorch_flutter/issues/45)).
  - WordPiece/BERT-family tokenizers are **not** supported: the ExecuTorch
    reader is BPE-only and implements no `BertNormalizer`, which rules out
    BERT, DistilBERT, MiniLM and most sentence-transformers models. Passing one
    raises an error naming the specific reason rather than a generic parse
    failure.
  - Not available on Web, which has no `dart:ffi`.

### Changed

- Upgraded to ExecuTorch 1.4.0.

## 0.6.2

### Fixed

- Dependency constraints held `hooks`, `native_toolchain_cmake`, and
  `code_assets` back from their latest releases. Widened, which also recovers
  the pub.dev points lost for out-of-date dependencies.

## 0.6.1

### Fixed

- The example shown on pub.dev now leads with how to use the package —
  loading a model, running it, and disposing it — instead of notes that only
  apply inside this repository.

## 0.6.0

### Added

- First release. Pure-Dart ExecuTorch inference over dart:ffi, extracted from
  `executorch_flutter` so Dart servers and command-line programs can run models
  without a Flutter SDK. Owns the native build hook and the prebuilt binary
  download.
- `executorch_dart_shared.dart` (the ffi-free half of the public API) and the
  `ExecutorchManagerBase` class are now part of the public API surface. Both
  exist so `executorch_flutter`'s web implementation can build on this
  package without reaching into its private internals, and are expected to
  stay stable like the rest of the public API.
