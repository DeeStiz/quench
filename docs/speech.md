# A spoken reply to a WAV file

On an Apple Silicon Mac, `quench-speech` reads one utterance, prints the complete reply and writes it in an installed macOS voice. The input can be mono or stereo PCM16 WAV, 8–96 kHz, up to 30 seconds and 16 MiB. Choose a new output filename for each run. The command never opens the microphone or plays audio automatically.

## Run

```sh
make build/quench-speech
# Use the existing local chat server with Gemma registered on port 8090.
build/quench-speech --gemma question.wav gemma-answer.wav
# Or run the prepared Fish checkpoint directly on the CPU.
FISH="$HOME/models/realtime1-mini-thinker-quench-q4"
build/quench-speech --fish "$FISH" question.wav fish-answer.wav
afplay fish-answer.wav
```

An optional final argument gives the model a task, for example `'Summarize what the speaker asks in one short English sentence.'` Without it the model is asked to respond in one short sentence. Both paths accept audio directly. There is no transcription model in between. A failed or incomplete reply should produce a diagnostic instead of spoken markup. Output is mono PCM16 at the voice's sample rate.

`--gemma` uses the [local server](server.md#gemma-4-chat) and can switch its active model. `--fish` runs independently of the server. It uses Accelerate and ARM SIMD on the CPU and shares the Mac's memory with other applications. Fish is a standalone speech CLI path. It has no server registration, OpenCode entry, microphone streaming, turn detector, interruption handling or tool execution.

## Prepare Fish Realtime1-Mini-Thinker

Read the [Fish model card](https://huggingface.co/fishaudio/realtime1-mini-thinker) and [weight license](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/ef956067ef3ec89fc59d9391719b5472854d8a59/LICENSE) before downloading. The weights do not ship with Quench. The [converter](../tools/fish_pack.py) needs Python 3.15, NumPy and curl. It downloads about 72.36 GB and writes about 24.37 GB. Allow 32 GB free. It streams the source through memory, verifies each source shard's SHA-256 against its pinned Hugging Face LFS digest and saves a local checksum for resuming.

```sh
FISH="$HOME/models/realtime1-mini-thinker-quench-q4"
python3.15 tools/fish_pack.py "$FISH"
build/quench-speech --check "$FISH"
```

Use an empty directory. Rerun the same command after an interruption to verify completed shards and retry unfinished ones. To check the encoder separately, use `--audio-only` on the converter, then `build/quench-speech --encoder "$FISH" question.wav`. This fetches the final shard, which also holds the language head. The complete conversion can resume from there. The loader expects Quench's group-64 conversion, so pointing the CLI at the source BF16 directory will fail.

## Execution and limits

- The [pinned checkpoint](https://huggingface.co/fishaudio/realtime1-mini-thinker/tree/ef956067ef3ec89fc59d9391719b5472854d8a59) uses `fish_omni` schema 1. The [reader](../src/fish_model.c) maps the weight files, checks the configuration and tensor layout and uses the checkpoint's ByteLevel tokenizer. It keeps the audio encoder, dense matrices, router, shared experts and output head in BF16. Each 64-value routed expert group contains FP16 scale and minimum followed by 32 bytes of paired 4-bit codes, low nibble first. The one-layer MTP head is omitted.
- The [audio path](../src/fish_audio.c) takes raw samples at 16 kHz, computes non-centered 400-sample periodic Hann frames at a 160-sample hop, and uses 128 Slaney mel bins. It uses the fixed log floor from Fish's [companion frontend](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/86d58f08907d3c9f304eff936109f586516fb2d2/audio_mel.py) as an assumption. Three strided convolutions yield 13 vectors per second, rounding the last block up with silence. A 32-layer causal encoder attends to the current token and up to 255 earlier tokens. Its projection yields 2,048 channels.
- The [text path](../src/fish_text.c) inserts those vectors at audio pad positions between the Fish delimiters. It runs 30 Gated DeltaNet layers and 10 gated grouped-query attention layers with eight of 256 experts and one shared expert per layer. Recurrent state and KV use FP32. This first reference path uses greedy decoding and a closed thinking block, with 1,024 total positions including a 256-token reply budget. It rebuilds state on every invocation.
- The upstream card describes 262,144 positions, optional three-token MTP, thinking, structured calls and different sampling defaults for offline and live use. Those features are outside this path. Fish's [full voice agent](https://github.com/fishaudio/fish-realtime) adds turn detection and speech synthesis. The [macOS bridge](../src/speech_main.m) uses a system voice for the latter. No realtime latency or upstream numerical parity is claimed.

## Verification

`make speech-test` runs CPU checks for audio features, attention, projections, Q4 packing, corrupt downloads and CLI error handling. `make portable-test` covers inventory and shared model-free checks. To try the same [public sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav) used in the Gemma tests, run the following after preparing Fish.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav -o build/jfk.wav
build/quench-speech --encoder "$FISH" build/jfk.wav
build/quench-speech --fish "$FISH" build/jfk.wav build/fish-reply.wav \
  'Summarize what the speaker asks in one short English sentence.'
```

Check the actual answer against the recording. Nonzero audio vectors, a well-formed WAV and a successful process exit alone cannot establish speech understanding.

### December 14 local check

On the 48 GiB M5 Max the 11-second WAV (SHA-256 `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`) produced 143 × 2,048 encoder features with RMS 0.3760756. Given the summary prompt above, the Fish reply correctly contrasted serving the country with expecting the country to serve the individual. The system voice produced 133,898 frames at 22,050 Hz (6.07 seconds, overall RMS 0.167). The Gemma client also produced an on-topic reply and a 5.41-second WAV. These are single-clip checks. The first cold Fish CPU run took roughly two minutes for the complete turn. Layer-ordered prefill now prints progress every ten layers to stderr.
