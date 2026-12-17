#!/bin/zsh
# Qwen3-TTS in one test server beside the Qwen4 primary (docs/qwen3-tts.md,
# stage d). GPU: run only as
#   quench-build gpu --consumers-paused -- tests/qwen3_tts_server_test.sh
# from a checkout with make all build/stages.metallib build/quench_voice_lane.dylib
# build/quench_image_lane.dylib. Prints timings; exits non-zero on any failed request.
set -u
cd "${0:a:h}/.."
M=${QUENCH_MODELS:-$HOME/.quench/models}
QT=${QT_MODEL:-$HOME/models/Qwen3-TTS-12Hz-1.7B-Base}
VOICE=${QT_VOICE:-$HOME/.quench/voices/default.wav}
P=${QT_PORT:-8091}
B=http://127.0.0.1:$P
OUT=build/qwen3_tts_server
PRIMARY=Qwen4-35B-A3B-abliterated-oQ4-mtp
rm -rf $OUT; mkdir -p $OUT
sysctl vm.swapusage > $OUT/swap_before.txt
build/quench-server $M/$PRIMARY --host 127.0.0.1 --port $P --model-name $PRIMARY \
  --kv-cache bf16 --capacity 131072 --park-gib 2 --dflash $M/Qwen4-35B-A3B-Dflash2 --chunk 2048 \
  --early-prefix-mark --compact-opencode-tools --cache-tokenizers \
  --alt-model $M/gemma-4-12B-it-4bit \
  --image-model flux2-klein=$M/FLUX.2-klein-4B \
  --decision-model decision=$M/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --tts-model qwen3-tts=$QT --tts-voice $VOICE \
  --tts-model supertonic=$M/supertonic-2-quench --asr-model qwen3-asr=$M/qwen3-asr-0.6b-onnx-int4 \
  > $OUT/server.log 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null; sleep 2; kill -9 $SPID 2>/dev/null' EXIT INT TERM
for i in {1..240}; do
  curl -sf $B/health >/dev/null 2>&1 && break
  kill -0 $SPID 2>/dev/null || { echo "server exited"; tail -20 $OUT/server.log; exit 1; }
  sleep 1
done
now() { perl -MTime::HiRes=time -e 'printf "%.2f", time'; }
T0=$(now)
rel() { echo "$1 - $T0" | bc; }
# Background requests run in subshells, so failures go to a file.
check() { [[ $1 == 200 ]] || echo "$1" >> $OUT/failures; }
speak() { # tag text [model]
  local a=$(now) code
  code=$(curl -s -o $OUT/$1.wav -w '%{http_code}' $B/v1/audio/speech -H 'content-type: application/json' \
    -d "$(jq -n --arg t "$2" --arg m "${3:-qwen3-tts}" '{model:$m,input:$t,voice:"alloy"}')")
  check $code
  echo "speak $1: http $code, +$(rel $a) to +$(rel $(now)), audio $(afinfo $OUT/$1.wav 2>/dev/null | awk '/estimated duration/ {print $3}') s"
}
chat() { # tag model max_tokens prompt
  local a=$(now) code
  code=$(curl -s -o $OUT/$1.json -w '%{http_code}' $B/v1/chat/completions -H 'content-type: application/json' \
    -d "$(jq -n --arg m "$2" --argjson n $3 --arg p "$4" '{model:$m,messages:[{role:"user",content:$p}],max_tokens:$n,temperature:0,reasoning_effort:"none"}')")
  check $code
  echo "chat $1 ($2): http $code, +$(rel $a) to +$(rel $(now)), $(jq -c '.usage.completion_tokens' $OUT/$1.json 2>/dev/null) tokens: $(jq -r '.choices[0].message.content' $OUT/$1.json 2>/dev/null | head -c 60 | tr '\n' ' ')"
}
image() {
  local a=$(now) code
  code=$(curl -s -o $OUT/$1.json -w '%{http_code}' $B/v1/images/generations -H 'content-type: application/json' \
    -d '{"model":"flux2-klein","prompt":"a red bicycle leaning on a brick wall","size":"512x512"}')
  check $code
  echo "image $1: http $code, +$(rel $a) to +$(rel $(now))"
}
decide() {
  local a=$(now) code
  code=$(curl -s -o $OUT/$1.json -w '%{http_code}' $B/v1/systemone -H 'content-type: application/json' \
    -d '{"model":"decision","state":"The service is down and all users are affected.","questions":{"urgent":{"type":"noul","instructions":"Does the ticket need urgent attention?"}}}')
  check $code
  echo "decision $1: http $code, +$(rel $a) to +$(rel $(now)), urgent $(jq -r '.answers.urgent.noul' $OUT/$1.json 2>/dev/null)"
}
fp() { echo "footprint: $(footprint -p $SPID 2>/dev/null | awk 'NR==2 {print $5, $6} /IOAccelerator \(graphics\)/ {print "IOAccelerator", $1, $2}' | tr '\n' ' ')"; }
ESSAY="Write a detailed 400-word essay about the history of the bicycle."

echo "== co-residence"
chat warm $PRIMARY 64 "$ESSAY"; fp
speak s1 "Hello from Quench. This voice runs natively on the Mac."; fp
speak s2 "The quick brown fox jumps over the lazy dog, and then it naps in the warm afternoon sun."
speak s3 "Call 415 555 0123 before 6:45 pm on March 3rd, 2027, or email support at quench dot dev."
speak s4 "Supertonic still answers on the CPU." supertonic
speak s5 "Long input is split into sentences before synthesis. Each sentence is spoken with the same reference voice. The pieces are joined with a short pause between them. This keeps every piece well inside the talker's prompt limit. It also bounds how long a sample that never ends can run. The whole request still returns one WAV file. Clients do not need to split their text themselves. This paragraph has eight sentences in total."
chat alone $PRIMARY 400 "$ESSAY"
chat during $PRIMARY 400 "$ESSAY" &
J=$!
sleep 2
speak s6 "This sentence is spoken while the chat model is generating an essay."
speak s7 "And this one follows right after it, still during the essay."
wait $J
chat after $PRIMARY 400 "$ESSAY"; fp

echo "== image and speech gate"
speak g1 "This is a much longer sentence that keeps the speech engine busy for a little while, so that the image request arrives while it is still running and has to wait for it to finish first." &
J1=$!
sleep 0.4
image i1 &
J2=$!
sleep 0.4
speak g2 "This request arrives while the image is generating and must wait for it." &
J3=$!
wait $J1 $J2 $J3
chat reload $PRIMARY 40 "Name three colors."
speak g3 "Speech still works after the chat model reloaded beside it."

echo "== chat model switch with speech resident"
chat alt gemma-4-12B-it-4bit 40 "Name three fruits."
speak w1 "Speech beside the alternate chat model."
chat back $PRIMARY 40 "Name three animals."
speak w2 "Speech after switching back to the primary."

echo "== decision"
decide x1
decide x2 &
J4=$!
speak d1 "Speech while a decision request is running." &
J5=$!
wait $J4 $J5
chat final $PRIMARY 40 "Name three planets."; fp

curl -s $B/v1/models | jq -c '.data[] | select(.quench.lane=="tts") | {id, device: .quench.device, resident_gib: .quench.resident_gib}'
sysctl vm.swapusage > $OUT/swap_after.txt
cat $OUT/swap_before.txt $OUT/swap_after.txt
grep -E "unloaded|evicted|reloaded|switched|refused|warning|cap without EOS|tts request failed" $OUT/server.log
if [[ -s $OUT/failures ]]; then
  echo "failed requests: $(wc -l < $OUT/failures)"
  exit 1
fi
echo "all requests returned 200"
