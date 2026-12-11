import ctypes as C
import json
import math
from pathlib import Path
import random
import sys

from tokenizers import Tokenizer
from ace_ref import upstream

lib = C.CDLL(sys.argv[1])
cstr, ptr, z = C.c_char_p, C.c_void_p, C.c_size_t
u, i, d = C.c_uint32, C.c_int32, C.c_double
lib.ace_prepare_user_prompt.argtypes = [cstr, cstr]
lib.ace_prepare_user_prompt.restype = ptr
lib.ace_build_chat_prompt.argtypes = [cstr, cstr]
lib.ace_build_chat_prompt.restype = ptr
free = C.CDLL(None).free
free.argtypes = [ptr]
lib.ace_code_budget.argtypes = [d, u, C.POINTER(u)]
lib.ace_automatic_budget.argtypes = [d, u, u, C.POINTER(u), C.POINTER(d)]


def check_text(actual, expected):
    assert actual
    try:
        assert C.string_at(actual) == expected.encode(), repr(expected[:200])
    finally:
        free(actual)


ref = upstream("lm/contract")
rng = random.Random(75)
lyrics = ["", " [  *  ] ", " [Verse] \r[12:33][Outro]\t", "[]", "[[x]", " [Verse] oh! ",
          "one\r\ntwo\rthree\vfour\x85five\u2028six\u2029seven\x1c eight", "[٣:١٨]　 [TAG]",
          "\t[]\r\n [Outro]\t\r", "[Intro]\n\n", "\u3000\t\x1c tag\r\n", "歌" * 5000]
lyrics += ["".join(rng.choices("[] 　012:x🎤\r\n\u2029\x1e\u2003", k=rng.randrange(150)))
           for _ in range(250)]
captions = ["  loud guitars ", "\x1e 深夜の歌 🎸\xa0 ", "🪩" * 4084, "é" * 5000]
for caption in captions:
    for lyric in lyrics:
        exp = ref.prepare_user_prompt(caption, lyric)
        check_text(lib.ace_prepare_user_prompt(caption.encode(), lyric.encode()), exp)
        check_text(lib.ace_build_chat_prompt(exp.encode(), None), ref.build_chat_prompt(exp))
        check_text(lib.ace_build_chat_prompt(exp.encode(), b" custom \t\xc2\xa0"),
                   ref.build_chat_prompt(exp, system_prompt=" custom \t\xa0"))
assert not lib.ace_prepare_user_prompt(b"\x1e\n ", b"music")
assert not lib.ace_prepare_user_prompt(b"\xff", b"music")

for max_codes in [0, 1, 2, 7, 999, 4096, 12003, 15000, 20000]:
    for seconds in [math.nan, math.inf, -1, 0, .079, .08, .081, 1.234, 25.5, 600, 601,
                    *[rng.uniform(0, 600) for _ in range(75)]]:
        result = u()
        try:
            expected = ref.code_generation_budget(seconds, configured_max=max_codes)
        except ValueError:
            assert lib.ace_code_budget(seconds, max_codes, C.byref(result)) == -1
        else:
            assert not lib.ace_code_budget(seconds, max_codes, C.byref(result)) and result.value == expected
        for units in (0, 1, 2, 3):
            resolved = d()
            rc = lib.ace_automatic_budget(seconds, units, max_codes, C.byref(result), C.byref(resolved))
            try:
                budget, sec = ref.automatic_code_generation_budget({"duration": seconds},
                                                                  units_per_second=units,
                                                                  configured_max=max_codes)
            except ValueError:
                assert rc == -1
            else:
                assert rc == 0 and (result.value, resolved.value) == (budget, sec)


class Vocab(C.Structure):
    _fields_ = [(k, u) for k in ("first", "last", "text_limit", "vocab")] + [
        ("stops", u * 2), ("stop_count", u), ("think_end", u)]


model = Path(sys.argv[2]) / "lm"
hf = Tokenizer.from_file(str(model / "tokenizer.json"))
eosp = json.loads((model / "tokenizer_config.json").read_text())["eos_token"]
eos = hf.token_to_id(eosp)
lib.qt_open.argtypes = [cstr, cstr, z]
lib.qt_open.restype = ptr
lib.qt_free.argtypes = [ptr]
lib.ace_vocab_init.argtypes = [C.POINTER(Vocab), ptr, i]
lib.ace_head_allows.argtypes = [C.POINTER(Vocab), C.c_int, u]
lib.ace_head_allows.restype = C.c_bool
lib.ace_is_stop.argtypes = [C.POINTER(Vocab), C.c_int, u]
lib.ace_is_stop.restype = C.c_bool
lib.ace_stage_limit.argtypes = [C.c_int, u]
lib.ace_stage_limit.restype = u
lib.ace_draft_cap.argtypes = [C.c_int, u]
lib.ace_draft_cap.restype = u
lib.ace_music_code.argtypes = [C.POINTER(Vocab), u]
lib.ace_music_code.restype = i
lib.ace_stages.argtypes = [C.c_int, C.POINTER(C.c_int)]
lib.ace_stages.restype = z
lib.ace_stop_marker.argtypes = [C.c_int]
lib.ace_stop_marker.restype = cstr
err = C.create_string_buffer(512)
tokenizer = lib.qt_open(bytes(model), err, len(err))
assert tokenizer, err.value
v = Vocab()
try:
    assert not lib.ace_vocab_init(C.byref(v), tokenizer, eos)
finally:
    lib.qt_free(tokenizer)
first, last = (hf.token_to_id(name) for name in ("<|00000|>", "<|32767|>"))
stops = sorted({eos, hf.token_to_id("<|im_end|>")})
assert (v.first, v.last, v.text_limit, v.vocab) == (first, last, eos, hf.get_vocab_size())
assert list(v.stops)[:v.stop_count] == stops
assert v.think_end == hf.token_to_id("</think>")
assert [lib.ace_stop_marker(s) for s in range(3)] == [b"</think>", b"</abc>", None]
for i, expected in enumerate(([0], [0, 2], [0, 1, 2])):
    stages = (C.c_int * 3)()
    count = lib.ace_stages(i, stages)
    assert list(stages)[:count] == expected
for token in (eos, first - 1, first, first + 17, last, last + 1):
    assert lib.ace_music_code(C.byref(v), token) == (token - first if first <= token <= last else -1)
for stage, expected_limit in enumerate((1024, 8192, 7352)):
    assert lib.ace_stage_limit(stage, 7352) == expected_limit
    caps = ((7, 7, 4, 4), (7, 7, 7, 7), (4, 4, 3, 3))[stage]
    assert [lib.ace_draft_cap(stage, n) for n in range(1, 5)] == list(caps)
    assert lib.ace_draft_cap(stage, 0) == lib.ace_draft_cap(stage, 5) == 0
    for token in [*range(eos - 2, first + 2), last - 1, last, last + 1, 0, 123]:
        allowed = token < v.vocab and (
            not first <= token <= last if stage == 0 else
            not eos <= token <= last if stage == 1 else
            first <= token <= last or token in stops)
        assert lib.ace_head_allows(C.byref(v), stage, token) == allowed
        assert lib.ace_is_stop(C.byref(v), stage, token) == (token in stops or
                                                           stage == 0 and token == v.think_end)
print(f"contract: {len(captions) * len(lyrics)} user prompts + both chat variants, budgets, vocabulary, masks and caps")
