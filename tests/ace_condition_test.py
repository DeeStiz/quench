"""src/ace_condition.c against upstream's plan parsing and DiT condition text (CPU only).

Usage: python tests/ace_condition_test.py build/ace_condition_test.dylib

Upstream (ACE_REF, default ~/Worktrees/ace-music-ref at 7a47038): acemusic/lm/contract.py
(extract_cot, parse_cot_metadata with PyYAML, inferred_duration_seconds,
automatic_code_generation_budget, replace_cot_duration) and acemusic/lm/conditions.py
(format_condition, dit_language up to its py3langid fallback). Every plan in the corpus must give
upstream's metadata (Python str() of each value), duration, rewritten plan and condition texts
byte for byte; plans PyYAML rejects must be rejected; the plans listed as outside the supported
subset must be refused rather than misread.
"""
import ctypes as C
import math
import random
import sys

from ace_ref import upstream

lib = C.CDLL(sys.argv[1])
contract = upstream("lm/contract")
conditions = upstream("lm/conditions")
FIELDS = ("caption", "bpm", "keyscale", "timesignature", "duration", "language")


class Meta(C.Structure):
    _fields_ = [("field", C.c_char_p * 6), ("is_string", C.c_bool * 6), ("is_bool", C.c_bool * 6),
                ("is_nan", C.c_bool * 6)]


lib.ace_parse_plan.argtypes = [C.c_char_p, C.POINTER(Meta), C.c_char_p, C.c_size_t]
lib.ace_plan_meta_free.argtypes = [C.POINTER(Meta)]
lib.ace_plan_duration.argtypes = [C.POINTER(Meta), C.POINTER(C.c_double)]
lib.ace_condition_duration.argtypes = [C.POINTER(Meta), C.c_double, C.c_uint, C.POINTER(C.c_double)]
lib.ace_replace_plan_duration.argtypes = [C.c_char_p, C.c_double]
lib.ace_replace_plan_duration.restype = C.c_void_p
lib.ace_format_caption.argtypes = [C.c_char_p, C.POINTER(Meta), C.c_double]
lib.ace_format_caption.restype = C.c_void_p
lib.ace_format_lyrics.argtypes = [C.c_char_p, C.c_char_p]
lib.ace_format_lyrics.restype = C.c_void_p
lib.ace_dit_language.argtypes = [C.POINTER(Meta), C.c_char_p, C.c_char_p, C.c_size_t]
lib.ace_dit_language.restype = C.c_char_p
lib.ace_extract_plan.argtypes = [C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_bool)]
libc = C.CDLL(None)
libc.free.argtypes = [C.c_void_p]


def take(ptr):
    text = C.string_at(ptr).decode()
    libc.free(ptr)
    return text


def body(fields, extra=""):
    return "<think>\n" + "".join(f"{k}: {v}\n" for k, v in fields) + extra + "</think>"


REAL = [
    [("bpm", "120"), ("caption", "An upbeat synth-pop track with bright pads and a driving four-on-the-floor kick."),
     ("duration", "180"), ("keyscale", "C major"), ("language", "en"), ("timesignature", "4")],
    [("bpm", "92"), ("caption", "Lo-fi hip hop beat, dusty vinyl crackle,\n  mellow Rhodes chords and a lazy swing"),
     ("duration", "45"), ("keyscale", "A minor"), ("language", "unknown"), ("timesignature", "4")],
    [("bpm", "140.5"), ("caption", "'Quoted caption: with a colon'"), ("duration", "12"), ("keyscale", "F# minor"),
     ("language", "ja, en"), ("timesignature", "3")],
    [("bpm", "N/A"), ("caption", '"Escaped \\"caption\\" \\u00e9 text"'), ("duration", "700"),
     ("keyscale", "B♭ major"), ("timesignature", "6/8")],
    [("caption", "Ambient drone"), ("duration", "29.5"), ("language", "zxx")],
    [("bpm", "-1"), ("caption", "none"), ("duration", "'240'"), ("keyscale", "~"), ("language", "null")],
    [("bpm", "yes"), ("caption", "123"), ("duration", "60.0"), ("timesignature", "4 time signature"),
     ("language", "0")],
    [("bpm", "0x78"), ("caption", "Jazz trio  # with a comment"), ("duration", "1_20"), ("keyscale", "D dorian"),
     ("timesignature", "012")],
    [("bpm", ".5"), ("caption", "Multi\n  line\n\n  with a blank"), ("duration", "1:30"), ("language", "fr")],
    [("bpm", "1.0e+3"), ("caption", "x"), ("duration", "2.5e+1"), ("keyscale", ".inf"), ("language", ".nan")],
    [("bpm", "1e3"), ("caption", "  padded caption  "), ("duration", "90.25"), ("keyscale", "on"),
     ("timesignature", "False")],
    [("caption", "Dup"), ("duration", "50"), ("duration", "70"), ("language", "de")],
    [("bpm", "100"), ("caption", "No duration field")],
    [("bpm", "100"), ("caption", "Bool duration"), ("duration", "true")],
    [("bpm", "100"), ("caption", "Text duration"), ("duration", "three minutes")],
    [("bpm", "100"), ("caption", "Empty duration"), ("duration", "")],
]
TEXT_PLANS = [
    "<think>\nbpm: 120\ncaption: x\nduration: 200\n</think>\n\nmore text</think>",
    "<think>\n  bpm: 90\n  caption: indented mapping\n  duration: 100\n</think>",
    "<think>\n# a comment line\nbpm: 90\n\ncaption: blank lines between\n\nduration: 100\n</think>",
    "<think>\nbpm: 90\ncaption: x\nduration: 100   \n</think>",
    "<think>\nbpm: 90\nduration: 30 # half a minute\ncaption: x\n</think>",
    "<think>bpm: 90\ncaption: y\nduration: 99</think>",
    "no think marker at all",
    "<think>\nbpm: 90\ncaption: unterminated plan",
    "<think>\njust a sentence, not a mapping\n</think>",
    "<think>\n</think>",
    "<think>\nbpm: 90\ncaption: a: b\n</think>",
    "<think>\nbpm: 90\n caption: bad indent\n</think>",
]
# Outside the supported subset: refused (upstream parses them).
UNSUPPORTED = [
    "<think>\ncaption: |\n  block scalar\nduration: 100\n</think>",
    "<think>\ncaption: [a, b]\nduration: 100\n</think>",
    "<think>\ncaption: &x anchored\nduration: 100\n</think>",
    "<think>\ncaption: \"multi\n  line quoted\"\nduration: 100\n</think>",
    "<think>\ncaption: x\nduration: 2024-01-01\n</think>",
    "<think>\nmeta:\n  bpm: 90\nduration: 100\n</think>",
]
LYRICS = ["[Verse]\nHello world\n[Chorus]\nla la", "[Instrumental]", "", "  [Intro]  [Outro] ",
          "Bonjour\nle monde", "[Verse 1]\n\u3053\u3093\u306b\u3061\u306f"]

rng = random.Random(4242)
plans = [body(f) for f in REAL] + TEXT_PLANS
for _ in range(60):
    fields = rng.sample(REAL, 1)[0][:]
    rng.shuffle(fields)
    plans.append(body(fields))

checked = refused = errors = conditions_checked = langid = 0
for plan in plans:
    # extract_cot
    out, complete = C.c_void_p(), C.c_bool()
    assert lib.ace_extract_plan(plan.encode(), C.byref(out), C.byref(complete)) == 0
    exp_plan, exp_complete = contract.extract_cot(plan)
    assert take(out.value) == exp_plan and complete.value == exp_complete, plan
    plan = exp_plan
    try:
        exp = contract.parse_cot_metadata(plan)
    except (ValueError, TypeError):
        exp = None
    meta = Meta()
    err = C.create_string_buffer(256)
    st = lib.ace_parse_plan(plan.encode(), C.byref(meta), err, 256)
    if exp is None:
        assert st == -1, (plan, meta.field[:])
        errors += 1
        continue
    assert st == 0, (plan, err.value)
    got = {k: meta.field[i].decode() for i, k in enumerate(FIELDS) if meta.field[i] is not None}
    assert got == {k: str(v) for k, v in exp.items()}, (plan, got, exp)
    for i, k in enumerate(FIELDS):
        if k in exp:
            v = exp[k]
            assert meta.is_string[i] == isinstance(v, str) and meta.is_bool[i] == isinstance(v, bool), (k, v)
            assert meta.is_nan[i] == (isinstance(v, float) and math.isnan(v)), (k, v)
    checked += 1
    # Duration and the rewritten plan (stages.py, no duration given; maximum 600 or 120).
    try:
        inferred = contract.inferred_duration_seconds(exp, units_per_second=1)
    except (ValueError, TypeError):
        inferred = None
    d = C.c_double()
    assert (lib.ace_plan_duration(C.byref(meta), C.byref(d)) == 0) == (inferred is not None), (plan, exp)
    if inferred is None:
        lib.ace_plan_meta_free(C.byref(meta))
        continue
    assert d.value == inferred
    for maximum in (600.0, 120.0):
        _, duration = contract.automatic_code_generation_budget(exp, units_per_second=1)
        duration = min(duration, maximum)
        assert lib.ace_condition_duration(C.byref(meta), maximum, 15000, C.byref(d)) == 0
        assert d.value == duration, (plan, d.value, duration)
        if duration != inferred:
            try:
                rewritten = contract.replace_cot_duration(plan, duration, units_per_second=1)
            except Exception:
                rewritten = None
            p = lib.ace_replace_plan_duration(plan.encode(), duration)
            assert (p is not None) == (rewritten is not None), plan
            if p:
                assert take(p) == rewritten, (plan, rewritten)
                exp2 = contract.parse_cot_metadata(rewritten)
                m2 = Meta()
                assert lib.ace_parse_plan(rewritten.encode(), C.byref(m2), err, 256) == 0
                assert {k: m2.field[i].decode() for i, k in enumerate(FIELDS) if m2.field[i]} == \
                    {k: str(v) for k, v in exp2.items()}
                lib.ace_plan_meta_free(C.byref(m2))
        # format_condition with each lyric text
        for user_caption in ("User caption", "  Spaced user caption "):
            for lyrics in LYRICS:
                cond = conditions.Condition(
                    caption=exp.get("caption") or user_caption.strip(), lyrics=lyrics.strip(),
                    duration_seconds=duration, bpm=exp.get("bpm"), timesignature=exp.get("timesignature"),
                    keyscale=exp.get("keyscale"), vocal_language=exp.get("language"))
                words = __import__("re").sub(r"\[[^\]]*\]", " ", cond.lyrics).strip()
                first = str(cond.vocal_language or "").split(",")[0].strip()
                needs_langid = bool(words) and (not first or first in (
                    "unknown", "und", "zxx", "None", "none", "null", "N/A"))
                buf = C.create_string_buffer(64)
                lang = lib.ace_dit_language(C.byref(meta), cond.lyrics.encode(), buf, 64)
                if needs_langid:
                    assert lang is None, (plan, lyrics)
                    langid += 1
                    continue
                exp_caption, exp_lyrics = conditions.format_condition(cond)
                assert lang is not None and lang.decode() == conditions.dit_language(cond.vocal_language, cond.lyrics)
                cap = take(lib.ace_format_caption(cond.caption.encode(), C.byref(meta), duration))
                lyr = take(lib.ace_format_lyrics(lang, cond.lyrics.encode()))
                assert cap == exp_caption, (cap, exp_caption)
                assert lyr == exp_lyrics, (lyr, exp_lyrics)
                conditions_checked += 1
    lib.ace_plan_meta_free(C.byref(meta))

for plan in UNSUPPORTED:
    contract.parse_cot_metadata(plan)  # upstream reads these
    meta = Meta()
    err = C.create_string_buffer(256)
    assert lib.ace_parse_plan(plan.encode(), C.byref(meta), err, 256) == -1, plan
    refused += 1
print(f"plan: {checked} plans parsed as PyYAML does, {errors} rejected as upstream rejects them, "
      f"{refused} outside the subset refused; {conditions_checked} condition texts byte-exact "
      f"({langid} cases left to py3langid upstream return no language)")
