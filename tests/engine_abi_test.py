"""Emit C checks for the ctypes structures shared with tools/profile_prefill.py."""
import ctypes as ct

from native_engine_reset_test import Options, Result


def check(ctype, layout):
    print(f'static_assert(sizeof({ctype}) == {ct.sizeof(layout)}, "{ctype} size");')
    print(f'static_assert(alignof({ctype}) == {ct.alignment(layout)}, "{ctype} alignment");')
    for name, kind in layout._fields_:
        member = getattr(layout, name)
        print(f'static_assert(offsetof({ctype}, {name}) == {member.offset}, "{ctype}.{name} offset");')
        print(f'static_assert(sizeof((({ctype} *)0)->{name}) == {ct.sizeof(kind)}, "{ctype}.{name} size");')


if __name__ == "__main__":
    print('#include "engine.h"')
    check("qd_engine_options", Options)
    check("qd_engine_result", Result)
