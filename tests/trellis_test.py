"""Independent FITQ bitstream oracle for Quench's Metal oQh v2 projections."""
import numpy as np

from qwen35_ops_test import Device, bf16_float


def matrix(rng, w, n, k):
    # Reference in logical tile order, using a circular stream of coarse bits.
    count = n * k // 256
    fine = {28: 2, 32: 2, 40: 3, 48: 4}.get(w, 0)
    step = (w - 8 * fine) // 2
    raw = rng.integers(2**32, size=(count, w), dtype=np.uint32)
    stream = raw[:, :2 * step]
    values = np.empty((count, 64, 4), dtype=np.float32)
    for q in range(64):
        idx, shift = divmod((q+1)*step, 32)
        window = stream[:, idx-1] << shift
        if shift:
            window |= stream[:, idx] >> (32-shift)
        if not fine:
            key = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)[q%4]
            z = window * np.uint32(key)
            d = z + 17 * (z & 0x87878787)
            centre = 32347/256
        else:
            if w == 28:
                window &= 0xffffff
            a = window * np.uint32((0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)[q%4])
            b = window * np.uint32((0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)[q%4])
            d = (a & 0x0f0f0f0f) + ((a >> 4) & 0x0f0f0f0f)
            if w != 28:
                d += b & 0x0f0f0f0f
            low = raw[:, 2*step:]
            if fine == 3:
                a, b, c = low[:, 3*(q//8):3*(q//8)+3].T
                slot = q%8
                if slot < 6:
                    f = ((a,b,c)[slot//2] >> (slot%2*3)) & 0x07070707
                elif slot == 6:
                    f = ((a>>6)&0x03030303) | ((b>>4)&0x04040404)
                else:
                    f = ((b>>7)&0x01010101) | ((c>>5)&0x06060606)
            else:
                j, r = divmod(q*fine, 8)
                f = (low[:, j] >> r) & (((1<<fine)-1)*0x01010101)
            d = (4 if fine > 2 else 1)*d + {2:4,3:7,4:3}[fine]*f
            centre = {28:21,32:28.5,40:114.5,48:112.5}[w]
        values[:, q] = d.copy().view(np.uint8).reshape(-1,4).astype(np.float32)-centre
    groups = np.concatenate((raw[:, 2*step:].reshape(count,4,-1),
                             stream.reshape(count,4,-1)), axis=2)
    packed = np.concatenate((groups[:,:,:4].reshape(count,-1),
                             groups[:,:,4:].reshape(count,-1)), axis=1)
    packed = packed.reshape(count//32,32,w//4,4).transpose(0,2,1,3).copy()
    dense = values.reshape(n//16,k//16,16,16).transpose(0,2,1,3).reshape(n,k)
    return packed, dense


def hadamard(x, block):
    y = x.copy()
    h = 1
    while h < block:
        v = y.reshape(-1,2,h)
        a, b = v[:,0].copy(), v[:,1].copy()
        v[:,0], v[:,1] = a+b, a-b
        h *= 2
    return y/np.sqrt(block)


def signs(bits):
    return 1.0-2.0*np.unpackbits(bits.view(np.uint8),bitorder="little")


def check(device, w, k, skip=0, mode=0):
    rng = np.random.default_rng(w+k+mode)
    n = 128
    # Eleven tokens sharing a non-monotonic set of eight experts. Gate/up
    # shares a token rotation, down has independent per-expert signs.
    experts = 8 if mode else 1
    rows = 11
    slots = rows * experts
    inputs = slots if mode == 2 else rows
    ids = np.concatenate([rng.permutation(experts) for _ in range(rows)]).astype(np.uint32)
    full = n + skip
    words, dense = matrix(rng, w, experts * full, k)
    dense = dense.reshape(experts, full, k)
    x = (rng.standard_normal((inputs, k)).astype(np.float32).view(np.uint32)>>16).astype(np.uint16)
    si = rng.integers(2**32, size=(experts if mode == 2 else 1, k//32), dtype=np.uint32)
    so = rng.integers(2**32, size=(experts, full//32), dtype=np.uint32)
    scales = rng.uniform(.001, .1, (experts, full)).astype(np.float32)
    expected = []
    for i, expert in enumerate(ids):
        src = i//experts if mode == 1 else i
        signed = bf16_float(x[src]) * signs(si[expert if mode == 2 else 0])
        product = (dense[expert] @ hadamard(signed, k)) * scales[expert]
        expected.append((hadamard(product, 128) * signs(so[expert]))[skip:])

    buf = device.buffer
    rotated = buf(nbytes=inputs*k*4)
    dots, out = buf(nbytes=slots*n*4), buf(nbytes=slots*n*2)
    indices = buf(ids)
    tiled = buf(nbytes=inputs*k*4)
    batched = buf(nbytes=slots*n*4)
    packed = buf(words)
    scale = buf(scales)
    counts = np.bincount(ids.astype(np.int32), minlength=256).astype(np.uint32)
    total = buf(nbytes=4)
    tiles = (slots+7)//8 if not mode else (slots+256*7)//8
    tags = buf(nbytes=tiles*8*4)
    owner = buf(nbytes=tiles*4)

    def emit(_):
        def op(name, handles, params, nx, ny, width):
            cmd = device.ops[device.graph.count]
            cmd.kernel = name.encode()
            cmd.count = len(handles)
            cmd.buffers[:len(handles)] = handles
            cmd.params[:len(params)] = params
            cmd.groups[:] = (nx, ny, 1)
            cmd.width = width
            device.graph.count += 1
        data, signs_in = buf(x), buf(si)
        for target, order in ((rotated, 0), (tiled, 1)):
            op("tq_rotate", [data, signs_in, indices, target],
               [k, int(mode == 2), order], inputs, 1, 256)
        op(f"tq_product_{w}", [rotated, packed, scale, indices, dots],
           [k, n, mode, skip], n//16, slots, 128)
        if mode:
            # Use independent, shuffled ordinals to exercise scatter and padding.
            ordinal = np.empty_like(ids)
            for e in range(experts):
                ordinal[ids == e] = rng.permutation(rows)
            num, base, runs = buf(counts), buf(nbytes=256*4), buf(nbytes=(tiles+1)*4)
            op("tq_expert_offsets", [num, base, owner, total, runs],
               [], 1, 1, 256)
            op("tq_slots", [indices, buf(ordinal), base, num, tags],
               [slots], (slots+127)//128, 1, 128)
        op(f"tq_batch_{w}", [tiled, packed, scale, tags, owner, total, batched],
           [k, n, mode, skip, slots], n//16, tiles, 128)
        op("tq_finish", [dots, buf(so), indices, out],
           [n, mode, skip], n//128, slots, 32)

    device.run(emit)
    # Compare exact FP32 bits before output rotation or BF16 rounding.
    np.testing.assert_array_equal(device.read(batched, np.uint32), device.read(dots, np.uint32))
    got = bf16_float(device.read(out, np.uint16))
    np.testing.assert_allclose(got, np.concatenate(expected), rtol=.0041, atol=.0001)
    print("matched", w, k, skip, mode, flush=True)


if __name__ == "__main__":
    device = Device("build/stage_device.dylib","build/stages.metallib")
    try:
        for w in (16,20,24,28,32,40,48):
            check(device,w,512,0)
        check(device,48,2048,512)
        check(device,48,4096,0)
        check(device, 28, 2048, mode=1)
        check(device, 32, 512, mode=2)
    finally:
        device.lib.stage_close()
