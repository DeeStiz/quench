#ifndef QUENCH_FILE_AFFINE_H
#define QUENCH_FILE_AFFINE_H
// A safetensors data section may begin on any file byte. Keep packed loads
// byte-aligned in the Metal type system, including the BF16 affine tables.
struct FileWord {
  packed_uchar4 bytes;
  operator uint() const device { return as_type<uint>(uchar4(bytes)); }
};

struct FileBF16 {
  packed_uchar2 bytes;
  operator float() const device {
    return float(as_type<bfloat>(as_type<ushort>(uchar2(bytes))));
  }
};

struct FileF16 {
  packed_uchar2 bytes;
  operator float() const device {
    return float(as_type<half>(as_type<ushort>(uchar2(bytes))));
  }
};
static_assert(alignof(FileWord) == 1 && sizeof(FileWord) == 4);
static_assert(alignof(FileBF16) == 1 && sizeof(FileBF16) == 2);
static_assert(alignof(FileF16) == 1 && sizeof(FileF16) == 2);

#endif
