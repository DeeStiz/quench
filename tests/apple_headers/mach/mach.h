// Linux stand-in for the parts of macOS's <mach/mach.h> that
// src/server_main.c uses (see ../libproc.h). The types have the width and
// signedness of Apple's arm64 headers, so format warnings match the Mac's.
#ifndef QUENCH_TESTS_APPLE_MACH_H
#define QUENCH_TESTS_APPLE_MACH_H

#include <stdint.h>

typedef int kern_return_t;
typedef int integer_t;
typedef unsigned int natural_t;
typedef natural_t mach_port_t;
typedef natural_t mach_msg_type_number_t;
typedef integer_t *task_info_t;
typedef integer_t *host_info64_t;

typedef struct {
  uint64_t compressed;
} task_vm_info_data_t;

typedef struct {
  uint64_t swapins;
  uint64_t swapouts;
} vm_statistics64_data_t;

#define KERN_SUCCESS 0
#define TASK_VM_INFO 22
#define TASK_VM_INFO_COUNT ((mach_msg_type_number_t)(sizeof(task_vm_info_data_t) / sizeof(natural_t)))
#define HOST_VM_INFO64 4
#define HOST_VM_INFO64_COUNT ((mach_msg_type_number_t)(sizeof(vm_statistics64_data_t) / sizeof(integer_t)))

mach_port_t mach_host_self(void);
mach_port_t mach_task_self(void);
kern_return_t mach_port_deallocate(mach_port_t task, mach_port_t name);
kern_return_t host_statistics64(mach_port_t host, int flavor, host_info64_t info,
                                mach_msg_type_number_t *count);
kern_return_t task_info(mach_port_t task, unsigned flavor, task_info_t info,
                        mach_msg_type_number_t *count);

#endif
