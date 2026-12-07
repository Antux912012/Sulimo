#include "sulimo-abi.h"

uint32_t sulimo_abi_get_version(void) {
    return SULIMO_ABI_VERSION;
}

__attribute__((weak))
bool sulimo_vk_probe(char *device_name_out, size_t name_len) {
    if (device_name_out != NULL && name_len > 0) {
        device_name_out[0] = '\0';
    }
    return false;
}
