#include "sulimo-abi.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    assert(sulimo_abi_get_version() == SULIMO_ABI_VERSION);

    assert(sizeof(SulimoHwProfile) == 320);
    assert(sizeof(SulimoTensorDesc) == 96);
    assert(sizeof(SulimoVkMatmulPush) == 32);
    assert(sizeof(SulimoVkNormPush) == 32);
    assert(sizeof(SulimoVkRopePush) == 32);
    assert(sizeof(SulimoVkAttnPush) == 48);
    assert(sizeof(SulimoSamplerParams) == 48);
    assert(sizeof(SulimoPerfStats) == 56);
    assert(sizeof(SulimoSpscHeader) == 192);
    assert((_Alignof(SulimoSpscHeader)) == 64);

    SulimoHwProfile prof;
    memset(&prof, 0, sizeof(prof));
    assert(sulimo_hal_probe(NULL, &prof) == 0);
    assert(prof.abi_version == SULIMO_ABI_VERSION);

    SulimoSpscHeader spsc;
    memset(&spsc, 0, sizeof(spsc));
    spsc.magic = SULIMO_SPSC_MAGIC;
    spsc.abi_version = SULIMO_ABI_VERSION;
    assert(spsc.magic == 0x53554C49U);

    printf("test_abi PASSED (ABI 0x%08x)\n", SULIMO_ABI_VERSION);
    return 0;
}
