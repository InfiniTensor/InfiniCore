#include "infiniop/ops/flash_attn.h"

#ifdef ENABLE_ILUVATAR_API
// The kernel object is pulled from the Iluvatar static archive only when a
// directly linked file references it. This export is that reference.
extern "C" __export void *infiniop_iluvatar_flash_attn_export(void) {
    return reinterpret_cast<void *>(infiniopIluvatarFlashAttnPaged);
}
#endif
