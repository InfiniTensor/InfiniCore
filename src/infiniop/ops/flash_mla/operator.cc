#include "../../operator.h"
#include "../../handle.h"
#include "infiniop/ops/flash_mla.h"

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/flash_mla_iluvatar.cuh"
#endif

__INFINI_C infiniStatus_t infiniopCreateFlashMlaDescriptor(infiniopHandle_t handle,
                                                           infiniopFlashMlaDescriptor_t *desc_ptr,
                                                           infiniopTensorDescriptor_t out_desc,
                                                           infiniopTensorDescriptor_t query_desc,
                                                           infiniopTensorDescriptor_t key_desc,
                                                           infiniopTensorDescriptor_t sink_desc) {

#define CREATE(CASE, NAMESPACE)                                                  \
    case CASE:                                                                   \
        return op::flash_mla::NAMESPACE::Descriptor::create(                     \
            handle,                                                              \
            reinterpret_cast<op::flash_mla::NAMESPACE::Descriptor **>(desc_ptr), \
            out_desc,                                                            \
            query_desc,                                                          \
            key_desc,                                                            \
            sink_desc)

    switch (handle->device) {
#ifdef ENABLE_ILUVATAR_API
        CREATE(INFINI_DEVICE_ILUVATAR, iluvatar);
#endif
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef CREATE
}

__INFINI_C infiniStatus_t infiniopFlashMla(infiniopFlashMlaDescriptor_t desc,
                                           void *out,
                                           const void *query,
                                           const void *key,
                                           const void *sink,
                                           float scale,
                                           const int32_t *starts,
                                           const int32_t *lens,
                                           void *stream) {
#define CALCULATE(CASE, NAMESPACE)                                                  \
    case CASE:                                                                      \
        return reinterpret_cast<const op::flash_mla::NAMESPACE::Descriptor *>(desc) \
            ->calculate(out, query, key, sink, scale, starts, lens, stream)

    switch (desc->device_type) {
#ifdef ENABLE_ILUVATAR_API
        CALCULATE(INFINI_DEVICE_ILUVATAR, iluvatar);
#endif
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef CALCULATE
}

__INFINI_C infiniStatus_t infiniopDestroyFlashMlaDescriptor(infiniopFlashMlaDescriptor_t desc) {
    if (desc == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }

#define DELETE(CASE, NAMESPACE)                                                      \
    case CASE:                                                                       \
        delete reinterpret_cast<const op::flash_mla::NAMESPACE::Descriptor *>(desc); \
        return INFINI_STATUS_SUCCESS;

    switch (desc->device_type) {
#ifdef ENABLE_ILUVATAR_API
        DELETE(INFINI_DEVICE_ILUVATAR, iluvatar);
#endif
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef DELETE
}
