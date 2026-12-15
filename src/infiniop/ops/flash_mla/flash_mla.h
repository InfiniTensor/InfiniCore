#ifndef __FLASH_MLA_H__
#define __FLASH_MLA_H__

#include "../../../utils.h"
#include "../../operator.h"
#include "info.h"

#define DESCRIPTOR(NAMESPACE)                                                    \
                                                                                 \
    namespace op::flash_mla::NAMESPACE {                                         \
    class Descriptor final : public InfiniopDescriptor {                         \
        FlashMlaInfo _info;                                                      \
        Descriptor(FlashMlaInfo info, infiniDevice_t device_type, int device_id) \
            : InfiniopDescriptor{device_type, device_id}, _info(info) {}         \
                                                                                 \
    public:                                                                      \
        static infiniStatus_t create(                                            \
            infiniopHandle_t handle,                                             \
            Descriptor **desc_ptr,                                               \
            infiniopTensorDescriptor_t out_desc,                                 \
            infiniopTensorDescriptor_t query_desc,                               \
            infiniopTensorDescriptor_t key_desc,                                 \
            infiniopTensorDescriptor_t sink_desc);                               \
                                                                                 \
        infiniStatus_t calculate(                                                \
            void *out,                                                           \
            const void *query,                                                   \
            const void *key,                                                     \
            const void *sink,                                                    \
            float scale,                                                         \
            const int32_t *starts,                                               \
            const int32_t *lens,                                                 \
            void *stream) const;                                                 \
    };                                                                           \
    }

#endif // __FLASH_MLA_H__
