#include "v4.hpp"

PPL_LAUNCH(launch_v1);
PPL_LAUNCH(launch_v2);
PPL_LAUNCH(launch_v3);
PPL_LAUNCH(launch_v3b256);
PPL_LAUNCH(launch_v3b256u1);
PPL_LAUNCH(launch_v3b512);

std::vector<ppl::Kernel> ppl::registered_kernels() {
    return {
        {"v1", "Separate add + RMSNorm", launch_v1, ppl::float_bytes},
        {"v2", "Fused tree reduction", launch_v2},
        {"v3", "Frozen mapping policy", launch_v3},
        {"v3b256", "Block 256, auto unroll", launch_v3b256},
        {"v3b256u1", "Block 256, unroll 1", launch_v3b256u1},
        {"v3b512", "Block 512, auto unroll", launch_v3b512},
        {"v4_sr_u1", "Striped scalar, recompute, unroll 1", launch_v4_sr_u1},
        {"v4_sr", "Striped scalar, recompute", launch_v4_sr},
        {"v4_sk", "Striped scalar, retain", launch_v4_sk},
        {"v4_pr", "Packed scalar, recompute", launch_v4_pr},
        {"v4_pk", "Packed scalar, retain", launch_v4_pk},
        {"v4_fr", "float4, recompute", launch_v4_fr},
        {"v4_fk", "float4, retain", launch_v4_fk},
    };
}
