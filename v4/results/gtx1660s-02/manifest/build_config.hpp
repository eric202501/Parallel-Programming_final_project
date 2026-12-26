#pragma once
namespace ppl::build {
inline constexpr const char* version = "1.0";
inline constexpr const char* type = "Release";
inline constexpr const char* cxx = "GNU 15.2.0";
inline constexpr const char* cuda = "NVIDIA 13.5.37";
inline constexpr const char* architectures = "75";
inline constexpr const char* cxx_flags = R"flags( -O3 -DNDEBUG)flags";
inline constexpr const char* cuda_flags = R"flags(-Xptxas=-v -O3 -DNDEBUG -lineinfo -O3)flags";
}
