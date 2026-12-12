// msl::builtin_as with a stub builtin_ptr.
#include "check.h"
namespace msl::rt {
const uint32_t* builtin_ptr(Builtin) {
    static const uint32_t v[4] = {70000u, 5u, 0xFFFFFFFFu, 9u};
    return v;
}
}  // namespace msl::rt
using namespace metal;

int main() {
    const msl::rt::Builtin b = (msl::rt::Builtin)0;
    CHECK(msl::builtin_as<uint>(b) == 70000u);
    CHECK(msl::builtin_as<ushort>(b) == (ushort)70000u && msl::builtin_as<ushort>(b) == 4464);
    CHECK(msl::builtin_as<int>(b) == 70000);
    CHECK(msl::builtin_as<ulong>(b) == 70000ul);
    CHECK_IS(msl::builtin_as<uint2>(b), 70000u, 5u);
    CHECK_IS(msl::builtin_as<ushort2>(b), 4464, 5);
    CHECK_IS(msl::builtin_as<uint3>(b), 70000u, 5u, 0xFFFFFFFFu);
    CHECK_IS(msl::builtin_as<int3>(b), 70000, 5, -1);
    CHECK_IS(msl::builtin_as<ushort3>(b), 4464, 5, 65535);
    return mt::finish("test_builtin_as");
}
