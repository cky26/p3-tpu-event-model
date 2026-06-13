#include "schedule/op_registry.h"
#include <stdexcept>

namespace sim {

void OpRegistry::register_op(const std::string& name, OpHandler handler) {
    const uint8_t code = OpStr(name).code();
    fast_[code] = handler;  // direct array slot, O(1)
    // Note: we no longer maintain a string-keyed map.
    // has() and get() are only used during setup; they can do a linear scan
    // of the registered slots via the interning table if needed.
    // For now, register_op is idempotent — re-registering replaces the handler.
}

bool OpRegistry::has(const std::string& name) const {
    return static_cast<bool>(fast_[OpStr(name).code()]);
}

const OpHandler& OpRegistry::get(const std::string& name) const {
    const uint8_t code = OpStr(name).code();
    if (!fast_[code])
        throw std::runtime_error("OpRegistry: unknown op '" + name + "'");
    return fast_[code];
}

} // namespace sim
