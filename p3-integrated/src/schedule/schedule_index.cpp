#include "schedule/schedule_index.h"
#include <algorithm>
#include <stdexcept>

namespace sim {

ScheduleIndex ScheduleIndex::build(const Schedule& sched) {
    ScheduleIndex idx;
    const size_t N = sched.instructions.size();
    if (N == 0) return idx;

    // ── ID range ─────────────────────────────────────────────────────────
    InstructionId min_id = sched.instructions[0].id;
    InstructionId max_id = sched.instructions[0].id;
    for (const auto& inst : sched.instructions) {
        if (inst.id < min_id) min_id = inst.id;
        if (inst.id > max_id) max_id = inst.id;
    }
    idx.id_base  = min_id;
    idx.id_range = static_cast<size_t>(max_id - min_id) + 1;

    // ── Pass 1: initial dep counts + by_id ────────────────────────────────
    idx.init_deps.assign(idx.id_range, 0);
    idx.by_id.assign(idx.id_range, nullptr);

    for (const auto& inst : sched.instructions) {
        const size_t i = idx.idx(inst.id);
        idx.by_id[i]     = &inst;
        idx.init_deps[i] = static_cast<int>(inst.depends_on.size());
    }

    // ── Pass 2: count successors per node (for CSR offsets) ───────────────
    // Re-use init_deps as a temp counter (it will be rebuilt in pass 4).
    std::vector<uint32_t> succ_count(idx.id_range, 0);
    for (const auto& inst : sched.instructions)
        for (auto dep : inst.depends_on)
            succ_count[idx.idx(dep)]++;

    // ── Pass 3: prefix-sum to compute succ_offset ─────────────────────────
    // succ_offset[i] = start of successor list for instruction at index i
    // succ_offset[id_range] = total successor count (= total dep edges)
    idx.succ_offset.resize(idx.id_range + 1);
    idx.succ_offset[0] = 0;
    for (size_t i = 0; i < idx.id_range; i++)
        idx.succ_offset[i + 1] = idx.succ_offset[i] + succ_count[i];

    // ── Pass 4: fill succ_data ────────────────────────────────────────────
    const uint32_t total_edges = idx.succ_offset[idx.id_range];
    idx.succ_data.resize(total_edges);
    std::fill(succ_count.begin(), succ_count.end(), 0);  // reuse as write cursor

    for (const auto& inst : sched.instructions) {
        for (auto dep : inst.depends_on) {
            const size_t di = idx.idx(dep);
            idx.succ_data[idx.succ_offset[di] + succ_count[di]++] = inst.id;
        }
    }

    return idx;
}

} // namespace sim
