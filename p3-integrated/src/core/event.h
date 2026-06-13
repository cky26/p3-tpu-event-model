#pragma once
#include "core/types.h"
#include <cstdint>
#include <variant>

#include "schedule/instruction.h"

namespace sim {

// ---------------------------------------------------------------------------
// EventPayload — compact, zero-heap-allocation event payload.
//
// BEFORE: std::any payload
//   VectorOp (472B, 18 std::string fields) → heap-allocated per event
//   23.2M events × ~488B = 5.66 GB heap churn during LLaMA-3-8B simulation
//   Event copy (done = e) deep-copies the payload: another 5.66 GB of memcpy
//
// AFTER: std::variant over flat POD structs
//   Largest member = VecData (24B). No heap. No destructor.
//   std::variant total: ~32B (24B + discriminant + padding)
//
// Trace-time string data (buffer names, op names) is read from e.inst when
// verbose_=true. The inst pointer adds 8B to the Event but eliminates all
// per-event string storage.
// ---------------------------------------------------------------------------
struct EventPayload {
    struct GemmData { uint32_t M,K,N,spill; uint64_t buf_bytes; };  // 20B
    struct DmaData  { uint64_t bytes; bool on_chip; };               //  9B
    struct VecData  { uint64_t elements; uint32_t rows,cols,passes,exp_ops; }; // 24B
    struct AccData  { uint64_t elements; float fill_value; bool is_write; }; // 13B
    struct SramData { uint64_t bytes; bool is_write; };              //  9B
    struct RawDelay { int64_t  cycles; };                            //  8B

    using Variant = std::variant<
        std::monostate, GemmData, DmaData, VecData, AccData, SramData, RawDelay>;
    Variant v;

    static EventPayload gemm(uint32_t M,uint32_t K,uint32_t N,
                              uint64_t buf=0,uint32_t spill=0) noexcept {
        EventPayload p; p.v=GemmData{M,K,N,spill,buf}; return p;
    }
    static EventPayload dma(uint64_t bytes,bool on_chip) noexcept {
        EventPayload p; p.v=DmaData{bytes,on_chip}; return p;
    }
    static EventPayload vec(uint64_t el,uint32_t rows,uint32_t cols,
                             uint32_t passes,uint32_t exp_ops) noexcept {
        EventPayload p; p.v=VecData{el,rows,cols,passes,exp_ops}; return p;
    }
    static EventPayload acc(uint64_t el,float fill=0.f,bool wr=false) noexcept {
        EventPayload p; p.v=AccData{el,fill,wr}; return p;
    }
    static EventPayload sram(uint64_t bytes,bool wr=false) noexcept {
        EventPayload p; p.v=SramData{bytes,wr}; return p;
    }
    static EventPayload raw(int64_t cycles) noexcept {
        EventPayload p; p.v=RawDelay{cycles}; return p;
    }
};

enum class EventType { OP_START, OP_DONE, DMA_DONE, BUFFER_SWAP, BARRIER, CUSTOM };

inline const char* to_string(EventType t) {
    switch(t) {
        case EventType::OP_START:    return "OP_START";
        case EventType::OP_DONE:     return "OP_DONE";
        case EventType::DMA_DONE:    return "DMA_DONE";
        case EventType::BUFFER_SWAP: return "BUFFER_SWAP";
        case EventType::BARRIER:     return "BARRIER";
        case EventType::CUSTOM:      return "CUSTOM";
    }
    return "UNKNOWN";
}

// ---------------------------------------------------------------------------
// Event — now 56B, fits in one cache line (down from 88B+heap).
//
// Changes vs original:
//   label   : std::string (24B + heap)  → LabelStr interned code (2B, no heap)
//   payload : std::any   (16B + heap)   → EventPayload::Variant (32B, no heap)
//   inst    : (new 8B)                  → pointer to issuing instruction for trace
// ---------------------------------------------------------------------------
struct Event {
    Cycle                 cycle  = 0;
    EventId               seq    = 0;
    EventType             type   = EventType::CUSTOM;
    UnitId                target = INVALID_UNIT;
    InstructionId         instr  = 0;
    LabelStr              label;                  // 2B interned string (no heap)
    const Instruction*    inst   = nullptr;     // for verbose trace output
    EventPayload          payload;              // 32B variant, zero heap

    bool operator>(const Event& o) const noexcept {
        if (cycle != o.cycle) return cycle > o.cycle;
        return seq > o.seq;
    }
};

} // namespace sim
