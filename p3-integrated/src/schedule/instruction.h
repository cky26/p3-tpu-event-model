#pragma once
#include "core/types.h"
#include <cstring>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sim {

// ---------------------------------------------------------------------------
// NodeKind — ASTRA-sim Execution Trace (ET) node classification.
//
// Every instruction now carries an explicit kind so teams can reason about
// what a schedule contains without parsing op name strings.
//
// Mapping:
//   COMPUTE       — tensor math executed on a compute unit
//                   (gemm, scale, rowmax, silu, normalize, ...)
//   MEMORY        — any data movement, on-chip or off-chip
//                   (dma_load, dma_store, dma_stage, sram_copy,
//                    transpose, init_fill, scatter, gather, ...)
//   COMMUNICATION — inter-chip collective ops (future multi-chip extension)
//                   (allreduce, allgather, reduce_scatter, send, recv, ...)
//
// Use infer_node_kind(op_name) to auto-classify based on op name.
// The Builder sets this automatically; YAML can override with a 'kind' field.
// ---------------------------------------------------------------------------
enum class NodeKind : uint8_t {
    COMPUTE       = 0,
    MEMORY        = 1,
    COMMUNICATION = 2,
};

inline const char* to_string(NodeKind k) {
    switch (k) {
        case NodeKind::COMPUTE:       return "compute";
        case NodeKind::MEMORY:        return "memory";
        case NodeKind::COMMUNICATION: return "communication";
    }
    return "compute";
}

// Classify an op name into its NodeKind.
// Builder calls this automatically so builder code doesn't need to repeat it.
inline NodeKind infer_node_kind(const std::string& op) {
    // Memory: HBM loads/stores, on-chip SRAM moves, staging, scatter/gather
    if (op == "dma_load"          || op == "dma_store"         ||
        op == "dma_stage"         || op == "sram_copy"         ||
        op == "transpose"         || op == "init_fill"         ||
        op == "embedding_lookup"  || op == "scatter"           ||
        op == "gather"            || op == "kv_stage_release"  ||
        op == "gather_select"     || op == "select_last_token")
        return NodeKind::MEMORY;
    // Communication: inter-chip collectives (stub for future multi-chip)
    if (op == "allreduce"         || op == "allgather"         ||
        op == "reduce_scatter"    || op == "all_to_all"        ||
        op == "send"              || op == "recv")
        return NodeKind::COMMUNICATION;
    return NodeKind::COMPUTE;
}

// ---------------------------------------------------------------------------
// SmallStr — unchanged from original
// ---------------------------------------------------------------------------
template<int TAG, typename Code = uint8_t>
class SmallStr {
public:
    SmallStr() = default;
    SmallStr(const std::string& s) : code_(intern(s)) {}
    SmallStr(std::string&&      s) : code_(intern(s)) {}
    SmallStr(const char*        s) : code_(intern(s)) {}
    SmallStr& operator=(const std::string& s) { code_ = intern(s); return *this; }
    SmallStr& operator=(std::string&&      s) { code_ = intern(s); return *this; }
    SmallStr& operator=(const char*        s) { code_ = intern(s); return *this; }
    operator const std::string&() const { return pool().str(code_); }
    bool operator==(const SmallStr&    o) const { return code_ == o.code_; }
    bool operator!=(const SmallStr&    o) const { return code_ != o.code_; }
    bool operator==(const std::string& o) const { return pool().str(code_) == o; }
    bool operator!=(const std::string& o) const { return !(*this == o); }
    bool operator==(const char*        o) const { return pool().str(code_) == o; }
    bool operator!=(const char*        o) const { return !(*this == o); }
    std::string operator+(const char*        r) const { return str() + r; }
    std::string operator+(const std::string& r) const { return str() + r; }
    friend std::string operator+(const char*        l, const SmallStr& r) { return std::string(l) + r.str(); }
    friend std::string operator+(const std::string& l, const SmallStr& r) { return l + r.str(); }
    const std::string& str()   const { return pool().str(code_); }
    bool               empty() const { return code_ == 0; }
    Code               code()  const { return code_; }
    std::size_t size()   const { return str().size(); }
    std::string substr(std::size_t pos, std::size_t len = std::string::npos) const { return str().substr(pos, len); }
    std::size_t find(const std::string& s, std::size_t pos = 0) const { return str().find(s, pos); }
    std::size_t find(const char* s,        std::size_t pos = 0) const { return str().find(s, pos); }
private:
    struct Pool {
        std::vector<std::string>               table;
        std::unordered_map<std::string, Code>  index;
        Pool() { table.push_back(""); index[""] = 0; }
        Code intern(const std::string& s) {
            auto it = index.find(s);
            if (it != index.end()) return it->second;
            auto idx = static_cast<Code>(table.size());
            table.push_back(s); index[s] = idx;
            return idx;
        }
        const std::string& str(Code c) const { return table[c]; }
    };
    static Pool& pool() { static Pool p; return p; }
    static Code intern(const std::string& s) { return pool().intern(s); }
    Code code_ = 0;
};

using OpStr    = SmallStr<0>;
using UnitStr  = SmallStr<1>;
using LabelStr = SmallStr<2, uint16_t>;
using KeyStr   = SmallStr<3>;

// ---------------------------------------------------------------------------
// CompactParamVal — unchanged from original
// ---------------------------------------------------------------------------
class CompactParamVal {
public:
    enum Type : uint8_t { T_INT64 = 0, T_DOUBLE, T_STRING, T_BOOL };
    CompactParamVal()                    : type_(T_INT64)  { data_.i = 0; }
    CompactParamVal(int64_t       v)     : type_(T_INT64)  { data_.i = v; }
    CompactParamVal(double        v)     : type_(T_DOUBLE) { data_.d = v; }
    CompactParamVal(bool          v)     : type_(T_BOOL)   { data_.b = v; }
    CompactParamVal(const std::string& v): type_(T_STRING) { alloc(v.data(), v.size()); }
    CompactParamVal(std::string&&      v): type_(T_STRING) { alloc(v.data(), v.size()); }
    CompactParamVal(const char*        v): type_(T_STRING) { alloc(v, std::strlen(v)); }
    CompactParamVal(const CompactParamVal& o) : type_(o.type_) {
        if (type_ == T_STRING) alloc(o.data_.s, std::strlen(o.data_.s));
        else data_.i = o.data_.i;
    }
    CompactParamVal(CompactParamVal&& o) noexcept : type_(o.type_), data_(o.data_) { o.type_=T_INT64; o.data_.i=0; }
    ~CompactParamVal() { if (type_ == T_STRING) delete[] data_.s; }
    CompactParamVal& operator=(const CompactParamVal& o) { if (this!=&o){ this->~CompactParamVal(); new(this) CompactParamVal(o); } return *this; }
    CompactParamVal& operator=(CompactParamVal&& o) noexcept { if (this!=&o){ this->~CompactParamVal(); new(this) CompactParamVal(std::move(o)); } return *this; }
    CompactParamVal& operator=(int64_t v)            { if(type_==T_STRING)delete[]data_.s; type_=T_INT64;  data_.i=v; return *this; }
    CompactParamVal& operator=(double  v)            { if(type_==T_STRING)delete[]data_.s; type_=T_DOUBLE; data_.d=v; return *this; }
    CompactParamVal& operator=(bool    v)            { if(type_==T_STRING)delete[]data_.s; type_=T_BOOL;   data_.b=v; return *this; }
    CompactParamVal& operator=(const std::string& v) { if(type_==T_STRING)delete[]data_.s; type_=T_STRING; alloc(v.data(),v.size()); return *this; }
    CompactParamVal& operator=(std::string&& v)      { return *this=static_cast<const std::string&>(v); }
    CompactParamVal& operator=(const char*   v)      { if(type_==T_STRING)delete[]data_.s; type_=T_STRING; alloc(v,std::strlen(v)); return *this; }
    Type           type()          const { return type_; }
    bool           is_string()     const { return type_ == T_STRING; }
    const int64_t* get_int_if()    const { return type_==T_INT64  ? &data_.i : nullptr; }
    const double*  get_double_if() const { return type_==T_DOUBLE ? &data_.d : nullptr; }
    const bool*    get_bool_if()   const { return type_==T_BOOL   ? &data_.b : nullptr; }
    const char*    get_cstr()      const { return type_==T_STRING ? data_.s  : nullptr; }
    int64_t*       get_int_if()          { return type_==T_INT64  ? &data_.i : nullptr; }
    double*        get_double_if()       { return type_==T_DOUBLE ? &data_.d : nullptr; }
private:
    void alloc(const char* s, std::size_t n) { data_.s = new char[n+1]; std::memcpy(data_.s, s, n+1); }
    Type type_;
    union Data { int64_t i; double d; bool b; char* s; } data_;
};

using ParamVal = CompactParamVal;

// ---------------------------------------------------------------------------
// ParamMap — unchanged from original
// ---------------------------------------------------------------------------
class ParamMap {
public:
    using value_type     = std::pair<KeyStr, ParamVal>;
    using storage        = std::vector<value_type>;
    using iterator       = storage::iterator;
    using const_iterator = storage::const_iterator;
    ParamMap() = default;
    ParamMap(std::initializer_list<value_type> init) : data_(init) {}
    iterator       begin()       { return data_.begin(); }
    iterator       end()         { return data_.end(); }
    const_iterator begin() const { return data_.begin(); }
    const_iterator end()   const { return data_.end(); }
    iterator find(const std::string& k) {
        uint8_t code = KeyStr(k).code();
        for (auto it = data_.begin(); it != data_.end(); ++it)
            if (it->first.code() == code) return it;
        return data_.end();
    }
    const_iterator find(const std::string& k) const {
        uint8_t code = KeyStr(k).code();
        for (auto it = data_.begin(); it != data_.end(); ++it)
            if (it->first.code() == code) return it;
        return data_.end();
    }
    ParamVal& operator[](const std::string& k) {
        uint8_t code = KeyStr(k).code();
        for (auto& kv : data_) if (kv.first.code() == code) return kv.second;
        data_.emplace_back(k, ParamVal{});
        return data_.back().second;
    }
    std::size_t count(const std::string& k) const { return find(k)==end() ? 0u : 1u; }
    std::size_t size()  const { return data_.size(); }
    bool        empty() const { return data_.empty(); }
    void        shrink() { storage{data_}.swap(data_); }
private:
    storage data_;
};

inline int64_t pget_int(const ParamMap& p, const std::string& k, int64_t def = 0) {
    auto it = p.find(k); if (it == p.end()) return def;
    if (auto* v = it->second.get_int_if())    return *v;
    if (auto* v = it->second.get_double_if()) return static_cast<int64_t>(*v);
    return def;
}
inline double pget_dbl(const ParamMap& p, const std::string& k, double def = 0.0) {
    auto it = p.find(k); if (it == p.end()) return def;
    if (auto* v = it->second.get_double_if()) return *v;
    if (auto* v = it->second.get_int_if())    return static_cast<double>(*v);
    return def;
}
inline std::string pget_str(const ParamMap& p, const std::string& k, const std::string& def = "") {
    auto it = p.find(k); if (it == p.end()) return def;
    const char* s = it->second.get_cstr(); return s ? std::string(s) : def;
}
inline bool pget_bool(const ParamMap& p, const std::string& k, bool def = false) {
    auto it = p.find(k); if (it == p.end()) return def;
    if (auto* v = it->second.get_bool_if()) return *v;
    return def;
}

// ---------------------------------------------------------------------------
// Instruction — now carries NodeKind.
//
// Memory layout (64-bit) with NodeKind:
//   id(4) kind(1) op(1) unit(1) label(2) + 1B pad + params(24) depends_on(24)
//   = 58 bytes (vs 56 before — 2 bytes added for kind + natural alignment)
// ---------------------------------------------------------------------------
struct Instruction {
    InstructionId id   = 0;
    NodeKind      kind = NodeKind::COMPUTE;  // NEW: ASTRA-sim ET node type
    OpStr         op;
    UnitStr       unit;
    LabelStr      label;
    ParamMap      params;
    std::vector<InstructionId> depends_on;
};

} // namespace sim
