#pragma once
// RngRegistry (v1.2): one place for every random stream in a run.
//
// Every stochastic module asks the registry for a stream by tag
// ("adhesion", "insert:<tag>", ...). Each stream is an independent
// std::mt19937_64 seeded with fnv1a64(tag, master_seed), so adding a new
// module never shifts the random numbers of an existing one, and the full
// state of every stream is saved/restored by the checkpoint (bit-exact
// restarts). This replaces the per-module default seeds of v1.1 (the
// adhesion model always used seed 42).
#include <cstdint>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace softflow {

/// FNV-1a 64-bit hash of `s`, salted with `seed`. Bit-exact across platforms.
inline uint64_t fnv1a64(const std::string& s, uint64_t seed) {
    uint64_t h = seed ^ 0xcbf29ce484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h ? h : 0x9e3779b97f4a7c15ull;
}

using RngStream = std::mt19937_64;

class RngRegistry {
public:
    RngRegistry() = default;
    explicit RngRegistry(uint64_t master_seed) : master_seed_(master_seed) {}

    void setMasterSeed(uint64_t s) { master_seed_ = s; }
    uint64_t masterSeed() const { return master_seed_; }

    /// Seed that a stream with this tag starts from.
    uint64_t seedFor(const std::string& tag) const { return fnv1a64(tag, master_seed_); }

    /// Stream for `tag`, created on first use. References stay valid
    /// (std::map nodes are stable).
    RngStream& stream(const std::string& tag) {
        auto it = streams_.find(tag);
        if (it == streams_.end()) it = streams_.emplace(tag, RngStream(seedFor(tag))).first;
        return it->second;
    }

    bool has(const std::string& tag) const { return streams_.count(tag) > 0; }
    std::vector<std::string> tags() const {
        std::vector<std::string> t;
        for (const auto& kv : streams_) t.push_back(kv.first);
        return t;
    }

    /// Serialise all stream states (text form of the standard engine state).
    std::string serialize() const {
        std::ostringstream os;
        os << master_seed_ << ' ' << streams_.size() << '\n';
        for (const auto& kv : streams_) os << kv.first.size() << ' ' << kv.first << ' ' << kv.second << '\n';
        return os.str();
    }
    bool deserialize(const std::string& s) {
        std::istringstream is(s);
        size_t n = 0;
        if (!(is >> master_seed_ >> n)) return false;
        streams_.clear();
        for (size_t i = 0; i < n; ++i) {
            size_t len = 0;
            if (!(is >> len)) return false;
            is.get();  // single space
            std::string tag(len, '\0');
            is.read(&tag[0], static_cast<std::streamsize>(len));
            RngStream eng;
            if (!(is >> eng)) return false;
            streams_.emplace(tag, eng);
        }
        return true;
    }

private:
    uint64_t master_seed_ = 0;
    std::map<std::string, RngStream> streams_;
};

} // namespace softflow
