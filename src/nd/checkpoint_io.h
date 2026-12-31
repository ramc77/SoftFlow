#pragma once
// SoftFlow 3.0: binary checkpoint streams for the 3D solver.
//
// A checkpoint holds the evolving state only (populations, particle
// positions and velocities, contact springs, bonds, random-number state,
// scalar fields, step counters). The setup (domain, meshes, receptors,
// ligands, parameters) is rebuilt by the same script before a restart, as
// in 2D; the reader checks the sizes so that a mismatched setup is refused
// with a message instead of read wrongly. Little-endian doubles, as on every
// machine SoftFlow builds on.
#include "../core/types.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace softflow::nd {

class CheckpointWriter {
public:
    explicit CheckpointWriter(const std::string& path) : out_(path, std::ios::binary) {
        if (!out_) throw std::runtime_error("checkpoint: cannot write " + path);
        raw("SF3DCKPT", 8);
        pod(std::uint32_t{2});   // format version (2: rigid ellipsoids)
    }
    void raw(const void* p, size_t n) { out_.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); }
    template <class T>
    void pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        raw(&v, sizeof(T));
    }
    void tag(const char* t) { std::uint32_t n = static_cast<std::uint32_t>(std::strlen(t)); pod(n); raw(t, n); }
    void str(const std::string& s) { pod(static_cast<std::uint64_t>(s.size())); raw(s.data(), s.size()); }
    template <class T>
    void vec(const std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        pod(static_cast<std::uint64_t>(v.size()));
        if (!v.empty()) raw(v.data(), v.size() * sizeof(T));
    }
    template <class T>
    void vec2(const std::vector<std::vector<T>>& v) {
        pod(static_cast<std::uint64_t>(v.size()));
        for (const auto& x : v) vec(x);
    }
    void close() {
        out_.flush();
        if (!out_) throw std::runtime_error("checkpoint: write failed");
    }

private:
    std::ofstream out_;
};

class CheckpointReader {
public:
    explicit CheckpointReader(const std::string& path) : in_(path, std::ios::binary), path_(path) {
        if (!in_) throw std::runtime_error("checkpoint: cannot read " + path);
        char m[8];
        raw(m, 8);
        if (std::memcmp(m, "SF3DCKPT", 8) != 0) throw std::runtime_error("checkpoint: " + path + " is not a 3D SoftFlow checkpoint");
        const auto v = pod<std::uint32_t>();
        if (v == 1)
            throw std::runtime_error("checkpoint: " + path + " is format 1 (before rigid ellipsoids); this "
                                     "build reads format 2, so restart that run with the build that wrote it");
        if (v != 2) throw std::runtime_error("checkpoint: unknown format version");
    }
    void raw(void* p, size_t n) {
        in_.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
        if (!in_) throw std::runtime_error("checkpoint: " + path_ + " ends early");
    }
    /// Step over n bytes without reading them, for a reader that wants only
    /// part of an array (the MPI path takes just its own slab of each field).
    void skip(size_t n) {
        if (!n) return;
        in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        if (!in_) throw std::runtime_error("checkpoint: " + path_ + " ends early");
    }
    template <class T>
    T pod() {
        T v;
        raw(&v, sizeof(T));
        return v;
    }
    template <class T>
    void pod(T& v) { raw(&v, sizeof(T)); }
    void tag(const char* t) {
        const auto n = pod<std::uint32_t>();
        std::string s(n, '\0');
        if (n) raw(s.data(), n);
        if (s != t) throw std::runtime_error(std::string("checkpoint: expected section ") + t + ", found " + s);
    }
    std::string str() {
        const auto n = pod<std::uint64_t>();
        std::string s(n, '\0');
        if (n) raw(s.data(), n);
        return s;
    }
    /// Read a vector; with expect >= 0 its size must match the setup.
    template <class T>
    void vec(std::vector<T>& v, std::int64_t expect = -1, const char* what = "array") {
        const auto n = pod<std::uint64_t>();
        if (expect >= 0 && static_cast<std::int64_t>(n) != expect)
            throw std::runtime_error(std::string("checkpoint: ") + what + " has " + std::to_string(n) +
                                     " entries, this setup has " + std::to_string(expect) +
                                     " (restart with the same setup as the run that saved it)");
        v.resize(n);
        if (n) raw(v.data(), n * sizeof(T));
    }
    template <class T>
    void vec2(std::vector<std::vector<T>>& v) {
        v.resize(pod<std::uint64_t>());
        for (auto& x : v) vec(x);
    }
    void expectSize(std::int64_t have, std::int64_t want, const char* what) {
        if (have != want)
            throw std::runtime_error(std::string("checkpoint: ") + what + ": saved " + std::to_string(have) +
                                     ", this setup " + std::to_string(want) +
                                     " (restart with the same setup as the run that saved it)");
    }
    bool atEnd() { return in_.peek() == std::char_traits<char>::eof(); }

private:
    std::ifstream in_;
    std::string path_;
};

}  // namespace softflow::nd
