#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

struct RawRes {
    std::string id;
    std::string cat;
    std::string unit;
    double raw_val = 0.0;
    double avg_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
};

inline RawRes finish_res(const char* id, const char* cat, const char* unit, double raw_val, std::vector<double> s) {
    if (s.empty()) return {id, cat, unit, raw_val, 0.0, 0.0, 0.0};
    double sum = 0.0;
    for (double v : s) sum += v;
    std::sort(s.begin(), s.end());
    size_t p95i = static_cast<size_t>(s.size() * 0.95);
    if (p95i >= s.size()) p95i = s.size() - 1;
    return {id, cat, unit, raw_val, sum / static_cast<double>(s.size()), s[p95i], s.back()};
}

inline void write_peel_json(const std::string& path, const char* engine, const std::vector<RawRes>& res) {
    std::ofstream f(path);
    f << "{\n  \"engine\": \"" << engine << "\",\n  \"tests\": [\n";
    for (size_t i = 0; i < res.size(); ++i) {
        const auto& r = res[i];
        double rv = std::isfinite(r.raw_val) ? r.raw_val : -999999.0;
        f << "    {\"id\":\"" << r.id << "\",\"cat\":\"" << r.cat << "\",\"unit\":\"" << r.unit
          << "\",\"raw_val\":" << rv
          << ",\"avg_ms\":" << r.avg_ms
          << ",\"p95_ms\":" << r.p95_ms
          << ",\"max_ms\":" << r.max_ms << "}"
          << (i + 1 < res.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

struct V3 { float x, y, z; };

inline std::vector<V3> make_icosahedron(float scale) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    float norm = std::sqrt(1.0f + t * t);
    float a = scale / norm;
    float b = (scale * t) / norm;
    return {
        {-a,  b,  0}, { a,  b,  0}, {-a, -b,  0}, { a, -b,  0},
        { 0, -a,  b}, { 0,  a,  b}, { 0, -a, -b}, { 0,  a, -b},
        { b,  0, -a}, { b,  0,  a}, {-b,  0, -a}, {-b,  0,  a}
    };
}

struct TriMeshData {
    std::vector<V3> verts;
    std::vector<uint32_t> indices;
};

inline TriMeshData make_grid_mesh(float y_base, float half_w, int divs, float amp) {
    TriMeshData m;
    int stride = divs + 1;
    m.verts.reserve(stride * stride);
    for (int z = 0; z <= divs; ++z) {
        float fz = -half_w + (2.0f * half_w * z) / divs;
        for (int x = 0; x <= divs; ++x) {
            float fx = -half_w + (2.0f * half_w * x) / divs;
            float y = y_base + amp * std::sin(fx * 0.25f) * std::cos(fz * 0.25f);
            m.verts.push_back({fx, y, fz});
        }
    }
    for (int z = 0; z < divs; ++z) {
        for (int x = 0; x < divs; ++x) {
            uint32_t i0 = z * stride + x;
            uint32_t i1 = i0 + 1;
            uint32_t i2 = i0 + stride;
            uint32_t i3 = i2 + 1;
            m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
            m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
        }
    }
    return m;
}

inline TriMeshData make_sphere_mesh(float cx, float cy, float cz, float radius, int segs) {
    TriMeshData m;
    for (int lat = 0; lat <= segs; ++lat) {
        float theta = static_cast<float>(lat) * 3.14159265f / segs;
        float st = std::sin(theta), ct = std::cos(theta);
        for (int lon = 0; lon <= segs; ++lon) {
            float phi = static_cast<float>(lon) * 2.0f * 3.14159265f / segs;
            float sp = std::sin(phi), cp = std::cos(phi);
            m.verts.push_back({cx + radius * st * cp, cy + radius * ct, cz + radius * st * sp});
        }
    }
    int stride = segs + 1;
    for (int lat = 0; lat < segs; ++lat) {
        for (int lon = 0; lon < segs; ++lon) {
            uint32_t i0 = lat * stride + lon;
            uint32_t i1 = i0 + 1;
            uint32_t i2 = i0 + stride;
            uint32_t i3 = i2 + 1;
            m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
            m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
        }
    }
    return m;
}
