#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace JPH;
using Clock = std::chrono::steady_clock;

namespace Layers {
    static constexpr ObjectLayer NON_MOVING = 0;
    static constexpr ObjectLayer MOVING = 1;
    static constexpr ObjectLayer NUM_LAYERS = 2;
}
namespace BroadPhaseLayers {
    static constexpr BroadPhaseLayer NON_MOVING(0);
    static constexpr BroadPhaseLayer MOVING(1);
    static constexpr uint NUM_LAYERS(2);
}

class BPLayerInterfaceImpl final : public BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        mMap[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        mMap[Layers::MOVING] = BroadPhaseLayers::MOVING;
    }
    uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer inLayer) const override { return mMap[inLayer]; }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer inLayer) const override {
        return inLayer == BroadPhaseLayers::NON_MOVING ? "NON_MOVING" : "MOVING";
    }
#endif
private:
    BroadPhaseLayer mMap[Layers::NUM_LAYERS];
};

class ObjVsBPFilter : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer l1, BroadPhaseLayer l2) const override {
        return l1 == Layers::NON_MOVING ? (l2 == BroadPhaseLayers::MOVING) : true;
    }
};

class ObjPairFilter : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer l1, ObjectLayer l2) const override {
        return l1 == Layers::NON_MOVING ? (l2 == Layers::MOVING) : true;
    }
};

struct SceneResult {
    std::string id;
    int bodies = 0;
    double avg_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
    double top_y = 0.0;
    std::vector<double> series_ms;
};

static void compute_stats(SceneResult& r) {
    double sum = 0.0;
    for (double v : r.series_ms) sum += v;
    r.avg_ms = sum / (double)r.series_ms.size();
    auto sorted = r.series_ms;
    std::sort(sorted.begin(), sorted.end());
    r.p95_ms = sorted[(size_t)(sorted.size() * 0.95) < sorted.size() ? (size_t)(sorted.size() * 0.95) : sorted.size() - 1];
    r.max_ms = sorted.back();
}

struct JoltCtx {
    TempAllocatorImpl temp_alloc;
    JobSystemThreadPool job_system;
    BPLayerInterfaceImpl bp_iface;
    ObjVsBPFilter obj_bp_filter;
    ObjPairFilter obj_pair_filter;
    PhysicsSystem phys;
    int body_count = 0;

    JoltCtx() : temp_alloc(16 * 1024 * 1024), job_system(cMaxPhysicsJobs, cMaxPhysicsBarriers, 3) {
        phys.Init(4096, 0, 16384, 16384, bp_iface, obj_bp_filter, obj_pair_filter);
        phys.SetGravity(Vec3(0, -9.81f, 0));
    }

    BodyID add_box(Vec3 he, RVec3 pos, bool dynamic, float friction = 0.5f, float restitution = 0.1f, RefConst<Shape> shared = nullptr) {
        RefConst<Shape> shape = shared ? shared : RefConst<Shape>(new BoxShape(he));
        BodyCreationSettings bcs(shape, pos, Quat::sIdentity(), dynamic ? EMotionType::Dynamic : EMotionType::Static, dynamic ? Layers::MOVING : Layers::NON_MOVING);
        bcs.mFriction = friction;
        bcs.mRestitution = restitution;
        if (dynamic) {
            bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
            bcs.mMassPropertiesOverride.mMass = 1.0f;
        }
        BodyID id = phys.GetBodyInterface().CreateAndAddBody(bcs, dynamic ? EActivation::Activate : EActivation::DontActivate);
        body_count++;
        return id;
    }

    BodyID add_sphere(float radius, RVec3 pos, float mass, Vec3 vel) {
        BodyCreationSettings bcs(new SphereShape(radius), pos, Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING);
        bcs.mFriction = 0.5f;
        bcs.mRestitution = 0.1f;
        bcs.mLinearVelocity = vel;
        bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = mass;
        BodyID id = phys.GetBodyInterface().CreateAndAddBody(bcs, EActivation::Activate);
        body_count++;
        return id;
    }
};

static SceneResult run_dense_pile_1000(double& ray_total_ms, int& ray_hits) {
    JoltCtx ctx;
    ctx.add_box(Vec3(50, 1, 50), RVec3(0, -1, 0), false);
    RefConst<Shape> box = new BoxShape(Vec3(0.45f, 0.45f, 0.45f));
    for (int iy = 0; iy < 10; ++iy)
        for (int ix = 0; ix < 10; ++ix)
            for (int iz = 0; iz < 10; ++iz)
                ctx.add_box(Vec3(0.45f, 0.45f, 0.45f), RVec3((ix - 4.5f) * 1.05f, 0.6f + iy * 1.05f, (iz - 4.5f) * 1.05f), true, 0.5f, 0.1f, box);
    ctx.phys.OptimizeBroadPhase();

    SceneResult r;
    r.id = "dense_pile_1000";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.phys.Update(dt, 1, &ctx.temp_alloc, &ctx.job_system);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        if (s == 59) {
            const int N = 10000;
            ray_hits = 0;
            const auto& nq = ctx.phys.GetNarrowPhaseQuery();
            auto rt0 = Clock::now();
            for (int i = 0; i < N; ++i) {
                float a = (float)i * 0.618034f * 6.2831853f;
                RVec3 from(std::cos(a) * 16.0f, 12.0f + (float)(i % 7) * 0.5f, std::sin(a) * 16.0f);
                RVec3 target(((i % 13) - 6.0f) * 0.6f, (float)(i % 5) * 0.8f, (((i / 13) % 13) - 6.0f) * 0.6f);
                Vec3 dir = Vec3(target - from).Normalized() * 60.0f;
                RRayCast ray{from, dir};
                RayCastResult hit;
                if (nq.CastRay(ray, hit)) ray_hits++;
            }
            ray_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - rt0).count();
        }
    }
    compute_stats(r);
    return r;
}

static SceneResult run_pyramid_3d() {
    JoltCtx ctx;
    ctx.add_box(Vec3(50, 1, 50), RVec3(0, -1, 0), false);
    RefConst<Shape> box = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
    for (int layer = 0; layer < 8; ++layer) {
        int n = 8 - layer;
        float half = (n - 1) * 0.525f;
        float y = 0.55f + layer * 1.02f;
        for (int ix = 0; ix < n; ++ix)
            for (int iz = 0; iz < n; ++iz)
                ctx.add_box(Vec3(0.5f, 0.5f, 0.5f), RVec3(ix * 1.05f - half, y, iz * 1.05f - half), true, 0.5f, 0.1f, box);
    }
    ctx.add_sphere(1.5f, RVec3(0, 4.0f, 14.0f), 50.0f, Vec3(0, 0, -18.0f));
    ctx.phys.OptimizeBroadPhase();

    SceneResult r;
    r.id = "pyramid_3d";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.phys.Update(dt, 1, &ctx.temp_alloc, &ctx.job_system);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    compute_stats(r);
    return r;
}

static SceneResult run_tall_stack_20() {
    JoltCtx ctx;
    ctx.add_box(Vec3(50, 1, 50), RVec3(0, -1, 0), false);
    RefConst<Shape> box = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
    BodyID top;
    for (int i = 0; i < 20; ++i)
        top = ctx.add_box(Vec3(0.5f, 0.5f, 0.5f), RVec3(0, 0.5f + i * 1.001f, 0), true, 0.6f, 0.0f, box);
    ctx.phys.OptimizeBroadPhase();

    SceneResult r;
    r.id = "tall_stack_20";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 240; ++s) {
        auto t0 = Clock::now();
        ctx.phys.Update(dt, 1, &ctx.temp_alloc, &ctx.job_system);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    r.top_y = ctx.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY();
    compute_stats(r);
    return r;
}

static SceneResult run_multi_island_grid() {
    JoltCtx ctx;
    ctx.add_box(Vec3(80, 1, 80), RVec3(0, -1, 0), false);
    RefConst<Shape> box = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
    for (int gx = 0; gx < 5; ++gx)
        for (int gz = 0; gz < 5; ++gz) {
            float bx = (gx - 2.0f) * 12.0f;
            float bz = (gz - 2.0f) * 12.0f;
            for (int iy = 0; iy < 10; ++iy)
                ctx.add_box(Vec3(0.5f, 0.5f, 0.5f), RVec3(bx, 0.55f + iy * 1.02f, bz), true, 0.5f, 0.1f, box);
        }
    ctx.phys.OptimizeBroadPhase();

    SceneResult r;
    r.id = "multi_island_grid";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.phys.Update(dt, 1, &ctx.temp_alloc, &ctx.job_system);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    compute_stats(r);
    return r;
}

int main(int argc, char** argv) {
    RegisterDefaultAllocator();
    Factory::sInstance = new Factory();
    RegisterTypes();

    const char* out = argc > 1 ? argv[1] : "jolt_results.json";
    double ray_ms = 0.0;
    int ray_hits = 0;
    std::vector<SceneResult> results;
    results.push_back(run_dense_pile_1000(ray_ms, ray_hits));
    results.push_back(run_pyramid_3d());
    results.push_back(run_tall_stack_20());
    results.push_back(run_multi_island_grid());

    std::ofstream f(out);
    f << "{\n  \"engine\": \"JoltPhysics v5.7.0\",\n  \"scenes\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        f << "    {\"id\":\"" << r.id << "\",\"bodies\":" << r.bodies
          << ",\"avg_ms\":" << r.avg_ms << ",\"p95_ms\":" << r.p95_ms
          << ",\"max_ms\":" << r.max_ms << ",\"top_y\":" << r.top_y << ",\"series_ms\":[";
        for (size_t j = 0; j < r.series_ms.size(); ++j) {
            if (j) f << ",";
            f << r.series_ms[j];
        }
        f << "]}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    f << "  ],\n  \"raycast\": {\"rays\":10000,\"hits\":" << ray_hits
      << ",\"total_ms\":" << ray_ms << ",\"rays_per_sec\":" << (10000.0 / (ray_ms / 1000.0)) << "}\n}\n";
    UnregisterTypes();
    delete Factory::sInstance;
    std::printf("JoltPhysics done -> %s\n", out);
    return 0;
}
