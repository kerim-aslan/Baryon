#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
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

class BPLayerIface final : public BroadPhaseLayerInterface {
public:
    BPLayerIface() {
        mMap[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        mMap[Layers::MOVING] = BroadPhaseLayers::MOVING;
    }
    uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override { return mMap[l]; }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer l) const override {
        return l == BroadPhaseLayers::NON_MOVING ? "NON_MOVING" : "MOVING";
    }
#endif
private:
    BroadPhaseLayer mMap[Layers::NUM_LAYERS];
};
class ObjVsBP : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer l1, BroadPhaseLayer l2) const override {
        return l1 == Layers::NON_MOVING ? (l2 == BroadPhaseLayers::MOVING) : true;
    }
};
class ObjPair : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer l1, ObjectLayer l2) const override {
        return l1 == Layers::NON_MOVING ? (l2 == Layers::MOVING) : true;
    }
};

static float terrain_y(float x, float z) {
    return 2.5f * std::sin(x * 0.16f) * std::cos(z * 0.16f) + 1.2f * std::sin((x + z) * 0.09f);
}

static double run_once(int threads, bool ccd, int steps) {
    TempAllocatorImpl temp_alloc(16 * 1024 * 1024);
    JobSystemThreadPool jobs(cMaxPhysicsJobs, cMaxPhysicsBarriers, std::max(0, threads - 1));
    BPLayerIface bp;
    ObjVsBP obp;
    ObjPair op;
    PhysicsSystem phys;
    phys.Init(2048, 0, 8192, 8192, bp, obp, op);
    phys.SetGravity(Vec3(0, -9.81f, 0));

    // Fair solver iterations matching JoltPhysicsMulticoreScaling.pdf p.7 (4 vel + 1 pos)
    PhysicsSettings ps = phys.GetPhysicsSettings();
    ps.mNumVelocitySteps = 4;
    ps.mNumPositionSteps = 1;
    phys.SetPhysicsSettings(ps);

    // Build 32x32 quad = 2048-triangle wavy terrain mesh
    const int G = 32;
    VertexList verts;
    verts.reserve((G + 1) * (G + 1));
    for (int iz = 0; iz <= G; ++iz) {
        for (int ix = 0; ix <= G; ++ix) {
            float x = (ix - 16) * 2.5f;
            float z = (iz - 16) * 2.5f;
            verts.push_back(Float3(x, terrain_y(x, z), z));
        }
    }
    IndexedTriangleList tris;
    tris.reserve(G * G * 2);
    for (int iz = 0; iz < G; ++iz) {
        for (int ix = 0; ix < G; ++ix) {
            uint32 i00 = iz * (G + 1) + ix;
            uint32 i10 = i00 + 1;
            uint32 i01 = i00 + (G + 1);
            uint32 i11 = i01 + 1;
            tris.push_back(IndexedTriangle(i00, i01, i10));
            tris.push_back(IndexedTriangle(i10, i01, i11));
        }
    }
    MeshShapeSettings mesh_settings(verts, tris);
    RefConst<Shape> mesh_shape = mesh_settings.Create().Get();
    BodyCreationSettings mesh_bcs(mesh_shape, RVec3::sZero(), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING);
    mesh_bcs.mFriction = 0.5f;
    mesh_bcs.mRestitution = 0.1f;
    phys.GetBodyInterface().CreateAndAddBody(mesh_bcs, EActivation::DontActivate);

    // 484 convex shapes (22x22): Box, Sphere, Capsule
    RefConst<Shape> box_s = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
    RefConst<Shape> sph_s = new SphereShape(0.55f);
    RefConst<Shape> cap_s = new CapsuleShape(0.5f, 0.35f);
    for (int iz = 0; iz < 22; ++iz) {
        for (int ix = 0; ix < 22; ++ix) {
            float x = (ix - 10.5f) * 3.0f;
            float z = (iz - 10.5f) * 3.0f;
            float y = 10.0f + (float)((ix * 7 + iz * 13) % 5) * 1.2f;
            int kind = (ix + iz) % 3;
            RefConst<Shape> sh = (kind == 0) ? box_s : ((kind == 1) ? sph_s : cap_s);
            BodyCreationSettings bcs(sh, RVec3(x, y, z), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING);
            bcs.mFriction = 0.5f;
            bcs.mRestitution = 0.1f;
            bcs.mMotionQuality = ccd ? EMotionQuality::LinearCast : EMotionQuality::Discrete;
            bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
            bcs.mMassPropertiesOverride.mMass = 1.0f;
            phys.GetBodyInterface().CreateAndAddBody(bcs, EActivation::Activate);
        }
    }
    phys.OptimizeBroadPhase();

    const float dt = 1.0f / 60.0f;
    auto t0 = Clock::now();
    for (int s = 0; s < steps; ++s) {
        phys.Update(dt, 1, &temp_alloc, &jobs);
    }
    double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return (double)steps / sec; // steps / second
}

int main(int argc, char** argv) {
    RegisterDefaultAllocator();
    Factory::sInstance = new Factory();
    RegisterTypes();

    const char* out = argc > 1 ? argv[1] : "scale_jolt.json";
    int max_threads = argc > 2 ? std::atoi(argv[2]) : 12;
    const int steps = 300;
    const int trials = 2;

    std::vector<double> disc(max_threads), ccd_r(max_threads);
    for (int t = 1; t <= max_threads; ++t) {
        double best_d = 0.0, best_c = 0.0;
        for (int k = 0; k < trials; ++k) {
            best_d = std::max(best_d, run_once(t, false, steps));
            best_c = std::max(best_c, run_once(t, true, steps));
        }
        disc[t - 1] = best_d;
        ccd_r[t - 1] = best_c;
        std::printf("Jolt %2dT: discrete=%.1f steps/s, ccd=%.1f steps/s\n", t, best_d, best_c);
    }

    std::ofstream f(out);
    f << "{\n  \"engine\": \"JoltPhysics v5.7.0\",\n  \"discrete_sps\": [";
    for (int i = 0; i < max_threads; ++i) f << (i ? "," : "") << disc[i];
    f << "],\n  \"ccd_sps\": [";
    for (int i = 0; i < max_threads; ++i) f << (i ? "," : "") << ccd_r[i];
    f << "]\n}\n";

    UnregisterTypes();
    delete Factory::sInstance;
    return 0;
}
