#include "peel_common.hpp"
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
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>

using namespace JPH;
using Clock = std::chrono::steady_clock;

namespace Layers { static constexpr ObjectLayer NON_MOVING = 0, MOVING = 1, NUM = 2; }
namespace BPL { static constexpr BroadPhaseLayer NON_MOVING(0), MOVING(1); }
class BPIface final : public BroadPhaseLayerInterface {
public:
    BPIface() { m[0] = BPL::NON_MOVING; m[1] = BPL::MOVING; }
    uint GetNumBroadPhaseLayers() const override { return 2; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override { return m[l]; }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer l) const override { return l == BPL::NON_MOVING ? "NON_MOVING" : "MOVING"; }
#endif
private:
    BroadPhaseLayer m[2];
};
class ObjVsBP : public ObjectVsBroadPhaseLayerFilter { public: bool ShouldCollide(ObjectLayer l1, BroadPhaseLayer l2) const override { return l1 == 0 ? (l2 == BPL::MOVING) : true; } };
class ObjPair : public ObjectLayerPairFilter { public: bool ShouldCollide(ObjectLayer l1, ObjectLayer l2) const override { return l1 == 0 ? (l2 == 1) : true; } };

struct JCtx {
    TempAllocatorImplWithMallocFallback temp;
    JobSystemThreadPool jobs;
    BPIface bp; ObjVsBP obp; ObjPair op;
    PhysicsSystem phys;
    JCtx() : temp(64 * 1024 * 1024), jobs(cMaxPhysicsJobs, cMaxPhysicsBarriers, 3) {
        phys.Init(16384, 0, 65536, 65536, bp, obp, op);
        phys.SetGravity(Vec3(0, -9.81f, 0));
    }
    BodyID add(RefConst<Shape> sh, RVec3 pos, Quat q, bool dyn, float mass = 1.0f, float mu = 0.6f, float e = 0.0f, bool ccd = false, Vec3 vel = Vec3::sZero(), Vec3 ang = Vec3::sZero()) {
        BodyCreationSettings bcs(sh, pos, q, dyn ? EMotionType::Dynamic : EMotionType::Static, dyn ? Layers::MOVING : Layers::NON_MOVING);
        bcs.mFriction = mu; bcs.mRestitution = e; bcs.mLinearVelocity = vel; bcs.mAngularVelocity = ang;
        if (ccd) bcs.mMotionQuality = EMotionQuality::LinearCast;
        if (dyn) { bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia; bcs.mMassPropertiesOverride.mMass = mass; }
        return phys.GetBodyInterface().CreateAndAddBody(bcs, dyn ? EActivation::Activate : EActivation::DontActivate);
    }
    RefConst<Shape> make_box(float hx, float hy, float hz) {
        float cr = std::min(0.05f, std::min(hx, std::min(hy, hz)) * 0.5f);
        return new BoxShape(Vec3(hx, hy, hz), cr);
    }
    void add_ground(float hw = 50.0f) { add(new BoxShape(Vec3(hw, 0.5f, hw)), RVec3(0, -0.5f, 0), Quat::sIdentity(), false); }
    void add_box_container(float h, float side, float depth) {
        add(make_box(depth, side, depth), RVec3(0, -side, 0), Quat::sIdentity(), false);
        add(make_box(side, h, depth), RVec3(depth, h, 0), Quat::sIdentity(), false);
        add(make_box(side, h, depth), RVec3(-depth, h, 0), Quat::sIdentity(), false);
        add(make_box(depth, h, side), RVec3(0, h, depth), Quat::sIdentity(), false);
        add(make_box(depth, h, side), RVec3(0, h, -depth), Quat::sIdentity(), false);
    }
    RefConst<Shape> make_convex(float scale) {
        auto v = make_icosahedron(scale);
        Array<Vec3> jv; jv.reserve(v.size());
        for (auto& p : v) jv.push_back(Vec3(p.x, p.y, p.z));
        return ConvexHullShapeSettings(jv, 0.01f).Create().Get();
    }
    RefConst<Shape> make_mesh(const TriMeshData& td) {
        TriangleList tl; tl.reserve(td.indices.size() / 3);
        for (size_t i = 0; i < td.indices.size(); i += 3) {
            auto& a = td.verts[td.indices[i]];
            auto& b = td.verts[td.indices[i + 1]];
            auto& c = td.verts[td.indices[i + 2]];
            tl.push_back(Triangle(Float3(a.x, a.y, a.z), Float3(b.x, b.y, b.z), Float3(c.x, c.y, c.z)));
        }
        return MeshShapeSettings(tl).Create().Get();
    }
    std::vector<double> step_n(int n) {
        phys.OptimizeBroadPhase();
        std::vector<double> s; s.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto t0 = Clock::now();
            phys.Update(1.0f / 60.0f, 1, &temp, &jobs);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        return s;
    }
};

static void run_cat_ccd(std::vector<RawRes>& out) {
    const float TWOPI = 6.28318530718f;
    // 1. CCDTest_DynamicsVsStatics_01
    {
        JCtx c; c.add_box_container(4.0f, 0.01f, 10.0f);
        RefConst<Shape> sh = new BoxShape(Vec3(1, 1, 1));
        std::vector<BodyID> ids;
        for (int i = 0; i < 10; ++i) {
            float a = i * TWOPI / 10.0f;
            Vec3 p(std::cos(a) * 5.0f, 5.0f, std::sin(a) * 5.0f);
            Vec3 d(p.GetX(), 0, p.GetZ()); d = d.Normalized();
            ids.push_back(c.add(sh, RVec3(p), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, d * 400.0f));
        }
        auto s = c.step_n(20);
        double max_r = 0.0;
        for (auto id : ids) { RVec3 p = c.phys.GetBodyInterface().GetCenterOfMassPosition(id); max_r = std::max(max_r, std::hypot((double)p.GetX(), (double)p.GetZ())); }
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_01", "CCD", "m", max_r, s));
    }
    // 2. CCDTest_DynamicsVsStatics_02
    {
        JCtx c; c.add_box_container(4.0f, 0.01f, 10.0f);
        RefConst<Shape> sh = new BoxShape(Vec3(0.4f, 0.4f, 0.4f));
        std::vector<BodyID> ids;
        for (int i = 0; i < 30; ++i) {
            float a = i * TWOPI / 30.0f;
            Vec3 p(std::cos(a) * 5.0f, 5.0f, std::sin(a) * 5.0f);
            Vec3 d(p.GetX(), 0, p.GetZ()); d = d.Normalized();
            ids.push_back(c.add(sh, RVec3(p), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, d * 200.0f));
        }
        auto s = c.step_n(20);
        double max_r = 0.0;
        for (auto id : ids) { RVec3 p = c.phys.GetBodyInterface().GetCenterOfMassPosition(id); max_r = std::max(max_r, std::hypot((double)p.GetX(), (double)p.GetZ())); }
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_02", "CCD", "m", max_r, s));
    }
    // 3. CCDTest_DynamicsVsStatics_03
    {
        JCtx c; c.add(c.make_mesh(make_grid_mesh(0.0f, 30.0f, 16, 0.0f)), RVec3::sZero(), Quat::sIdentity(), false);
        RefConst<Shape> sh = c.make_box(0.04f, 4.0f, 0.04f);
        std::vector<BodyID> ids;
        for (int i = 0; i < 40; ++i) {
            float a = i * TWOPI / 40.0f;
            Vec3 p(std::cos(a) * 5.0f, 10.0f, std::sin(a) * 5.0f);
            Vec3 d(p.GetX(), 0, p.GetZ()); d = d.Normalized();
            ids.push_back(c.add(sh, RVec3(p), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, d * 4.0f));
        }
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_03", "CCD", "m", min_y, s));
    }
    // 4. CCDTest_DynamicsVsStatics_04
    {
        JCtx c; c.add(c.make_mesh(make_grid_mesh(0.0f, 40.0f, 24, 2.0f)), RVec3::sZero(), Quat::sIdentity(), false);
        RefConst<Shape> sh = c.make_convex(0.5f);
        std::vector<BodyID> ids;
        for (int x = 0; x < 32; ++x) for (int z = 0; z < 32; ++z) {
            float px = -30.0f + x * (60.0f / 31.0f);
            float pz = -30.0f + z * (60.0f / 31.0f);
            ids.push_back(c.add(sh, RVec3(px, 10.0f, pz), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, Vec3(0, -100, 0)));
        }
        auto s = c.step_n(30);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_04", "CCD", "m", min_y, s));
    }
    // 5. CCDTest_DynamicsVsStatics_05
    {
        JCtx c; c.add(c.make_mesh(make_sphere_mesh(0, 10, 0, 5.0f, 20)), RVec3::sZero(), Quat::sIdentity(), false);
        BodyID b = c.add(new BoxShape(Vec3(1, 1, 1)), RVec3(0, 10, 50), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, Vec3(0, 0, -1500));
        auto s = c.step_n(20);
        double z = c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetZ();
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_05", "CCD", "m", z, s));
    }
    // 6. CCDTest_DynamicsVsStatics_06
    {
        JCtx c; c.add(c.make_mesh(make_grid_mesh(1.0f, 40.0f, 24, 0.0f)), RVec3::sZero(), Quat::sIdentity(), false);
        RefConst<Shape> sh = c.make_convex(0.15f);
        std::vector<BodyID> ids;
        for (int x = 0; x < 32; ++x) for (int z = 0; z < 32; ++z) {
            float px = -35.0f + x * (70.0f / 31.0f);
            float pz = -35.0f + z * (70.0f / 31.0f);
            ids.push_back(c.add(sh, RVec3(px, 20.0f, pz), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, Vec3(0, -100, 0)));
        }
        auto s = c.step_n(30);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_06", "CCD", "m", min_y, s));
    }
    // 7. CCDTest_DynamicsVsStatics_BehaviorAfterImpact
    {
        JCtx c; c.add(c.make_mesh(make_grid_mesh(1.0f, 40.0f, 24, 0.0f)), RVec3::sZero(), Quat::sIdentity(), false);
        RefConst<Shape> sh = c.make_convex(0.15f);
        std::vector<BodyID> ids;
        for (int x = 0; x < 2; ++x) for (int z = 0; z < 2; ++z) {
            ids.push_back(c.add(sh, RVec3(-3.0f + x * 6.0f, 20.0f, -3.0f + z * 6.0f), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, Vec3(-100, -200, 0)));
        }
        auto s = c.step_n(60);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_BehaviorAfterImpact", "CCD", "m", min_y, s));
    }
    // 8. CCDTest_DynamicDynamic_BoxVsStack
    {
        JCtx c; c.add_ground(60.0f);
        RefConst<Shape> sh = new BoxShape(Vec3(1, 1, 1));
        for (int i = 0; i < 20; ++i) c.add(sh, RVec3(0, 1.0f + i * 2.0f, 0), Quat::sIdentity(), true, 1.0f);
        BodyID b = c.add(sh, RVec3(0, 10, 110), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, Vec3(0, 0, -1500));
        auto s = c.step_n(30);
        double z = c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetZ();
        out.push_back(finish_res("CCDTest_DynamicDynamic_BoxVsStack", "CCD", "m", z, s));
    }
    // 9. CCDTest_DynamicDynamic_AngularCCD
    {
        JCtx c; c.phys.SetGravity(Vec3::sZero());
        c.add(new BoxShape(Vec3(10.0f, 1.0f, 0.1f)), RVec3(0, 0, 0), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true, Vec3::sZero(), Vec3(0, 10, 0));
        BodyID t = c.add(new BoxShape(Vec3(0.1f, 1.0f, 1.0f)), RVec3(0, 0, 10), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true);
        auto s = c.step_n(60);
        RVec3 p = c.phys.GetBodyInterface().GetCenterOfMassPosition(t);
        double disp = Vec3(p - RVec3(0, 0, 10)).Length();
        out.push_back(finish_res("CCDTest_DynamicDynamic_AngularCCD", "CCD", "m", disp, s));
    }
    // 10. CCDTest_DynamicDynamic_CompoundCascade
    {
        JCtx c; c.add_ground();
        StaticCompoundShapeSettings cs;
        cs.AddShape(Vec3::sZero(), Quat::sIdentity(), new BoxShape(Vec3(1.5f, 0.5f, 0.5f)));
        cs.AddShape(Vec3::sZero(), Quat::sIdentity(), new BoxShape(Vec3(0.5f, 0.5f, 1.5f)));
        RefConst<Shape> sh = cs.Create().Get();
        std::vector<BodyID> ids;
        for (int i = 0; i < 100; ++i) ids.push_back(c.add(sh, RVec3(0, 2.0f + i * 2.0f, 0), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("CCDTest_DynamicDynamic_CompoundCascade", "CCD", "m", min_y, s));
    }
    // 11. CCDTest_DynamicDynamic_ConvexCascade
    {
        JCtx c; c.add_ground();
        RefConst<Shape> cv = c.make_convex(0.8f);
        RefConst<Shape> bx = new BoxShape(Vec3(10.0f, 0.1f, 10.0f));
        std::vector<BodyID> ids;
        for (int i = 0; i < 100; ++i) ids.push_back(c.add((i & 1) ? cv : bx, RVec3(0, 2.0f + i * 2.0f, 0), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, true));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("CCDTest_DynamicDynamic_ConvexCascade", "CCD", "m", min_y, s));
    }
    // 12. CCDTest_DynamicDynamic_PileOfThinBoxes
    {
        JCtx c; c.add_ground();
        RefConst<Shape> bx = new BoxShape(Vec3(10.0f, 0.1f, 10.0f));
        BodyID top;
        for (int i = 0; i < 64; ++i) top = c.add(bx, RVec3(0, 0.1f + i * 0.2f, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        double top_y = c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY();
        out.push_back(finish_res("CCDTest_DynamicDynamic_PileOfThinBoxes", "CCD", "m", top_y, s));
    }
    // 13. CCDTest_DynamicDynamic_PileOfThinBoxes2
    {
        JCtx c; c.add_ground();
        const float h = 0.01f; float y = h;
        BodyID top;
        for (int i = 0; i < 64; ++i) {
            float coeff = 1.0f - 0.75f * (float(i) / 63.0f);
            top = c.add(c.make_box(coeff, h, coeff), RVec3(0, y, 0), Quat::sIdentity(), true, 1.0f);
            y += h * 2.0f;
        }
        auto s = c.step_n(120);
        double top_y = c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY();
        out.push_back(finish_res("CCDTest_DynamicDynamic_PileOfThinBoxes2", "CCD", "m", top_y, s));
    }
}

#include <cstdarg>

static void TraceImpl(const char* fmt, ...) {
    va_list list; va_start(list, fmt);
    std::vfprintf(stderr, fmt, list);
    std::fprintf(stderr, "\n");
    va_end(list);
}
#ifdef JPH_ENABLE_ASSERTS
static bool AssertFailedImpl(const char* expr, const char* msg, const char* file, uint line) {
    std::fprintf(stderr, "JPH_ASSERT: %s:%u: (%s) %s\n", file, line, expr, msg ? msg : "");
    return true;
}
#endif

static void run_cat_behavior(std::vector<RawRes>& out) {
    // 1-3: DominosHighFriction, DominosLowFriction, DominosEx
    auto run_dominos = [&](const char* id, int n, float mu, bool curved) {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new BoxShape(Vec3(0.1f, 1.0f, 0.4f));
        BodyID first, last;
        for (int i = 0; i < n; ++i) {
            float a = curved ? i * 0.12f : 0.0f;
            float r = curved ? 8.0f : 0.0f;
            RVec3 pos = curved ? RVec3(std::cos(a) * r, 1.0f, std::sin(a) * r) : RVec3(i * 1.1f, 1.0f, 0.0f);
            Quat q = curved ? Quat::sRotation(Vec3::sAxisY(), -a + 1.5708f) : Quat::sIdentity();
            if (i == 0) q = q * Quat::sRotation(Vec3::sAxisZ(), -0.25f);
            BodyID b = c.add(sh, pos, q, true, 1.0f, mu, 0.0f);
            if (i == 0) first = b;
            last = b;
        }
        c.phys.GetBodyInterface().SetAngularVelocity(first, Vec3(0, 0, -3.0f));
        auto s = c.step_n(180);
        RVec3 lp = c.phys.GetBodyInterface().GetCenterOfMassPosition(last);
        out.push_back(finish_res(id, "Behavior", "m", lp.GetY(), s));
    };
    run_dominos("DominosHighFriction", 20, 0.8f, false);
    run_dominos("DominosLowFriction", 20, 0.1f, false);
    run_dominos("DominosEx", 30, 0.5f, true);

    // 4-5: CapsuleStack, CapsuleStack2
    auto run_cap_stack = [&](const char* id, int n, float r, float hh) {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new CapsuleShape(hh, r);
        BodyID top;
        for (int i = 0; i < n; ++i) top = c.add(sh, RVec3(0, (r + hh) + i * 2.0f * (r + hh), 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY(), s));
    };
    run_cap_stack("CapsuleStack", 8, 0.4f, 0.4f);
    run_cap_stack("CapsuleStack2", 12, 0.25f, 0.5f);

    // 6. BoxTower
    {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
        BodyID top;
        for (int i = 0; i < 30; ++i) top = c.add(sh, RVec3(0, 0.5f + i * 1.001f, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("BoxTower", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY(), s));
    }
    // 7. StackedSpheres
    {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new SphereShape(0.5f);
        BodyID top;
        for (int i = 0; i < 8; ++i) top = c.add(sh, RVec3(0, 0.5f + i * 1.0f, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("StackedSpheres", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY(), s));
    }
    // 8. StackedCapsules
    {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new CapsuleShape(0.5f, 0.3f);
        BodyID top;
        for (int i = 0; i < 8; ++i) {
            Quat q = Quat::sRotation(Vec3::sAxisZ(), 1.5708f) * Quat::sRotation(Vec3::sAxisX(), (i & 1) ? 1.5708f : 0.0f);
            top = c.add(sh, RVec3(0, 0.3f + i * 0.61f, 0), q, true, 1.0f);
        }
        auto s = c.step_n(180);
        out.push_back(finish_res("StackedCapsules", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY(), s));
    }
    // 9. InitialVelocities
    {
        JCtx c; c.add_ground();
        BodyID b = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 1.0f, 0), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, false, Vec3(5, 10, 0), Vec3(0, 15, 0));
        auto s = c.step_n(120);
        out.push_back(finish_res("InitialVelocities", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetX(), s));
    }
    // 10. GyroscopicPrecession
    {
        JCtx c; c.phys.SetGravity(Vec3::sZero());
        StaticCompoundShapeSettings cs;
        cs.AddShape(Vec3::sZero(), Quat::sIdentity(), new BoxShape(Vec3(1.5f, 0.2f, 0.2f)));
        cs.AddShape(Vec3(0, 0.8f, 0), Quat::sIdentity(), new BoxShape(Vec3(0.2f, 0.8f, 0.2f)));
        BodyID b = c.add(cs.Create().Get(), RVec3::sZero(), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, false, Vec3::sZero(), Vec3(15.0f, 0.5f, 0.0f));
        auto s = c.step_n(180);
        out.push_back(finish_res("GyroscopicPrecession", "Behavior", "rad/s", c.phys.GetBodyInterface().GetAngularVelocity(b).Length(), s));
    }
    // 11. HighMassRatioCollisions
    {
        JCtx c; c.add_ground();
        c.add(new BoxShape(Vec3(1, 1, 1)), RVec3(-5, 1, 0), Quat::sIdentity(), true, 1000.0f, 0.3f, 0.0f, false, Vec3(10, 0, 0));
        BodyID l = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 0.5f, 0), Quat::sIdentity(), true, 1.0f, 0.3f);
        auto s = c.step_n(120);
        out.push_back(finish_res("HighMassRatioCollisions", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(l).GetX(), s));
    }
    // 12. HighMassRatio
    {
        JCtx c; c.add_ground();
        BodyID l = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 0.5f, 0), Quat::sIdentity(), true, 1.0f);
        c.add(new BoxShape(Vec3(1, 1, 1)), RVec3(0, 2.02f, 0), Quat::sIdentity(), true, 1000.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("HighMassRatio", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(l).GetY(), s));
    }
    // 13. InitialPenetration
    {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
        std::vector<BodyID> ids;
        for (int i = 0; i < 8; ++i) ids.push_back(c.add(sh, RVec3(i * 0.05f, 0.5f + i * 0.1f, 0), Quat::sIdentity(), true, 1.0f));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("InitialPenetration", "Behavior", "m", min_y, s));
    }
    // 14-16: FrictionRamp, FrictionRamp2, FrictionRamp3
    auto run_ramp = [&](const char* id, float angle, float mu1, float mu2, bool sphere_vs_box) {
        JCtx c;
        Quat q = Quat::sRotation(Vec3::sAxisZ(), -angle);
        c.add(new BoxShape(Vec3(15.0f, 0.25f, 6.0f)), RVec3(0, 5.0f, 0), q, false, 0.0f, 1.0f);
        Vec3 start = Vec3(0, 5.0f, 0) + q * Vec3(-8.0f, 0.75f, 0);
        BodyID b1 = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(start + Vec3(0, 0, -2)), q, true, 1.0f, mu1);
        RefConst<Shape> s2 = sphere_vs_box ? RefConst<Shape>(new SphereShape(0.5f)) : RefConst<Shape>(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)));
        BodyID b2 = c.add(s2, RVec3(start + Vec3(0, 0, 2)), q, true, 1.0f, mu2);
        auto s = c.step_n(180);
        double dx = c.phys.GetBodyInterface().GetCenterOfMassPosition(b1).GetX() - c.phys.GetBodyInterface().GetCenterOfMassPosition(b2).GetX();
        out.push_back(finish_res(id, "Behavior", "m", dx, s));
    };
    run_ramp("FrictionRamp", 0.349066f, 0.05f, 0.85f, false);
    run_ramp("FrictionRamp2", 0.523599f, 0.2f, 0.9f, false);
    run_ramp("FrictionRamp3", 0.436332f, 0.5f, 0.5f, true);
    // 17. Restitution
    {
        JCtx c; c.add_ground();
        BodyID top_e;
        for (int i = 0; i < 5; ++i) {
            float e = i * 0.25f;
            top_e = c.add(new SphereShape(0.5f), RVec3((i - 2) * 2.0f, 10.0f, 0), Quat::sIdentity(), true, 1.0f, 0.3f, e);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res("Restitution", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top_e).GetY(), s));
    }
    // 18. GravityRace
    {
        JCtx c; c.add_ground();
        BodyID b1 = c.add(new SphereShape(0.5f), RVec3(-2, 50, 0), Quat::sIdentity(), true, 1.0f);
        BodyID b2 = c.add(new SphereShape(0.5f), RVec3(2, 50, 0), Quat::sIdentity(), true, 100.0f);
        auto s = c.step_n(120);
        double dy = std::abs(c.phys.GetBodyInterface().GetCenterOfMassPosition(b1).GetY() - c.phys.GetBodyInterface().GetCenterOfMassPosition(b2).GetY());
        out.push_back(finish_res("GravityRace", "Behavior", "m", dy, s));
    }
    // 19-20: ConvexCompoundsChain, BoxCompoundsChain
    auto run_chain = [&](const char* id, bool use_cv) {
        JCtx c;
        RefConst<Shape> sh = use_cv ? c.make_convex(0.4f) : RefConst<Shape>(new BoxShape(Vec3(0.4f, 0.4f, 0.4f)));
        BodyID prev = c.add(sh, RVec3(0, 15, 0), Quat::sIdentity(), false);
        for (int i = 1; i <= 10; ++i) {
            BodyID cur = c.add(sh, RVec3(i * 1.0f, 15, 0), Quat::sIdentity(), true, 1.0f);
            PointConstraintSettings ps; ps.mPoint1 = ps.mPoint2 = RVec3((i - 0.5f) * 1.0f, 15, 0);
            c.phys.AddConstraint(ps.Create(*c.phys.GetBodyLockInterfaceNoLock().TryGetBody(prev), *c.phys.GetBodyLockInterfaceNoLock().TryGetBody(cur)));
            prev = cur;
        }
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(prev).GetY(), s));
    };
    run_chain("ConvexCompoundsChain", true);
    run_chain("BoxCompoundsChain", false);
    // 21. BoxOnRotatingPlanarMesh
    {
        JCtx c;
        BodyCreationSettings kbs(new BoxShape(Vec3(10.0f, 0.25f, 10.0f)), RVec3::sZero(), Quat::sIdentity(), EMotionType::Kinematic, Layers::MOVING);
        BodyID plat = c.phys.GetBodyInterface().CreateAndAddBody(kbs, EActivation::Activate);
        BodyID box = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 0.75f, 0), Quat::sIdentity(), true, 1.0f, 0.8f);
        c.phys.OptimizeBroadPhase();
        std::vector<double> s; s.reserve(120);
        for (int i = 0; i < 120; ++i) {
            float a = (i + 1) * 0.004f;
            c.phys.GetBodyInterface().MoveKinematic(plat, RVec3::sZero(), Quat::sRotation(Vec3::sAxisZ(), a), 1.0f / 60.0f);
            auto t0 = Clock::now();
            c.phys.Update(1.0f / 60.0f, 1, &c.temp, &c.jobs);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res("BoxOnRotatingPlanarMesh", "Behavior", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(box).GetY(), s));
    }
}

static void run_cat_contact(std::vector<RawRes>& out) {
    // 1. DynamicBoxVsLargeStaticSphere
    {
        JCtx c; c.add(new SphereShape(50.0f), RVec3(0, -50, 0), Quat::sIdentity(), false);
        BodyID b = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 1, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("DynamicBoxVsLargeStaticSphere", "Contact", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    // 2. DynamicConvexVsVeryLargeStaticSphere
    {
        JCtx c; c.add(new SphereShape(200.0f), RVec3(0, -200, 0), Quat::sIdentity(), false);
        BodyID b = c.add(c.make_convex(0.5f), RVec3(0, 1, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("DynamicConvexVsVeryLargeStaticSphere", "Contact", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    // 3-6: LargeBox tests
    auto run_large_box = [&](const char* id, RefConst<Shape> sh, float y0, Quat q = Quat::sIdentity()) {
        JCtx c; c.add(new BoxShape(Vec3(200, 50, 200)), RVec3(0, -50, 0), Quat::sIdentity(), false);
        BodyID b = c.add(sh, RVec3(0, y0, 0), q, true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Contact", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    };
    run_large_box("SphereOnLargeBox", new SphereShape(0.5f), 1.0f);
    run_large_box("BoxOnLargeBox", new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), 1.0f);
    run_large_box("CapsuleOnLargeBox", new CapsuleShape(0.5f, 0.4f), 1.5f);
    run_large_box("ThinCapsuleOnBox", new CapsuleShape(1.0f, 0.05f), 0.5f, Quat::sRotation(Vec3::sAxisZ(), 1.5708f));

    // 7. ThinCapsuleOnBoxes (4-tile seam)
    {
        JCtx c;
        for (int ix : {-1, 1}) for (int iz : {-1, 1})
            c.add(new BoxShape(Vec3(10, 1, 10)), RVec3(ix * 10.0f, -1.0f, iz * 10.0f), Quat::sIdentity(), false);
        BodyID b = c.add(new CapsuleShape(2.0f, 0.05f), RVec3(0, 0.5f, 0), Quat::sRotation(Vec3::sAxisZ(), 1.5708f), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("ThinCapsuleOnBoxes", "Contact", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    // 8. PCM_Stress
    {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
        std::vector<BodyID> ids;
        for (int y = 0; y < 3; ++y) for (int x = 0; x < 10; ++x) for (int z = 0; z < 10; ++z)
            ids.push_back(c.add(sh, RVec3(-5.0f + x * 1.1f, 0.5f + y * 1.01f, -5.0f + z * 1.1f), Quat::sIdentity(), true, 1.0f));
        auto s = c.step_n(60);
        double min_y = 1e9;
        for (auto id : ids) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("PCM_Stress", "Contact", "m", min_y, s));
    }
    // 9. BoxSlidingOnPlanarMesh
    {
        JCtx c; c.add(c.make_mesh(make_grid_mesh(0.0f, 20.0f, 20, 0.0f)), RVec3::sZero(), Quat::sIdentity(), false, 0.0f, 0.05f);
        BodyID b = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(-10, 0.51f, 0), Quat::sIdentity(), true, 1.0f, 0.05f, 0.0f, false, Vec3(8, 0, 0));
        c.phys.OptimizeBroadPhase();
        std::vector<double> s; s.reserve(120);
        double max_vy = 0.0;
        for (int i = 0; i < 120; ++i) {
            auto t0 = Clock::now();
            c.phys.Update(1.0f / 60.0f, 1, &c.temp, &c.jobs);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            max_vy = std::max(max_vy, (double)std::abs(c.phys.GetBodyInterface().GetLinearVelocity(b).GetY()));
        }
        out.push_back(finish_res("BoxSlidingOnPlanarMesh", "Contact", "m/s", max_vy, s));
    }
    // 10. VeryLargeTriangle
    {
        JCtx c;
        TriMeshData td;
        td.verts = {{-500, 0, -500}, {0, 0, 500}, {500, 0, -500}};
        td.indices = {0, 1, 2};
        c.add(c.make_mesh(td), RVec3::sZero(), Quat::sIdentity(), false);
        BodyID b = c.add(new SphereShape(0.5f), RVec3(0, 1, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("VeryLargeTriangle", "Contact", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    // 11-14: SphereMeshUnitTest variants
    auto run_sph_mesh = [&](const char* id, float px, float pz, bool single_tri) {
        JCtx c;
        TriMeshData td;
        if (single_tri) {
            td.verts = {{-5, 0, -5}, {0, 0, 5}, {5, 0, -5}};
            td.indices = {0, 1, 2};
        } else {
            td = make_grid_mesh(0.0f, 10.0f, 10, 0.0f);
        }
        c.add(c.make_mesh(td), RVec3::sZero(), Quat::sIdentity(), false);
        BodyID b = c.add(new SphereShape(0.5f), RVec3(px, 1.0f, pz), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Contact", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    };
    run_sph_mesh("SphereMeshUnitTest", 0.3f, 0.3f, false);
    run_sph_mesh("SphereMeshUnitTest_FC", 0.0f, 0.0f, true);
    run_sph_mesh("SphereMeshUnitTest_VC", 0.0f, 0.0f, false);
    run_sph_mesh("SphereMeshUnitTest_EC", 1.0f, 0.0f, false);
}

static void run_cat_joints(std::vector<RawRes>& out) {
    auto body_ptr = [](JCtx& c, BodyID id) -> Body& { return *c.phys.GetBodyLockInterfaceNoLock().TryGetBody(id); };
    // 1. SphericalJoint
    {
        JCtx c;
        BodyID a = c.add(new BoxShape(Vec3(0.3f, 0.3f, 0.3f)), RVec3(0, 10, 0), Quat::sIdentity(), false);
        BodyID b = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(2, 10, 0), Quat::sIdentity(), true, 1.0f);
        PointConstraintSettings ps; ps.mPoint1 = ps.mPoint2 = RVec3(0, 10, 0);
        c.phys.AddConstraint(ps.Create(body_ptr(c, a), body_ptr(c, b)));
        auto s = c.step_n(120);
        out.push_back(finish_res("SphericalJoint", "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    // 2-4: HingeJoint, LimitedHingeJoint, LimitedHingeJoint2
    auto run_hinge = [&](const char* id, bool limited, bool two_link) {
        JCtx c;
        BodyID base = c.add(new BoxShape(Vec3(0.3f, 0.3f, 0.3f)), RVec3(0, 10, 0), Quat::sIdentity(), false);
        BodyID arm = c.add(new BoxShape(Vec3(1.2f, 0.15f, 0.15f)), RVec3(1.2f, 10, 0), Quat::sIdentity(), true, 1.0f);
        HingeConstraintSettings hs; hs.mPoint1 = hs.mPoint2 = RVec3(0, 10, 0); hs.mHingeAxis1 = hs.mHingeAxis2 = Vec3::sAxisZ();
        if (limited) { hs.mLimitsMin = -0.5f; hs.mLimitsMax = 0.5f; }
        c.phys.AddConstraint(hs.Create(body_ptr(c, base), body_ptr(c, arm)));
        BodyID tip = arm;
        if (two_link) {
            tip = c.add(new BoxShape(Vec3(1.2f, 0.15f, 0.15f)), RVec3(3.6f, 10, 0), Quat::sIdentity(), true, 1.0f);
            HingeConstraintSettings hs2; hs2.mPoint1 = hs2.mPoint2 = RVec3(2.4f, 10, 0); hs2.mHingeAxis1 = hs2.mHingeAxis2 = Vec3::sAxisZ();
            hs2.mLimitsMin = -0.4f; hs2.mLimitsMax = 0.4f;
            c.phys.AddConstraint(hs2.Create(body_ptr(c, arm), body_ptr(c, tip)));
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(tip).GetY(), s));
    };
    run_hinge("HingeJoint", false, false);
    run_hinge("LimitedHingeJoint", true, false);
    run_hinge("LimitedHingeJoint2", true, true);

    // 5-7: PrismaticJoint, LimitedPrismaticJoint, PrismaticSpring
    auto run_prism = [&](const char* id, bool limited, bool spring) {
        JCtx c;
        BodyID base = c.add(new BoxShape(Vec3(0.3f, 0.3f, 0.3f)), RVec3(0, 5, 0), Quat::sIdentity(), false);
        BodyID sl = c.add(new BoxShape(Vec3(0.4f, 0.4f, 0.4f)), RVec3(0, 5, 0), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, false, Vec3(5, 0, 0));
        SliderConstraintSettings ss; ss.mPoint1 = ss.mPoint2 = RVec3(0, 5, 0); ss.mSliderAxis1 = ss.mSliderAxis2 = Vec3::sAxisX();
        if (limited) { ss.mLimitsMin = -1.5f; ss.mLimitsMax = 1.5f; }
        if (spring) { ss.mLimitsSpringSettings.mFrequency = 2.0f; ss.mLimitsSpringSettings.mDamping = 0.2f; }
        c.phys.AddConstraint(ss.Create(body_ptr(c, base), body_ptr(c, sl)));
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(sl).GetX(), s));
    };
    run_prism("PrismaticJoint", false, false);
    run_prism("LimitedPrismaticJoint", true, false);
    run_prism("PrismaticSpring", true, true);

    // 8. FixedJoint
    {
        JCtx c;
        BodyID a = c.add(new BoxShape(Vec3(0.3f, 0.3f, 0.3f)), RVec3(0, 10, 0), Quat::sIdentity(), false);
        BodyID b = c.add(new BoxShape(Vec3(1.0f, 0.3f, 0.3f)), RVec3(1.3f, 10, 0), Quat::sIdentity(), true, 1.0f);
        FixedConstraintSettings fs; fs.mAutoDetectPoint = true;
        c.phys.AddConstraint(fs.Create(body_ptr(c, a), body_ptr(c, b)));
        auto s = c.step_n(120);
        out.push_back(finish_res("FixedJoint", "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    // 9. HingeJoint_CheckCollisionBetweenJointed
    {
        JCtx c; c.add_ground();
        BodyID a = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 2, 0), Quat::sIdentity(), true, 1.0f);
        BodyID b = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0.5f, 2, 0), Quat::sIdentity(), true, 1.0f);
        HingeConstraintSettings hs; hs.mPoint1 = hs.mPoint2 = RVec3(0.25f, 2, 0); hs.mHingeAxis1 = hs.mHingeAxis2 = Vec3::sAxisZ();
        c.phys.AddConstraint(hs.Create(body_ptr(c, a), body_ptr(c, b)));
        auto s = c.step_n(120);
        double dy = std::abs(c.phys.GetBodyInterface().GetCenterOfMassPosition(a).GetY() - c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY());
        out.push_back(finish_res("HingeJoint_CheckCollisionBetweenJointed", "Joints", "m", dy, s));
    }
    // 10. DistanceJoint
    {
        JCtx c;
        BodyID a = c.add(new SphereShape(0.2f), RVec3(0, 15, 0), Quat::sIdentity(), false);
        BodyID b = c.add(new SphereShape(0.4f), RVec3(3, 15, 0), Quat::sIdentity(), true, 1.0f);
        DistanceConstraintSettings ds; ds.mPoint1 = RVec3(0, 15, 0); ds.mPoint2 = RVec3(3, 15, 0); ds.mMinDistance = 3.0f; ds.mMaxDistance = 3.0f;
        c.phys.AddConstraint(ds.Create(body_ptr(c, a), body_ptr(c, b)));
        auto s = c.step_n(120);
        RVec3 p = c.phys.GetBodyInterface().GetCenterOfMassPosition(b);
        out.push_back(finish_res("DistanceJoint", "Joints", "m", Vec3(p - RVec3(0, 15, 0)).Length(), s));
    }
    // 11-14: FixedJointsTorus variants
    auto run_torus = [&](const char* id, int n, bool multi, float y0) {
        JCtx c; c.add_ground();
        float r = n * 0.25f;
        std::vector<BodyID> ring;
        for (int i = 0; i < n; ++i) {
            float a = i * 6.2831853f / n;
            ring.push_back(c.add(new BoxShape(Vec3(0.25f, 0.25f, 0.5f)), RVec3(std::cos(a) * r, y0, std::sin(a) * r), Quat::sRotation(Vec3::sAxisY(), -a), true, 1.0f));
        }
        for (int i = 0; i < n; ++i) {
            BodyID b1 = ring[i], b2 = ring[(i + 1) % n];
            FixedConstraintSettings fs; fs.mAutoDetectPoint = true;
            c.phys.AddConstraint(fs.Create(body_ptr(c, b1), body_ptr(c, b2)));
            if (multi) c.phys.AddConstraint(fs.Create(body_ptr(c, b1), body_ptr(c, b2)));
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(ring[0]).GetY(), s));
    };
    run_torus("FixedJointsTorus", 12, false, 3.0f);
    run_torus("FixedJointsTorusMultipleConstraints", 12, true, 3.0f);
    run_torus("FixedJointsTorusStressTest", 24, false, 5.0f);
    run_torus("FixedJointsTorusStressTestMultipleConstraints", 24, true, 5.0f);

    // 15-16 & 23: Chains
    auto run_jchain = [&](const char* id, int n, bool hinge, float tip_mass) {
        JCtx c;
        RefConst<Shape> sh = new BoxShape(Vec3(0.4f, 0.2f, 0.2f));
        BodyID prev = c.add(sh, RVec3(0, 25, 0), Quat::sIdentity(), false);
        for (int i = 1; i <= n; ++i) {
            BodyID cur = c.add(sh, RVec3(i * 1.0f, 25, 0), Quat::sIdentity(), true, (i == n) ? tip_mass : 1.0f);
            if (hinge) {
                HingeConstraintSettings hs; hs.mPoint1 = hs.mPoint2 = RVec3((i - 0.5f) * 1.0f, 25, 0); hs.mHingeAxis1 = hs.mHingeAxis2 = Vec3::sAxisZ();
                c.phys.AddConstraint(hs.Create(body_ptr(c, prev), body_ptr(c, cur)));
            } else {
                PointConstraintSettings ps; ps.mPoint1 = ps.mPoint2 = RVec3((i - 0.5f) * 1.0f, 25, 0);
                c.phys.AddConstraint(ps.Create(body_ptr(c, prev), body_ptr(c, cur)));
            }
            prev = cur;
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(prev).GetY(), s));
    };
    run_jchain("SphericalJointChain", 16, false, 1.0f);
    run_jchain("HingeJointChain", 16, true, 1.0f);

    // 17-18: Bridges
    auto run_bridge = [&](const char* id, int n, bool hinge) {
        JCtx c;
        std::vector<BodyID> p;
        for (int i = 0; i < n; ++i) {
            float x = (i - (n - 1) * 0.5f) * 1.1f;
            p.push_back(c.add(new BoxShape(Vec3(0.5f, 0.15f, 1.0f)), RVec3(x, 10, 0), Quat::sIdentity(), i > 0 && i < n - 1, 1.0f));
        }
        for (int i = 0; i < n - 1; ++i) {
            float x = (i - (n - 1) * 0.5f + 0.5f) * 1.1f;
            if (hinge) {
                HingeConstraintSettings hs; hs.mPoint1 = hs.mPoint2 = RVec3(x, 10, 0); hs.mHingeAxis1 = hs.mHingeAxis2 = Vec3::sAxisZ();
                c.phys.AddConstraint(hs.Create(body_ptr(c, p[i]), body_ptr(c, p[i + 1])));
            } else {
                PointConstraintSettings ps; ps.mPoint1 = ps.mPoint2 = RVec3(x, 10, 0);
                c.phys.AddConstraint(ps.Create(body_ptr(c, p[i]), body_ptr(c, p[i + 1])));
            }
        }
        c.add(new BoxShape(Vec3(0.6f, 0.6f, 0.6f)), RVec3(0, 12, 0), Quat::sIdentity(), true, 5.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(p[n / 2]).GetY(), s));
    };
    run_bridge("BridgeUsingHinges", 12, true);
    run_bridge("CatenaryBridge", 16, false);

    // 19-20: SphericalJointNet, SphericalJointNet2
    auto run_net = [&](const char* id, int g) {
        JCtx c;
        std::vector<BodyID> nodes(g * g);
        RefConst<Shape> sp = new SphereShape(0.2f);
        for (int z = 0; z < g; ++z) for (int x = 0; x < g; ++x) {
            bool pin = (x == 0 || x == g - 1) && (z == 0 || z == g - 1);
            nodes[z * g + x] = c.add(sp, RVec3(x * 1.0f, 12.0f, z * 1.0f), Quat::sIdentity(), !pin, 1.0f);
        }
        for (int z = 0; z < g; ++z) for (int x = 0; x < g; ++x) {
            if (x + 1 < g) {
                DistanceConstraintSettings ds; ds.mPoint1 = RVec3(x * 1.0f, 12.0f, z * 1.0f); ds.mPoint2 = RVec3((x + 1) * 1.0f, 12.0f, z * 1.0f); ds.mMinDistance = 1.0f; ds.mMaxDistance = 1.0f;
                c.phys.AddConstraint(ds.Create(body_ptr(c, nodes[z * g + x]), body_ptr(c, nodes[z * g + x + 1])));
            }
            if (z + 1 < g) {
                DistanceConstraintSettings ds; ds.mPoint1 = RVec3(x * 1.0f, 12.0f, z * 1.0f); ds.mPoint2 = RVec3(x * 1.0f, 12.0f, (z + 1) * 1.0f); ds.mMinDistance = 1.0f; ds.mMaxDistance = 1.0f;
                c.phys.AddConstraint(ds.Create(body_ptr(c, nodes[z * g + x]), body_ptr(c, nodes[(z + 1) * g + x])));
            }
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(nodes[(g / 2) * g + (g / 2)]).GetY(), s));
    };
    run_net("SphericalJointNet", 6);
    run_net("SphericalJointNet2", 8);

    // 21-22: ExplodingRagdoll, PileOfRagdolls_16
    auto spawn_ragdoll = [&](JCtx& c, RVec3 base) -> BodyID {
        BodyID torso = c.add(new BoxShape(Vec3(0.3f, 0.5f, 0.2f)), base, Quat::sIdentity(), true, 10.0f);
        auto link = [&](RVec3 off, Vec3 he, RVec3 jpos) {
            BodyID part = c.add(new BoxShape(he), base + off, Quat::sIdentity(), true, 2.0f);
            PointConstraintSettings ps; ps.mPoint1 = ps.mPoint2 = base + jpos;
            c.phys.AddConstraint(ps.Create(body_ptr(c, torso), body_ptr(c, part)));
        };
        link(RVec3(0, 0.8f, 0), Vec3(0.2f, 0.2f, 0.2f), RVec3(0, 0.55f, 0));
        link(RVec3(-0.55f, 0.2f, 0), Vec3(0.2f, 0.3f, 0.15f), RVec3(-0.35f, 0.4f, 0));
        link(RVec3(0.55f, 0.2f, 0), Vec3(0.2f, 0.3f, 0.15f), RVec3(0.35f, 0.4f, 0));
        link(RVec3(-0.2f, -0.9f, 0), Vec3(0.15f, 0.35f, 0.15f), RVec3(-0.2f, -0.5f, 0));
        link(RVec3(0.2f, -0.9f, 0), Vec3(0.15f, 0.35f, 0.15f), RVec3(0.2f, -0.5f, 0));
        return torso;
    };
    {
        JCtx c; c.add_ground();
        BodyID t = spawn_ragdoll(c, RVec3(0, 2, 0));
        auto s = c.step_n(120);
        out.push_back(finish_res("ExplodingRagdoll", "Joints", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(t).GetY(), s));
    }
    {
        JCtx c; c.add_ground();
        std::vector<BodyID> ts;
        for (int i = 0; i < 16; ++i) ts.push_back(spawn_ragdoll(c, RVec3((i % 4 - 1.5f) * 1.5f, 2.0f + (i / 4) * 2.5f, 0)));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto id : ts) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
        out.push_back(finish_res("PileOfRagdolls_16", "Joints", "m", min_y, s));
    }
    // 23. StableSphericalChain
    run_jchain("StableSphericalChain", 20, false, 10.0f);
}

static void run_cat_perf(std::vector<RawRes>& out) {
    // 1-5: Stacks
    auto run_stacks = [&](const char* id, int cols, int h, float he) {
        JCtx c; c.add_ground();
        RefConst<Shape> sh = new BoxShape(Vec3(he, he, he));
        for (int cx = 0; cx < cols; ++cx) for (int i = 0; i < h; ++i)
            c.add(sh, RVec3((cx - cols * 0.5f) * (he * 3.0f), he + i * (he * 2.001f), 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(60);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, s));
    };
    run_stacks("LargeBoxStack50", 1, 50, 1.0f);
    run_stacks("LargeBoxStack30", 1, 30, 1.0f);
    run_stacks("MediumBoxStack20", 1, 20, 0.5f);
    run_stacks("MediumBoxStacks20", 10, 20, 0.5f);
    run_stacks("ManySmallBoxStacks10", 25, 10, 0.3f);

    // 6-10: BoxContainer & PotPourri
    auto run_grid_in_box = [&](const char* id, int nx, int ny, int nz, float spacing, int mode) {
        JCtx c; c.add_box_container(20.0f, 0.5f, 12.0f);
        RefConst<Shape> sp = new SphereShape(0.4f);
        RefConst<Shape> bx = new BoxShape(Vec3(0.4f, 0.4f, 0.4f));
        RefConst<Shape> cp = new CapsuleShape(0.35f, 0.3f);
        RefConst<Shape> cv = c.make_convex(0.45f);
        int k = 0;
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) for (int z = 0; z < nz; ++z) {
            RefConst<Shape> sh = sp;
            if (mode == 1) sh = bx;
            else if (mode == 2) sh = cp;
            else if (mode == 3) sh = (k % 3 == 0) ? sp : ((k % 3 == 1) ? bx : cp);
            else if (mode == 4) sh = (k % 4 == 0) ? sp : ((k % 4 == 1) ? bx : ((k % 4 == 2) ? cp : cv));
            c.add(sh, RVec3((x - nx * 0.5f) * spacing, 1.0f + y * spacing, (z - nz * 0.5f) * spacing), Quat::sIdentity(), true, 1.0f);
            ++k;
        }
        auto s = c.step_n(60);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, s));
    };
    run_grid_in_box("BoxContainerAndSpheres", 10, 10, 10, 1.0f, 0);
    run_grid_in_box("BoxContainerAndBoxes", 10, 10, 10, 1.0f, 1);
    run_grid_in_box("BoxContainerAndCapsules", 10, 10, 10, 1.2f, 2);
    run_grid_in_box("PotPourri_Box", 8, 8, 8, 1.1f, 3);
    run_grid_in_box("PotPourri_Box_WithConvexes", 8, 8, 8, 1.1f, 4);

    // 11-14: Compounds
    auto make_cross = []() -> RefConst<Shape> {
        StaticCompoundShapeSettings cs;
        cs.AddShape(Vec3::sZero(), Quat::sIdentity(), new BoxShape(Vec3(0.6f, 0.2f, 0.2f)));
        cs.AddShape(Vec3::sZero(), Quat::sIdentity(), new BoxShape(Vec3(0.2f, 0.2f, 0.6f)));
        return cs.Create().Get();
    };
    {
        JCtx c; c.add_ground(); auto sh = make_cross();
        for (int i = 0; i < 320; ++i) c.add(sh, RVec3((i % 20 - 10) * 2.0f, 1.0f, (i / 20 - 8) * 2.0f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res("Compounds320NotTouching", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        JCtx c; c.add_ground(); auto sh = make_cross();
        for (int i = 0; i < 320; ++i) c.add(sh, RVec3((i % 10 - 5) * 1.15f, 1.0f + (i / 100) * 0.5f, ((i / 10) % 10 - 5) * 1.15f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res("Compounds320Touching", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        JCtx c; c.add_ground(); auto sh = make_cross();
        for (int i = 0; i < 20; ++i) c.add(sh, RVec3(0, 0.3f + i * 0.42f, 0), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res("StackOfSmallCompounds", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        JCtx c; c.add_ground(); auto sh = make_cross();
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 8; ++x) for (int z = 0; z < 8; ++z)
            c.add(sh, RVec3((x - 4) * 1.3f, 0.5f + y * 0.6f, (z - 4) * 1.3f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res("PileOfSmallCompounds", "Perf", "ms", 0.0, c.step_n(60)));
    }

    // 15-24: Convexes
    auto run_cv_stack = [&](const char* id, int cols, int h) {
        JCtx c; c.add_ground(); auto cv = c.make_convex(0.5f);
        for (int cx = 0; cx < cols; ++cx) for (int i = 0; i < h; ++i)
            c.add(cv, RVec3((cx - cols * 0.5f) * 1.5f, 0.5f + i * 0.9f, 0), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(60)));
    };
    run_cv_stack("ConvexStack", 1, 20);
    run_cv_stack("ConvexStack2", 1, 30);
    run_cv_stack("ConvexStack3", 10, 10);

    auto run_cv_pile = [&](const char* id, int nx, int ny, int nz, float scale) {
        JCtx c; c.add_ground(); auto cv = c.make_convex(scale);
        float sp = scale * 2.1f;
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) for (int z = 0; z < nz; ++z)
            c.add(cv, RVec3((x - nx * 0.5f) * sp, scale + y * sp, (z - nz * 0.5f) * sp), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(45)));
    };
    run_cv_pile("PileOfLargeConvexes", 5, 8, 5, 1.0f);
    run_cv_pile("HugePileOfLargeConvexes", 8, 8, 8, 1.0f);
    run_cv_pile("PileOfMediumConvexes", 8, 8, 8, 0.5f);
    run_cv_pile("PileOfSmallConvexes", 10, 10, 10, 0.25f);
    run_cv_pile("ConvexGalore", 10, 5, 10, 0.4f);
    run_cv_pile("ConvexGalore2", 12, 5, 12, 0.4f);
    run_cv_pile("ConvexGalore3", 14, 5, 14, 0.4f);

    // 25-27: Large Grids
    {
        JCtx c; c.add_ground(80.0f);
        RefConst<Shape> sp = new SphereShape(0.4f);
        for (int y = 0; y < 10; ++y) for (int x = 0; x < 16; ++x) for (int z = 0; z < 16; ++z)
            c.add(sp, RVec3((x - 8) * 1.0f, 0.5f + y * 0.9f, (z - 8) * 1.0f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res("TenThousandsSpheres", "Perf", "ms", 0.0, c.step_n(30)));
    }
    {
        JCtx c; c.add_ground(80.0f);
        RefConst<Shape> bx = new BoxShape(Vec3(0.4f, 0.4f, 0.4f));
        for (int y = 0; y < 10; ++y) for (int x = 0; x < 16; ++x) for (int z = 0; z < 16; ++z)
            c.add(bx, RVec3((x - 8) * 1.0f, 0.5f + y * 0.9f, (z - 8) * 1.0f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res("TenThousandsBoxes", "Perf", "ms", 0.0, c.step_n(30)));
    }
    {
        JCtx c; c.add(new BoxShape(Vec3(200, 50, 200)), RVec3(0, -50, 0), Quat::sIdentity(), false);
        RefConst<Shape> sp = new SphereShape(0.5f);
        for (int y = 0; y < 5; ++y) for (int x = 0; x < 20; ++x) for (int z = 0; z < 10; ++z)
            c.add(sp, RVec3((x - 10) * 1.2f, 0.6f + y * 1.1f, (z - 5) * 1.2f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res("SpheresOnLargeBox", "Perf", "ms", 0.0, c.step_n(60)));
    }

    // 28-29: AddStaticObjects
    auto run_add_static = [&](const char* id, int count) {
        JCtx c; RefConst<Shape> bx = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
        auto t0 = Clock::now();
        for (int i = 0; i < count; ++i) c.add(bx, RVec3((i % 50) * 2.0f, 0.0f, (i / 50) * 2.0f), Quat::sIdentity(), false);
        double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        auto s = c.step_n(10);
        out.push_back(finish_res(id, "Perf", "ms", build_ms, s));
    };
    run_add_static("AddStaticObjects", 2000);
    run_add_static("AddStaticObjects2", 4000);

    // 30-32: AddDynamicObjects (+ Raycasts)
    auto run_add_dyn = [&](const char* id, int per_frame, bool do_ray) {
        JCtx c; c.add_ground(80.0f);
        RefConst<Shape> bx = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
        std::vector<double> s; s.reserve(60);
        for (int f = 0; f < 60; ++f) {
            auto t0 = Clock::now();
            for (int i = 0; i < per_frame; ++i) c.add(bx, RVec3((i - per_frame * 0.5f) * 1.2f, 10.0f + f * 0.2f, 0), Quat::sIdentity(), true, 1.0f);
            c.phys.Update(1.0f / 60.0f, 1, &c.temp, &c.jobs);
            if (do_ray) {
                for (int r = 0; r < 200; ++r) {
                    RRayCast rc(RVec3((r % 20 - 10) * 1.0f, 30.0f, (r / 20 - 5) * 1.0f), Vec3(0, -100, 0));
                    RayCastResult res;
                    c.phys.GetNarrowPhaseQuery().CastRay(rc, res);
                }
            }
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res(id, "Perf", "ms", 0.0, s));
    };
    run_add_dyn("AddDynamicObjects", 20, false);
    run_add_dyn("AddDynamicObjects2", 40, false);
    run_add_dyn("AddDynamicObjectsAndDoRaycasts", 20, true);

    // 33. VoronoiFracture (250 exploding convex shards)
    {
        JCtx c; c.add_ground(); auto cv = c.make_convex(0.4f);
        for (int i = 0; i < 250; ++i) {
            float a = i * 0.6180339f * 6.28318f;
            float y = 2.0f + (i % 10) * 0.5f;
            Vec3 d(std::cos(a), 0.5f, std::sin(a));
            c.add(cv, RVec3(d.GetX() * 1.5f, y, d.GetZ() * 1.5f), Quat::sIdentity(), true, 1.0f, 0.5f, 0.2f, false, d * 15.0f);
        }
        out.push_back(finish_res("VoronoiFracture", "Perf", "ms", 0.0, c.step_n(60)));
    }
}

static void run_cat_queries(std::vector<RawRes>& out) {
    // Helper: raycast batch
    auto time_rays = [&](JCtx& c, const char* id, const char* cat, int nr, bool diag) {
        c.phys.OptimizeBroadPhase();
        auto t0 = Clock::now();
        int hits = 0;
        const auto& nq = c.phys.GetNarrowPhaseQuery();
        for (int i = 0; i < nr; ++i) {
            float x = ((i % 32) - 16) * 2.0f;
            float z = ((i / 32) % 32 - 16) * 2.0f;
            Vec3 dir = diag ? Vec3(20, -100, 20) : Vec3(0, -100, 0);
            RRayCast rc(RVec3(x, 40, z), dir);
            RayCastResult res;
            if (nq.CastRay(rc, res)) ++hits;
        }
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, cat, "hits", (double)hits, s));
    };
    // 1-4: PotPourri Raycasts
    auto mk_pot = [&](JCtx& c, int n, bool dyn) {
        RefConst<Shape> sp = new SphereShape(0.6f), bx = new BoxShape(Vec3(0.6f,0.6f,0.6f)), cp = new CapsuleShape(0.5f,0.4f);
        for (int i = 0; i < n; ++i) {
            RefConst<Shape> sh = (i%3==0)?sp:((i%3==1)?bx:cp);
            c.add(sh, RVec3(((i%20)-10)*3.0f, (i/400)*3.0f, (((i/20)%20)-10)*3.0f), Quat::sIdentity(), dyn, 1.0f);
        }
    };
    { JCtx c; mk_pot(c, 500, false); time_rays(c, "PotPourri_StaticRaycasts", "Raycast", 2048, false); }
    { JCtx c; mk_pot(c, 1000, false); time_rays(c, "PotPourri_StaticRaycasts2", "Raycast", 4096, false); }
    { JCtx c; mk_pot(c, 500, true); time_rays(c, "PotPourri_DynamicRaycasts", "Raycast", 2048, false); }
    { JCtx c; mk_pot(c, 1000, true); time_rays(c, "PotPourri_DynamicRaycasts2", "Raycast", 4096, false); }
    // 5-9: Static Mesh Raycasts
    { JCtx c; c.add(c.make_mesh(make_grid_mesh(0, 60, 48, 3.0f)), RVec3::sZero(), Quat::sIdentity(), false); time_rays(c, "SceneRaycastVsStaticMeshes_Archipelago1024", "Raycast", 1024, false); }
    { JCtx c; c.add(c.make_mesh(make_grid_mesh(0, 60, 48, 3.0f)), RVec3::sZero(), Quat::sIdentity(), false); time_rays(c, "SceneRaycastVsStaticMeshes_Archipelago16384", "Raycast", 16384, false); }
    {
        JCtx c;
        for (int k = 0; k < 3; ++k) c.add(c.make_mesh(make_grid_mesh(k * 5.0f, 50, 32, 1.5f)), RVec3::sZero(), Quat::sIdentity(), false);
        time_rays(c, "SceneRaycastVsStaticMeshes_KP_Phantom", "Raycast", 4096, false);
    }
    { JCtx c; mk_pot(c, 512, true); time_rays(c, "SpecularBulletRays", "Raycast", 1024, true); }
    { JCtx c; c.add(c.make_mesh(make_grid_mesh(0, 200, 64, 5.0f)), RVec3::sZero(), Quat::sIdentity(), false); time_rays(c, "PlanetsideBulletRays", "Raycast", 4096, true); }

    // SWEEP (23)
    auto run_sweep_acc = [&](const char* id, bool mesh) {
        JCtx c;
        if (mesh) c.add(c.make_mesh(make_grid_mesh(0, 20, 16, 0)), RVec3::sZero(), Quat::sRotation(Vec3::sAxisZ(), 0.2f), false);
        else c.add(new BoxShape(Vec3(10, 1, 10)), RVec3::sZero(), Quat::sRotation(Vec3::sAxisZ(), 0.2f), false);
        c.phys.OptimizeBroadPhase();
        RefConst<Shape> sh = mesh ? RefConst<Shape>(new SphereShape(0.5f)) : RefConst<Shape>(new BoxShape(Vec3(0.5f,0.5f,0.5f)));
        auto t0 = Clock::now();
        ClosestHitCollisionCollector<CastShapeCollector> col;
        RShapeCast rc = RShapeCast::sFromWorldTransform(sh, Vec3::sReplicate(1), RMat44::sTranslation(RVec3(0, 20, 0)), Vec3(0, -50, 0));
        c.phys.GetNarrowPhaseQuery().CastShape(rc, ShapeCastSettings(), RVec3::sZero(), col);
        double dist = col.HadHit() ? col.mHit.mFraction * 50.0 : -1.0;
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, "Sweep", "m", dist, s));
    };
    run_sweep_acc("SweepAccuracy", false);
    run_sweep_acc("SweepAccuracy2", true);

    auto run_sweep_batch = [&](const char* id, int mode, int n, int scene) {
        JCtx c;
        if (scene == 0) c.add(c.make_mesh(make_grid_mesh(0, 60, 40, 3.0f)), RVec3::sZero(), Quat::sIdentity(), false);
        else if (scene == 1) { for (int k=0;k<3;++k) c.add(c.make_mesh(make_grid_mesh(k*4.0f, 50, 24, 1.5f)), RVec3::sZero(), Quat::sIdentity(), false); }
        else if (scene == 2) c.add(c.make_mesh(make_sphere_mesh(0, 0, 0, 15.0f, 24)), RVec3::sZero(), Quat::sIdentity(), false);
        else { c.add(c.make_mesh(make_grid_mesh(0, 150, 48, 4.0f)), RVec3::sZero(), Quat::sIdentity(), false); }
        c.phys.OptimizeBroadPhase();
        RefConst<Shape> sh = (mode==0) ? RefConst<Shape>(new BoxShape(Vec3(0.5f,0.5f,0.5f))) :
                             (mode==1) ? RefConst<Shape>(new SphereShape(0.5f)) :
                             (mode==2) ? RefConst<Shape>(new CapsuleShape(0.5f, 0.3f)) : c.make_convex(0.5f);
        auto t0 = Clock::now();
        int hits = 0;
        const auto& nq = c.phys.GetNarrowPhaseQuery();
        for (int i = 0; i < n; ++i) {
            float x = ((i % 16) - 8) * 3.0f, z = ((i / 16) % 16 - 8) * 3.0f;
            ClosestHitCollisionCollector<CastShapeCollector> col;
            RShapeCast rc = RShapeCast::sFromWorldTransform(sh, Vec3::sReplicate(1), RMat44::sTranslation(RVec3(x, 30, z)), Vec3(0, -60, 0));
            nq.CastShape(rc, ShapeCastSettings(), RVec3::sZero(), col);
            if (col.HadHit()) ++hits;
        }
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, "Sweep", "hits", (double)hits, s));
    };
    run_sweep_batch("SceneBoxSweepVsStaticMeshes_Archipelago", 0, 512, 0);
    run_sweep_batch("SceneBoxSweepVsStaticMeshes_KP", 0, 512, 1);
    run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test1", 0, 512, 2);
    run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test1b", 0, 512, 2);
    run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test2", 0, 512, 2);
    run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test3", 0, 512, 2);
    run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test4", 0, 512, 2);
    run_sweep_batch("SceneSphereSweepVsStaticMeshes_Archipelago", 1, 512, 0);
    run_sweep_batch("SceneSphereSweepVsStaticMeshes_KP", 1, 512, 1);
    run_sweep_batch("SceneSphereSweepVsStaticMeshes_TessBunny", 1, 512, 2);
    run_sweep_batch("SceneSphereSweepVsStaticMeshes_TessBunny2", 1, 512, 2);
    run_sweep_batch("SceneCapsuleSweepVsStaticMeshes_Archipelago", 2, 512, 0);
    run_sweep_batch("SceneCapsuleSweepVsStaticMeshes_KP", 2, 512, 1);
    run_sweep_batch("SceneCapsuleSweepVsStaticMeshes_TessBunny", 2, 512, 2);
    run_sweep_batch("SceneConvexSweepVsStaticMeshes_TessBunny", 3, 256, 2);
    run_sweep_batch("BoxSweep_TestZone", 0, 512, 0);
    run_sweep_batch("BoxSweep2_TestZone", 0, 512, 1);
    run_sweep_batch("SphereSweep_TestZone", 1, 512, 0);
    run_sweep_batch("CapsuleSweep_TestZone", 2, 512, 0);
    run_sweep_batch("ValveRaysAndSweeps", 0, 512, 1);
    run_sweep_batch("PlanetsideBoxSweeps", 0, 512, 3);

    // OVERLAP (20)
    auto run_ov_batch = [&](const char* id, int mode, int n, int scene, float r = 1.0f) {
        JCtx c;
        if (scene == 99) {
            RefConst<Shape> sp = new SphereShape(0.5f);
            for (int i=0;i<1000;++i) c.add(sp, RVec3((i%10-5)*2.0f, (i/100)*2.0f, ((i/10)%10-5)*2.0f), Quat::sIdentity(), true, 1.0f);
        } else if (scene == 2) {
            c.add(c.make_mesh(make_sphere_mesh(0, 0, 0, 15.0f, 24)), RVec3::sZero(), Quat::sIdentity(), false);
        } else if (scene == 1) {
            for (int k=0;k<3;++k) c.add(c.make_mesh(make_grid_mesh(k*4.0f, 50, 24, 1.5f)), RVec3::sZero(), Quat::sIdentity(), false);
        } else {
            c.add(c.make_mesh(make_grid_mesh(0, 60, 40, 3.0f)), RVec3::sZero(), Quat::sIdentity(), false);
        }
        c.phys.OptimizeBroadPhase();
        RefConst<Shape> sh = (mode==0) ? RefConst<Shape>(new SphereShape(r)) :
                             (mode==1) ? RefConst<Shape>(new BoxShape(Vec3(r,r,r))) : RefConst<Shape>(new CapsuleShape(r, r*0.5f));
        auto t0 = Clock::now();
        int hits = 0;
        const auto& nq = c.phys.GetNarrowPhaseQuery();
        for (int i = 0; i < n; ++i) {
            float x = ((i % 16) - 8) * 3.0f, z = ((i / 16) % 16 - 8) * 3.0f;
            AllHitCollisionCollector<CollideShapeCollector> col;
            nq.CollideShape(sh, Vec3::sReplicate(1), RMat44::sTranslation(RVec3(x, 0.5f, z)), CollideShapeSettings(), RVec3::sZero(), col);
            hits += (int)col.mHits.size();
        }
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, "Overlap", "hits", (double)hits, s));
    };
    run_ov_batch("OverlapObjects_DynamicSphere", 0, 256, 99, 1.5f);
    run_ov_batch("OverlapObjects_DynamicSpheres", 0, 512, 99, 1.5f);
    run_ov_batch("OverlapAny_SphereVsTessBunny", 0, 512, 2, 1.0f);
    run_ov_batch("OverlapObjects_SphereVsTessBunny", 0, 512, 2, 1.0f);
    run_ov_batch("OverlapAny_SpheresVsTessBunny", 0, 512, 2, 2.0f);
    run_ov_batch("OverlapAny_BoxesVsTessBunny", 1, 512, 2, 1.0f);
    run_ov_batch("OverlapAny_CapsulesVsTessBunny", 2, 512, 2, 1.0f);
    run_ov_batch("OverlapAny_SpheresVsTerrain", 0, 512, 0, 1.5f);
    run_ov_batch("OverlapAny_BoxesVsTerrain", 1, 512, 0, 1.5f);
    run_ov_batch("OverlapAny_SpheresVsPlanetSide", 0, 512, 0, 2.0f);
    run_ov_batch("OverlapAny_BoxesVsPlanetSide", 1, 512, 0, 2.0f);
    run_ov_batch("OverlapObjects_SpheresVsKP", 0, 256, 1, 1.5f);
    run_ov_batch("OverlapObjects_GiantSphereVsKP", 0, 128, 1, 8.0f);
    run_ov_batch("OverlapObjects_GiantBoxVsKP", 1, 128, 1, 8.0f);
    run_ov_batch("SphereOverlapTriangles_TestZone", 0, 512, 0, 1.5f);
    run_ov_batch("BoxOverlapTriangles_TestZone", 1, 512, 0, 1.5f);
    run_ov_batch("CapsuleOverlapTriangles_TestZone", 2, 512, 0, 1.5f);
    run_ov_batch("SphereOverlapAny_TestZone", 0, 512, 0, 1.5f);
    run_ov_batch("BoxOverlapAny_TestZone", 1, 512, 0, 1.5f);
    run_ov_batch("CapsuleOverlapAny_TestZone", 2, 512, 0, 1.5f);
}

static void run_cat_misc(std::vector<RawRes>& out) {
    // 1-4: SeaOfStaticConvexes / Boxes
    auto run_sea = [&](const char* id, int g, bool cv, bool rot) {
        JCtx c;
        RefConst<Shape> sh = cv ? c.make_convex(0.45f) : RefConst<Shape>(new BoxShape(Vec3(0.45f,0.45f,0.45f)));
        Quat q = rot ? Quat::sRotation(Vec3::sAxisY(), 0.5f) : Quat::sIdentity();
        for (int x=0;x<g;++x) for (int z=0;z<g;++z) c.add(sh, RVec3((x-g*0.5f)*1.1f, 0, (z-g*0.5f)*1.1f), q, false);
        RefConst<Shape> sp = new SphereShape(0.5f);
        for (int i=0;i<16;++i) c.add(sp, RVec3((i%4-1.5f)*2.0f, 5.0f, (i/4-1.5f)*2.0f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res(id, "StaticScene", "ms", 0.0, c.step_n(60)));
    };
    run_sea("SeaOfStaticConvexes", 32, true, false);
    run_sea("SeaOfStaticBoxes", 32, false, false);
    run_sea("SeaOfStaticBoxes2", 48, false, false);
    run_sea("SeaOfStaticBoxes3", 32, false, true);

    // 5: SingleTriangle
    {
        JCtx c; TriMeshData td{{{-20,0,-20},{0,0,20},{20,0,-20}}, {0,1,2}};
        c.add(c.make_mesh(td), RVec3::sZero(), Quat::sIdentity(), false);
        BodyID b = c.add(new SphereShape(0.5f), RVec3(0, 2, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(60);
        out.push_back(finish_res("SingleTriangle", "StaticScene", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    // 6-12: Venus / Valve / Planetside / Specular
    auto run_mesh_drop = [&](const char* id, int divs, int nbox, float half_w) {
        JCtx c; c.add(c.make_mesh(make_grid_mesh(0, half_w, divs, 2.0f)), RVec3::sZero(), Quat::sIdentity(), false);
        RefConst<Shape> bx = new BoxShape(Vec3(0.4f,0.4f,0.4f));
        for (int i=0;i<nbox;++i) c.add(bx, RVec3((i%20-10)*1.2f, 8.0f+(i/200)*1.5f, ((i/20)%10-5)*1.2f), Quat::sIdentity(), true, 1.0f);
        out.push_back(finish_res(id, "StaticScene", "ms", 0.0, c.step_n(45)));
    };
    run_mesh_drop("VenusMini100", 24, 100, 30.0f);
    run_mesh_drop("VenusMini1000", 24, 1000, 30.0f);
    run_mesh_drop("VenusMaxi100", 48, 100, 80.0f);
    run_mesh_drop("VenusMaxi1000", 48, 1000, 80.0f);
    run_mesh_drop("Valve", 32, 64, 40.0f);
    run_mesh_drop("Planetside", 64, 64, 150.0f);
    run_mesh_drop("Specular", 32, 64, 40.0f);

    // 13-17: Kinematics (5)
    auto run_kin = [&](const char* id, int nk, bool overlap, int ndyn, int nstat) {
        JCtx c; c.add_ground(60.0f);
        RefConst<Shape> kb = new BoxShape(Vec3(0.5f,0.5f,0.5f));
        std::vector<BodyID> ks;
        float sp = overlap ? 0.6f : 1.5f;
        for (int i=0;i<nk;++i) {
            BodyCreationSettings bcs(kb, RVec3((i%8-4)*sp, 1.0f, (i/8-4)*sp), Quat::sIdentity(), EMotionType::Kinematic, Layers::MOVING);
            ks.push_back(c.phys.GetBodyInterface().CreateAndAddBody(bcs, EActivation::Activate));
        }
        for (int i=0;i<ndyn;++i) c.add(kb, RVec3((i%8-4)*1.2f, 3.0f+(i/64)*1.2f, ((i/8)%8-4)*1.2f), Quat::sIdentity(), true, 1.0f);
        for (int i=0;i<nstat;++i) c.add(kb, RVec3((i%8-4)*1.5f, 1.0f, (i/8-4)*1.5f), Quat::sIdentity(), false);
        c.phys.OptimizeBroadPhase();
        std::vector<double> s; s.reserve(60);
        for (int f=0;f<60;++f) {
            float dx = std::sin(f * 0.1f) * 2.0f;
            for (int i=0;i<nk;++i) c.phys.GetBodyInterface().MoveKinematic(ks[i], RVec3((i%8-4)*sp + dx, 1.0f, (i/8-4)*sp), Quat::sIdentity(), 1.0f/60.0f);
            auto t0 = Clock::now(); c.phys.Update(1.0f/60.0f, 1, &c.temp, &c.jobs);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res(id, "Kinematics", "ms", 0.0, s));
    };
    run_kin("KinematicObjects_NoOverlap", 64, false, 0, 0);
    run_kin("KinematicObjects_Overlap", 64, true, 0, 0);
    run_kin("KinematicObjects_NoOverlap_DynamicObjects", 32, false, 128, 0);
    run_kin("KinematicObjects_Overlap_DynamicObjects", 32, true, 128, 0);
    run_kin("KinematicObjects_Overlap_StaticObjects", 32, true, 0, 64);

    // 18-19: Cylinders (2)
    {
        JCtx c; Quat q = Quat::sRotation(Vec3::sAxisZ(), -0.349066f);
        c.add(new BoxShape(Vec3(20, 0.25f, 5)), RVec3(0, 5, 0), q, false);
        BodyID cyl = c.add(new CylinderShape(0.5f, 0.5f), RVec3(Vec3(0,5,0) + q * Vec3(-12, 0.75f, 0)), q * Quat::sRotation(Vec3::sAxisX(), 1.5708f), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("RollingCylinder", "Cylinders", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(cyl).GetX(), s));
    }
    {
        JCtx c; c.add_ground(); BodyID top;
        RefConst<Shape> cyl = new CylinderShape(0.5f, 0.5f);
        for (int i=0;i<8;++i) top = c.add(cyl, RVec3(0, 0.5f+i*1.001f, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("CylinderStack", "Cylinders", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY(), s));
    }

    // 20-23: API (4)
    {
        JCtx c; c.add_ground();
        BodyID b = c.add(new BoxShape(Vec3(0.5f,0.5f,0.5f)), RVec3(0, 1, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(60);
        out.push_back(finish_res("CollisionGroups", "API", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    {
        JCtx c; c.add_ground();
        StaticCompoundShapeSettings cs; cs.AddShape(Vec3(0.4f, 0, 0), Quat::sIdentity(), new BoxShape(Vec3(0.5f,0.5f,0.5f)));
        BodyID b = c.add(cs.Create().Get(), RVec3(0, 1, 0), Quat::sIdentity(), true, 1.0f);
        auto s = c.step_n(60);
        out.push_back(finish_res("COMLocalOffset", "API", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s));
    }
    {
        JCtx c; c.phys.SetGravity(Vec3::sZero());
        BodyID b = c.add(new BoxShape(Vec3(0.5f,0.5f,0.5f)), RVec3::sZero(), Quat::sIdentity(), true, 1.0f, 0.5f, 0.0f, false, Vec3::sZero(), Vec3(0,20,0));
        auto s = c.step_n(60);
        out.push_back(finish_res("AngularVelocity", "API", "rad/s", c.phys.GetBodyInterface().GetAngularVelocity(b).Length(), s));
    }
    {
        JCtx c; c.phys.SetGravity(Vec3::sZero());
        BodyID b = c.add(new BoxShape(Vec3(0.5f,0.5f,0.5f)), RVec3::sZero(), Quat::sIdentity(), true, 1.0f);
        c.phys.OptimizeBroadPhase(); std::vector<double> s; s.reserve(60);
        for (int i=0;i<60;++i) {
            c.phys.GetBodyInterface().AddTorque(b, Vec3(0, 10, 0));
            auto t0 = Clock::now(); c.phys.Update(1.0f/60.0f, 1, &c.temp, &c.jobs);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res("AddLocalTorque", "API", "rad/s", c.phys.GetBodyInterface().GetAngularVelocity(b).Length(), s));
    }

    // 24-25: VehicleTest & EmptyScene
    {
        JCtx c; c.add_ground(80.0f);
        auto body_ptr = [&](BodyID id) -> Body& { return *c.phys.GetBodyLockInterfaceNoLock().TryGetBody(id); };
        BodyID ch = c.add(new BoxShape(Vec3(1.5f, 0.3f, 0.8f)), RVec3(0, 1.0f, 0), Quat::sIdentity(), true, 10.0f, 0.5f, 0.0f, false, Vec3(8,0,0));
        RefConst<Shape> wh = new SphereShape(0.4f);
        RVec3 offs[4] = {{-1, 0.6f, -1}, {-1, 0.6f, 1}, {1, 0.6f, -1}, {1, 0.6f, 1}};
        for (auto& o : offs) {
            BodyID w = c.add(wh, o + RVec3(0, 0.4f, 0), Quat::sIdentity(), true, 1.0f, 0.9f);
            HingeConstraintSettings hs; hs.mPoint1 = hs.mPoint2 = o + RVec3(0, 0.4f, 0); hs.mHingeAxis1 = hs.mHingeAxis2 = Vec3::sAxisZ();
            c.phys.AddConstraint(hs.Create(body_ptr(ch), body_ptr(w)));
        }
        auto s = c.step_n(120);
        out.push_back(finish_res("VehicleTest", "Joints_WIP", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(ch).GetX(), s));
    }
    {
        JCtx c; auto s = c.step_n(60);
        out.push_back(finish_res("EmptyScene", "API", "ms", 0.0, s));
    }
}

int main(int argc, char** argv) {
    RegisterDefaultAllocator();
    Trace = TraceImpl;
    JPH_IF_ENABLE_ASSERTS(AssertFailed = AssertFailedImpl;)
    Factory::sInstance = new Factory();
    RegisterTypes();
    std::string cat = (argc > 1) ? argv[1] : "ccd";
    std::vector<RawRes> res;
    if (cat == "ccd" || cat == "all") run_cat_ccd(res);
    if (cat == "behavior" || cat == "all") run_cat_behavior(res);
    if (cat == "contact" || cat == "all") run_cat_contact(res);
    if (cat == "joints" || cat == "all") run_cat_joints(res);
    if (cat == "perf" || cat == "all") run_cat_perf(res);
    if (cat == "queries" || cat == "all") run_cat_queries(res);
    if (cat == "misc" || cat == "all") run_cat_misc(res);
    write_peel_json("peel_" + cat + "_jolt.json", "JoltPhysics v5.7.0", res);
    std::printf("PEEL %s Jolt done (%zu tests)\n", cat.c_str(), res.size());
    return 0;
}
