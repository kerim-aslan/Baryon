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
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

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

struct RawRes {
    std::string id, unit;
    double raw_val = 0.0, avg_ms = 0.0, p95_ms = 0.0, max_ms = 0.0;
};

static RawRes finish(const char* id, const char* unit, double raw_val, std::vector<double>& s) {
    double sum = 0; for (double v : s) sum += v;
    std::sort(s.begin(), s.end());
    size_t p95i = (size_t)(s.size() * 0.95); if (p95i >= s.size()) p95i = s.size() - 1;
    return {id, unit, raw_val, sum / s.size(), s[p95i], s.back()};
}

struct JCtx {
    TempAllocatorImpl temp;
    JobSystemThreadPool jobs;
    BPIface bp; ObjVsBP obp; ObjPair op;
    PhysicsSystem phys;
    JCtx() : temp(32 * 1024 * 1024), jobs(cMaxPhysicsJobs, cMaxPhysicsBarriers, 3) {
        phys.Init(8192, 0, 32768, 32768, bp, obp, op);
        phys.SetGravity(Vec3(0, -9.81f, 0));
    }
    BodyID add(RefConst<Shape> sh, RVec3 pos, Quat q, bool dyn, float mass = 1.0f, float mu = 0.6f, float e = 0.0f, bool ccd = false, Vec3 vel = Vec3::sZero()) {
        BodyCreationSettings bcs(sh, pos, q, dyn ? EMotionType::Dynamic : EMotionType::Static, dyn ? Layers::MOVING : Layers::NON_MOVING);
        bcs.mFriction = mu; bcs.mRestitution = e; bcs.mLinearVelocity = vel;
        if (ccd) bcs.mMotionQuality = EMotionQuality::LinearCast;
        if (dyn) { bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia; bcs.mMassPropertiesOverride.mMass = mass; }
        return phys.GetBodyInterface().CreateAndAddBody(bcs, dyn ? EActivation::Activate : EActivation::DontActivate);
    }
    void add_ground(float hw = 30.0f) { add(new BoxShape(Vec3(hw, 0.5f, hw)), RVec3(0, -0.5f, 0), Quat::sIdentity(), false); }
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

static RawRes run_ccd(const char* id, float thick, float speed, float yaw, RefConst<Shape> sh) {
    JCtx c; c.phys.SetGravity(Vec3::sZero());
    Quat q = Quat::sRotation(Vec3::sAxisY(), yaw);
    c.add(new BoxShape(Vec3(thick * 0.5f, 50.0f, 200.0f)), RVec3(5.0f, 0, 0), q, false);
    BodyID b = c.add(sh, RVec3(-5.0f, 0, 0), Quat::sIdentity(), true, 1.0f, 0.3f, 0.0f, true, Vec3(speed, 0, 0));
    auto s = c.step_n(20);
    RVec3 pos = c.phys.GetBodyInterface().GetCenterOfMassPosition(b);
    Vec3 fn = q * Vec3(-1, 0, 0);
    double dist = Vec3(pos - RVec3(5.0f, 0, 0)).Dot(fn);
    return finish(id, "m", dist, s);
}

static RawRes run_high_mass() {
    JCtx c; c.add_ground();
    BodyID l = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 0.5f, 0), Quat::sIdentity(), true, 1.0f);
    c.add(new BoxShape(Vec3(1, 1, 1)), RVec3(0, 2.02f, 0), Quat::sIdentity(), true, 1000.0f);
    auto s = c.step_n(180);
    return finish("Behavior_HighMassRatio_1000", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(l).GetY(), s);
}

static RawRes run_tower(const char* id, int n) {
    JCtx c; c.add_ground();
    RefConst<Shape> bx = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
    BodyID top;
    for (int i = 0; i < n; ++i) top = c.add(bx, RVec3(0, 0.5f + i * 1.001f, 0), Quat::sIdentity(), true, 1.0f);
    auto s = c.step_n(180);
    return finish(id, "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY(), s);
}

static RawRes run_friction_ramp() {
    JCtx c;
    float ang = 22.0f * 3.14159265f / 180.0f;
    Quat q = Quat::sRotation(Vec3::sAxisZ(), -ang);
    c.add(new BoxShape(Vec3(12, 0.25f, 8)), RVec3(0, 3.0f, 0), q, false, 0, 1.0f);
    RefConst<Shape> bx = new BoxShape(Vec3(0.45f, 0.45f, 0.45f));
    BodyID low = c.add(bx, RVec3(-5.0f, 5.5f, -2.0f), q, true, 1.0f, 0.05f);
    BodyID high = c.add(bx, RVec3(-5.0f, 5.5f, 2.0f), q, true, 1.0f, 0.85f);
    auto s = c.step_n(120);
    double dx = c.phys.GetBodyInterface().GetCenterOfMassPosition(low).GetX() - c.phys.GetBodyInterface().GetCenterOfMassPosition(high).GetX();
    return finish("Behavior_FrictionRamp_Diff", "m", dx, s);
}

static RawRes run_init_pen() {
    JCtx c; c.add_ground();
    RefConst<Shape> bx = new BoxShape(Vec3(0.5f, 0.5f, 0.5f));
    std::vector<BodyID> bs;
    for (int i = 0; i < 8; ++i) bs.push_back(c.add(bx, RVec3(i * 0.15f, 0.5f, 0), Quat::sIdentity(), true, 1.0f));
    auto s = c.step_n(120);
    double min_y = 1e9;
    for (auto id : bs) min_y = std::min(min_y, (double)c.phys.GetBodyInterface().GetCenterOfMassPosition(id).GetY());
    return finish("Behavior_InitialPenetration_8", "m", min_y, s);
}

static RawRes run_cyl_stack() {
    JCtx c; c.add_ground();
    RefConst<Shape> cyl = new CylinderShape(0.5f, 0.55f);
    BodyID top;
    for (int i = 0; i < 8; ++i) top = c.add(cyl, RVec3(0, 0.5f + i * 1.002f, 0), Quat::sIdentity(), true, 1.5f);
    auto s = c.step_n(240);
    return finish("Cylinder_Stack_8", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(top).GetY(), s);
}

static RefConst<Shape> flat_mesh(int g, float step) {
    VertexList verts;
    for (int iz = 0; iz <= g; ++iz)
        for (int ix = 0; ix <= g; ++ix)
            verts.push_back(Float3((ix - g * 0.5f) * step, 0.0f, (iz - g * 0.5f) * step));
    IndexedTriangleList tris;
    for (int iz = 0; iz < g; ++iz)
        for (int ix = 0; ix < g; ++ix) {
            uint32 i00 = iz * (g + 1) + ix;
            tris.push_back(IndexedTriangle(i00, i00 + g + 1, i00 + 1));
            tris.push_back(IndexedTriangle(i00 + 1, i00 + g + 1, i00 + g + 2));
        }
    return MeshShapeSettings(verts, tris).Create().Get();
}

static RawRes run_planar_slide() {
    JCtx c;
    c.add(flat_mesh(20, 1.5f), RVec3::sZero(), Quat::sIdentity(), false, 0, 0.05f);
    BodyID sl = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(-10.0f, 0.5f, 0), Quat::sIdentity(), true, 1.0f, 0.05f, 0, false, Vec3(12, 0, 0));
    c.phys.OptimizeBroadPhase();
    std::vector<double> s; double max_vy = 0.0;
    for (int i = 0; i < 90; ++i) {
        auto t0 = Clock::now(); c.phys.Update(1.0f / 60.0f, 1, &c.temp, &c.jobs);
        s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        max_vy = std::max(max_vy, (double)std::abs(c.phys.GetBodyInterface().GetLinearVelocity(sl).GetY()));
    }
    return finish("Contact_BoxSlidingPlanarMesh", "m/s", max_vy, s);
}

static RawRes run_sphere_vc() {
    JCtx c;
    c.add(flat_mesh(4, 4.0f), RVec3::sZero(), Quat::sIdentity(), false);
    BodyID sp = c.add(new SphereShape(0.5f), RVec3(0, 1.5f, 0), Quat::sIdentity(), true, 1.0f);
    auto s = c.step_n(90);
    return finish("Contact_SphereMesh_VC", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(sp).GetY(), s);
}

static RawRes run_giant_sphere() {
    JCtx c;
    c.add(new SphereShape(50.0f), RVec3(0, -50.0f, 0), Quat::sIdentity(), false);
    BodyID b = c.add(new BoxShape(Vec3(0.5f, 0.5f, 0.5f)), RVec3(0, 1.5f, 0), Quat::sIdentity(), true, 1.0f);
    auto s = c.step_n(120);
    return finish("Contact_DynamicBoxVsGiantSphere50", "m", c.phys.GetBodyInterface().GetCenterOfMassPosition(b).GetY(), s);
}

static RawRes run_torus() {
    JCtx c; c.add_ground();
    const int N = 12; const float R = 2.8f;
    std::vector<Body*> bs; RefConst<Shape> sh = new BoxShape(Vec3(0.28f, 0.28f, 0.62f));
    for (int i = 0; i < N; ++i) {
        float a = (float)i / N * 6.2831853f;
        BodyCreationSettings bcs(sh, RVec3(std::cos(a) * R, 5.5f, std::sin(a) * R), Quat::sRotation(Vec3::sAxisY(), -a), EMotionType::Dynamic, Layers::MOVING);
        bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia; bcs.mMassPropertiesOverride.mMass = 1.5f;
        Body* b = c.phys.GetBodyInterface().CreateBody(bcs);
        c.phys.GetBodyInterface().AddBody(b->GetID(), EActivation::Activate);
        bs.push_back(b);
    }
    for (int i = 0; i < N; ++i) {
        PointConstraintSettings pcs; pcs.mSpace = EConstraintSpace::LocalToBodyCOM;
        pcs.mPoint1 = RVec3(0, 0, 0.68f); pcs.mPoint2 = RVec3(0, 0, -0.68f);
        c.phys.AddConstraint(pcs.Create(*bs[i], *bs[(i + 1) % N]));
    }
    auto s = c.step_n(180);
    return finish("Joints_ClosedLoopTorus_12", "m", bs[0]->GetCenterOfMassPosition().GetY(), s);
}

static RawRes run_chain_16() {
    JCtx c; c.add_ground();
    Body* prev = c.phys.GetBodyInterface().CreateBody(BodyCreationSettings(new BoxShape(Vec3(0.2f, 0.2f, 0.2f)), RVec3(0, 14.0f, 0), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING));
    c.phys.GetBodyInterface().AddBody(prev->GetID(), EActivation::DontActivate);
    RefConst<Shape> linkSh = new BoxShape(Vec3(0.25f, 0.1f, 0.1f));
    for (int i = 0; i < 16; ++i) {
        BodyCreationSettings bcs(linkSh, RVec3((i + 0.5f) * 0.6f, 14.0f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING);
        bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = (i == 15) ? 15.0f : 1.0f;
        Body* l = c.phys.GetBodyInterface().CreateBody(bcs);
        c.phys.GetBodyInterface().AddBody(l->GetID(), EActivation::Activate);
        PointConstraintSettings pcs; pcs.mSpace = EConstraintSpace::LocalToBodyCOM;
        pcs.mPoint1 = (i == 0) ? RVec3::sZero() : RVec3(0.3f, 0, 0);
        pcs.mPoint2 = RVec3(-0.3f, 0, 0);
        c.phys.AddConstraint(pcs.Create(*prev, *l));
        prev = l;
    }
    auto s = c.step_n(120);
    return finish("Joints_SphericalChain_16", "m", prev->GetCenterOfMassPosition().GetY(), s);
}

static RawRes run_container(const char* id, bool spheres) {
    JCtx c; c.add_ground();
    c.add(new BoxShape(Vec3(0.3f, 2.5f, 5.3f)), RVec3(-5, 2.5f, 0), Quat::sIdentity(), false);
    c.add(new BoxShape(Vec3(0.3f, 2.5f, 5.3f)), RVec3(5, 2.5f, 0), Quat::sIdentity(), false);
    c.add(new BoxShape(Vec3(5.3f, 2.5f, 0.3f)), RVec3(0, 2.5f, -5), Quat::sIdentity(), false);
    c.add(new BoxShape(Vec3(5.3f, 2.5f, 0.3f)), RVec3(0, 2.5f, 5), Quat::sIdentity(), false);
    RefConst<Shape> sh = spheres ? RefConst<Shape>(new SphereShape(0.42f)) : RefConst<Shape>(new BoxShape(Vec3(0.4f, 0.4f, 0.4f)));
    for (int iy = 0; iy < 20; ++iy) for (int ix = 0; ix < 5; ++ix) for (int iz = 0; iz < 5; ++iz)
        c.add(sh, RVec3((ix - 2.0f) * 1.15f, 1.0f + iy * 1.0f, (iz - 2.0f) * 1.15f), Quat::sIdentity(), true, 1.0f, 0.4f, spheres ? 0.2f : 0.1f);
    auto s = c.step_n(180);
    return finish(id, "ms", 0.0, s);
}

static RawRes run_2560_boxes() {
    JCtx c; c.add_ground(120.0f);
    RefConst<Shape> bx = new BoxShape(Vec3(0.45f, 0.45f, 0.45f));
    for (int iy = 0; iy < 10; ++iy) for (int ix = 0; ix < 16; ++ix) for (int iz = 0; iz < 16; ++iz)
        c.add(bx, RVec3((ix - 7.5f) * 1.5f, 0.8f + iy * 1.5f, (iz - 7.5f) * 1.5f), Quat::sIdentity(), true, 1.0f);
    auto s = c.step_n(20);
    return finish("Perf_TenThousandsBoxes_2560", "ms", 0.0, s);
}

int main(int argc, char** argv) {
    RegisterDefaultAllocator(); Factory::sInstance = new Factory(); RegisterTypes();
    const char* out = argc > 1 ? argv[1] : "peel20_jolt.json";
    std::vector<RawRes> res = {
        run_ccd("CCD_01_Sphere_200_Ortho", 0.05f, 200, 0.0f, new SphereShape(0.25f)),
        run_ccd("CCD_02_Box_350_Ortho", 0.04f, 350, 0.0f, new BoxShape(Vec3(0.2f, 0.2f, 0.2f))),
        run_ccd("CCD_03_Sphere_500_Angled", 0.03f, 500, 0.4f, new SphereShape(0.2f)),
        run_ccd("CCD_04_Box_500_Angled", 0.04f, 500, -0.5f, new BoxShape(Vec3(0.25f, 0.25f, 0.25f))),
        run_ccd("CCD_05_Capsule_400_Angled", 0.04f, 400, 0.2f, new CapsuleShape(0.2f, 0.18f)),
        run_ccd("CCD_06_Sphere_850_Thin2cm", 0.02f, 850, 0.0f, new SphereShape(0.2f)),
        run_high_mass(),
        run_tower("Behavior_BoxTower_30", 30),
        run_tower("Behavior_BoxTower_50", 50),
        run_friction_ramp(),
        run_init_pen(),
        run_cyl_stack(),
        run_planar_slide(),
        run_sphere_vc(),
        run_giant_sphere(),
        run_torus(),
        run_chain_16(),
        run_container("Perf_BoxContainer_500_Spheres", true),
        run_container("Perf_BoxContainer_500_Boxes", false),
        run_2560_boxes(),
    };
    std::ofstream f(out);
    f << "{\n  \"engine\": \"JoltPhysics v5.7.0\",\n  \"tests\": [\n";
    for (size_t i = 0; i < res.size(); ++i) {
        const auto& r = res[i];
        f << "    {\"id\":\"" << r.id << "\",\"unit\":\"" << r.unit << "\",\"raw_val\":" << r.raw_val
          << ",\"avg_ms\":" << r.avg_ms << ",\"p95_ms\":" << r.p95_ms << ",\"max_ms\":" << r.max_ms << "}"
          << (i + 1 < res.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    UnregisterTypes(); delete Factory::sInstance;
    std::printf("PEEL20 Jolt done -> %s\n", out);
    return 0;
}
