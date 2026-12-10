#include "PxPhysicsAPI.h"
#include "cooking/PxCooking.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace physx;
using Clock = std::chrono::steady_clock;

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

static PxFilterFlags ccdFilterShader(PxFilterObjectAttributes, PxFilterData, PxFilterObjectAttributes, PxFilterData, PxPairFlags& pf, const void*, PxU32) {
    pf = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eDETECT_CCD_CONTACT;
    return PxFilterFlag::eDEFAULT;
}

struct PCtx {
    PxPhysics* p;
    PxDefaultCpuDispatcher* disp;
    PxScene* scene;
    PxMaterial* mat;
    PCtx(PxPhysics* physics, bool ccd = false, bool grav = true) : p(physics) {
        disp = PxDefaultCpuDispatcherCreate(4);
        PxSceneDesc desc(p->getTolerancesScale());
        desc.gravity = grav ? PxVec3(0, -9.81f, 0) : PxVec3(0, 0, 0);
        desc.cpuDispatcher = disp;
        desc.filterShader = ccd ? ccdFilterShader : PxDefaultSimulationFilterShader;
        desc.solverType = PxSolverType::eTGS;
        desc.broadPhaseType = PxBroadPhaseType::ePABP;
        if (ccd) { desc.flags |= PxSceneFlag::eENABLE_CCD; desc.ccdMaxPasses = 1; }
        scene = p->createScene(desc);
        mat = p->createMaterial(0.6f, 0.6f, 0.0f);
    }
    void add_ground(float hw = 30.0f) {
        scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(0, -0.5f, 0)), PxBoxGeometry(hw, 0.5f, hw), *mat));
    }
    PxRigidDynamic* add_dyn(const PxGeometry& g, PxTransform tr, float mass = 1.0f, PxMaterial* m = nullptr, bool ccd = false, PxVec3 vel = PxVec3(0)) {
        auto* a = PxCreateDynamic(*p, tr, g, *(m ? m : mat), 1.0f);
        PxRigidBodyExt::setMassAndUpdateInertia(*a, mass);
        a->setLinearVelocity(vel);
        if (ccd) a->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD, true);
        scene->addActor(*a);
        return a;
    }
    std::vector<double> step_n(int n) {
        std::vector<double> s; s.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto t0 = Clock::now();
            scene->simulate(1.0f / 60.0f); scene->fetchResults(true);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        return s;
    }
    ~PCtx() { scene->release(); mat->release(); disp->release(); }
};

static RawRes run_ccd(PxPhysics* p, const char* id, float thick, float speed, float yaw, const PxGeometry& g) {
    PCtx c(p, true, false);
    PxQuat q(yaw, PxVec3(0, 1, 0));
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(5.0f, 0, 0), q), PxBoxGeometry(thick * 0.5f, 50.0f, 200.0f), *c.mat));
    auto* b = c.add_dyn(g, PxTransform(PxVec3(-5.0f, 0, 0)), 1.0f, nullptr, true, PxVec3(speed, 0, 0));
    auto s = c.step_n(20);
    PxVec3 pos = b->getGlobalPose().p;
    PxVec3 fn = q.rotate(PxVec3(-1, 0, 0));
    double dist = (pos - PxVec3(5.0f, 0, 0)).dot(fn);
    return finish(id, "m", dist, s);
}

static RawRes run_high_mass(PxPhysics* p) {
    PCtx c(p); c.add_ground();
    auto* l = c.add_dyn(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxTransform(PxVec3(0, 0.5f, 0)), 1.0f);
    c.add_dyn(PxBoxGeometry(1, 1, 1), PxTransform(PxVec3(0, 2.02f, 0)), 1000.0f);
    auto s = c.step_n(180);
    return finish("Behavior_HighMassRatio_1000", "m", l->getGlobalPose().p.y, s);
}

static RawRes run_tower(PxPhysics* p, const char* id, int n) {
    PCtx c(p); c.add_ground();
    PxRigidDynamic* top = nullptr;
    for (int i = 0; i < n; ++i) top = c.add_dyn(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxTransform(PxVec3(0, 0.5f + i * 1.001f, 0)), 1.0f);
    auto s = c.step_n(180);
    return finish(id, "m", top->getGlobalPose().p.y, s);
}

static RawRes run_friction_ramp(PxPhysics* p) {
    PCtx c(p);
    float ang = 22.0f * 3.14159265f / 180.0f;
    PxQuat q(-ang, PxVec3(0, 0, 1));
    PxMaterial* m_ramp = p->createMaterial(1.0f, 1.0f, 0.0f);
    PxMaterial* m_low = p->createMaterial(0.05f, 0.05f, 0.0f);
    PxMaterial* m_high = p->createMaterial(0.85f, 0.85f, 0.0f);
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(0, 3.0f, 0), q), PxBoxGeometry(12, 0.25f, 8), *m_ramp));
    auto* low = c.add_dyn(PxBoxGeometry(0.45f, 0.45f, 0.45f), PxTransform(PxVec3(-5.0f, 5.5f, -2.0f), q), 1.0f, m_low);
    auto* high = c.add_dyn(PxBoxGeometry(0.45f, 0.45f, 0.45f), PxTransform(PxVec3(-5.0f, 5.5f, 2.0f), q), 1.0f, m_high);
    auto s = c.step_n(120);
    double dx = low->getGlobalPose().p.x - high->getGlobalPose().p.x;
    m_ramp->release(); m_low->release(); m_high->release();
    return finish("Behavior_FrictionRamp_Diff", "m", dx, s);
}

static RawRes run_init_pen(PxPhysics* p) {
    PCtx c(p); c.add_ground();
    std::vector<PxRigidDynamic*> bs;
    for (int i = 0; i < 8; ++i) bs.push_back(c.add_dyn(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxTransform(PxVec3(i * 0.15f, 0.5f, 0)), 1.0f));
    auto s = c.step_n(120);
    double min_y = 1e9;
    for (auto* b : bs) min_y = std::min(min_y, (double)b->getGlobalPose().p.y);
    return finish("Behavior_InitialPenetration_8", "m", min_y, s);
}

static RawRes run_cyl_stack(PxPhysics* p) {
    PCtx c(p); c.add_ground();
    std::vector<PxVec3> pts;
    for (int k = 0; k < 16; ++k) {
        float a = (float)k / 16.0f * 6.2831853f;
        pts.push_back(PxVec3(std::cos(a) * 0.55f, -0.5f, std::sin(a) * 0.55f));
        pts.push_back(PxVec3(std::cos(a) * 0.55f,  0.5f, std::sin(a) * 0.55f));
    }
    PxConvexMeshDesc cmd; cmd.points.count = (PxU32)pts.size(); cmd.points.stride = sizeof(PxVec3); cmd.points.data = pts.data();
    cmd.flags = PxConvexFlag::eCOMPUTE_CONVEX;
    PxCookingParams cp(p->getTolerancesScale());
    PxConvexMesh* cm = PxCreateConvexMesh(cp, cmd, p->getPhysicsInsertionCallback());
    PxRigidDynamic* top = nullptr;
    for (int i = 0; i < 8; ++i) top = c.add_dyn(PxConvexMeshGeometry(cm), PxTransform(PxVec3(0, 0.5f + i * 1.002f, 0)), 1.5f);
    auto s = c.step_n(240);
    double ty = top->getGlobalPose().p.y;
    cm->release();
    return finish("Cylinder_Stack_8", "m", ty, s);
}

static PxTriangleMesh* build_flat_mesh(PxPhysics* p, int g, float step) {
    std::vector<PxVec3> verts;
    for (int iz = 0; iz <= g; ++iz) for (int ix = 0; ix <= g; ++ix) verts.push_back(PxVec3((ix - g * 0.5f) * step, 0.0f, (iz - g * 0.5f) * step));
    std::vector<PxU32> inds;
    for (int iz = 0; iz < g; ++iz) for (int ix = 0; ix < g; ++ix) {
        PxU32 i00 = iz * (g + 1) + ix;
        inds.push_back(i00); inds.push_back(i00 + g + 1); inds.push_back(i00 + 1);
        inds.push_back(i00 + 1); inds.push_back(i00 + g + 1); inds.push_back(i00 + g + 2);
    }
    PxTriangleMeshDesc md; md.points.count = (PxU32)verts.size(); md.points.stride = sizeof(PxVec3); md.points.data = verts.data();
    md.triangles.count = (PxU32)(inds.size() / 3); md.triangles.stride = 3 * sizeof(PxU32); md.triangles.data = inds.data();
    PxCookingParams cp(p->getTolerancesScale());
    return PxCreateTriangleMesh(cp, md, p->getPhysicsInsertionCallback());
}

static RawRes run_planar_slide(PxPhysics* p) {
    PCtx c(p);
    PxMaterial* slick = p->createMaterial(0.05f, 0.05f, 0.0f);
    PxTriangleMesh* tm = build_flat_mesh(p, 20, 1.5f);
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxIdentity), PxTriangleMeshGeometry(tm), *slick));
    auto* sl = c.add_dyn(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxTransform(PxVec3(-10.0f, 0.5f, 0)), 1.0f, slick, false, PxVec3(12, 0, 0));
    std::vector<double> s; double max_vy = 0.0;
    for (int i = 0; i < 90; ++i) {
        auto t0 = Clock::now(); c.scene->simulate(1.0f / 60.0f); c.scene->fetchResults(true);
        s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        max_vy = std::max(max_vy, (double)std::abs(sl->getLinearVelocity().y));
    }
    tm->release(); slick->release();
    return finish("Contact_BoxSlidingPlanarMesh", "m/s", max_vy, s);
}

static RawRes run_sphere_vc(PxPhysics* p) {
    PCtx c(p);
    PxTriangleMesh* tm = build_flat_mesh(p, 4, 4.0f);
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxIdentity), PxTriangleMeshGeometry(tm), *c.mat));
    auto* sp = c.add_dyn(PxSphereGeometry(0.5f), PxTransform(PxVec3(0, 1.5f, 0)), 1.0f);
    auto s = c.step_n(90);
    double y = sp->getGlobalPose().p.y;
    tm->release();
    return finish("Contact_SphereMesh_VC", "m", y, s);
}

static RawRes run_giant_sphere(PxPhysics* p) {
    PCtx c(p);
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(0, -50.0f, 0)), PxSphereGeometry(50.0f), *c.mat));
    auto* b = c.add_dyn(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxTransform(PxVec3(0, 1.5f, 0)), 1.0f);
    auto s = c.step_n(120);
    return finish("Contact_DynamicBoxVsGiantSphere50", "m", b->getGlobalPose().p.y, s);
}

static RawRes run_torus(PxPhysics* p) {
    PCtx c(p); c.add_ground();
    const int N = 12; const float R = 2.8f;
    std::vector<PxRigidDynamic*> bs;
    for (int i = 0; i < N; ++i) {
        float a = (float)i / N * 6.2831853f;
        bs.push_back(c.add_dyn(PxBoxGeometry(0.28f, 0.28f, 0.62f), PxTransform(PxVec3(std::cos(a) * R, 5.5f, std::sin(a) * R), PxQuat(-a, PxVec3(0, 1, 0))), 1.5f));
    }
    for (int i = 0; i < N; ++i) {
        auto* j = PxSphericalJointCreate(*p, bs[i], PxTransform(PxVec3(0, 0, 0.68f)), bs[(i + 1) % N], PxTransform(PxVec3(0, 0, -0.68f)));
        j->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, false);
    }
    auto s = c.step_n(180);
    return finish("Joints_ClosedLoopTorus_12", "m", bs[0]->getGlobalPose().p.y, s);
}

static RawRes run_chain_16(PxPhysics* p) {
    PCtx c(p); c.add_ground();
    PxRigidStatic* anchor = PxCreateStatic(*p, PxTransform(PxVec3(0, 14.0f, 0)), PxBoxGeometry(0.2f, 0.2f, 0.2f), *c.mat);
    c.scene->addActor(*anchor);
    PxRigidActor* prev = anchor;
    PxRigidDynamic* tip = nullptr;
    for (int i = 0; i < 16; ++i) {
        tip = c.add_dyn(PxBoxGeometry(0.25f, 0.1f, 0.1f), PxTransform(PxVec3((i + 0.5f) * 0.6f, 14.0f, 0)), (i == 15) ? 15.0f : 1.0f);
        auto* j = PxSphericalJointCreate(*p, prev, PxTransform(i == 0 ? PxVec3(0) : PxVec3(0.3f, 0, 0)), tip, PxTransform(PxVec3(-0.3f, 0, 0)));
        j->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, false);
        prev = tip;
    }
    auto s = c.step_n(120);
    return finish("Joints_SphericalChain_16", "m", tip->getGlobalPose().p.y, s);
}

static RawRes run_container(PxPhysics* p, const char* id, bool spheres) {
    PCtx c(p); c.add_ground();
    PxMaterial* pm = p->createMaterial(0.4f, 0.4f, spheres ? 0.2f : 0.1f);
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(-5, 2.5f, 0)), PxBoxGeometry(0.3f, 2.5f, 5.3f), *pm));
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(5, 2.5f, 0)), PxBoxGeometry(0.3f, 2.5f, 5.3f), *pm));
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(0, 2.5f, -5)), PxBoxGeometry(5.3f, 2.5f, 0.3f), *pm));
    c.scene->addActor(*PxCreateStatic(*p, PxTransform(PxVec3(0, 2.5f, 5)), PxBoxGeometry(5.3f, 2.5f, 0.3f), *pm));
    for (int iy = 0; iy < 20; ++iy) for (int ix = 0; ix < 5; ++ix) for (int iz = 0; iz < 5; ++iz) {
        PxTransform tr(PxVec3((ix - 2.0f) * 1.15f, 1.0f + iy * 1.0f, (iz - 2.0f) * 1.15f));
        if (spheres) c.add_dyn(PxSphereGeometry(0.42f), tr, 1.0f, pm);
        else c.add_dyn(PxBoxGeometry(0.4f, 0.4f, 0.4f), tr, 1.0f, pm);
    }
    auto s = c.step_n(180);
    pm->release();
    return finish(id, "ms", 0.0, s);
}

static RawRes run_2560_boxes(PxPhysics* p) {
    PCtx c(p); c.add_ground(120.0f);
    for (int iy = 0; iy < 10; ++iy) for (int ix = 0; ix < 16; ++ix) for (int iz = 0; iz < 16; ++iz)
        c.add_dyn(PxBoxGeometry(0.45f, 0.45f, 0.45f), PxTransform(PxVec3((ix - 7.5f) * 1.5f, 0.8f + iy * 1.5f, (iz - 7.5f) * 1.5f)), 1.0f);
    auto s = c.step_n(20);
    return finish("Perf_TenThousandsBoxes_2560", "ms", 0.0, s);
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "peel20_physx.json";
    PxDefaultAllocator alloc; PxDefaultErrorCallback err;
    PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, err);
    PxPhysics* p = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, nullptr);
    std::vector<RawRes> res = {
        run_ccd(p, "CCD_01_Sphere_200_Ortho", 0.05f, 200, 0.0f, PxSphereGeometry(0.25f)),
        run_ccd(p, "CCD_02_Box_350_Ortho", 0.04f, 350, 0.0f, PxBoxGeometry(0.2f, 0.2f, 0.2f)),
        run_ccd(p, "CCD_03_Sphere_500_Angled", 0.03f, 500, 0.4f, PxSphereGeometry(0.2f)),
        run_ccd(p, "CCD_04_Box_500_Angled", 0.04f, 500, -0.5f, PxBoxGeometry(0.25f, 0.25f, 0.25f)),
        run_ccd(p, "CCD_05_Capsule_400_Angled", 0.04f, 400, 0.2f, PxCapsuleGeometry(0.18f, 0.2f)),
        run_ccd(p, "CCD_06_Sphere_850_Thin2cm", 0.02f, 850, 0.0f, PxSphereGeometry(0.2f)),
        run_high_mass(p),
        run_tower(p, "Behavior_BoxTower_30", 30),
        run_tower(p, "Behavior_BoxTower_50", 50),
        run_friction_ramp(p),
        run_init_pen(p),
        run_cyl_stack(p),
        run_planar_slide(p),
        run_sphere_vc(p),
        run_giant_sphere(p),
        run_torus(p),
        run_chain_16(p),
        run_container(p, "Perf_BoxContainer_500_Spheres", true),
        run_container(p, "Perf_BoxContainer_500_Boxes", false),
        run_2560_boxes(p),
    };
    std::ofstream f(out);
    f << "{\n  \"engine\": \"NVIDIA PhysX v5.13.0 (CPU-Only)\",\n  \"tests\": [\n";
    for (size_t i = 0; i < res.size(); ++i) {
        const auto& r = res[i];
        f << "    {\"id\":\"" << r.id << "\",\"unit\":\"" << r.unit << "\",\"raw_val\":" << r.raw_val
          << ",\"avg_ms\":" << r.avg_ms << ",\"p95_ms\":" << r.p95_ms << ",\"max_ms\":" << r.max_ms << "}"
          << (i + 1 < res.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    p->release(); foundation->release();
    std::printf("PEEL20 PhysX done -> %s\n", out);
    return 0;
}
