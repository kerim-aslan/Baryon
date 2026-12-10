#include "peel_common.hpp"
#include "PxPhysicsAPI.h"
#include "cooking/PxCooking.h"

using namespace physx;
using Clock = std::chrono::steady_clock;

static PxDefaultAllocator gAlloc;
static PxDefaultErrorCallback gErr;

struct PCtx {
    PxFoundation* fnd = nullptr;
    PxPhysics* phys = nullptr;
    PxDefaultCpuDispatcher* disp = nullptr;
    PxScene* sc = nullptr;
    PxMaterial* mat = nullptr;
    std::vector<PxConvexMesh*> cmeshes;
    std::vector<PxTriangleMesh*> tmeshes;

    PCtx(bool ccd = true) {
        fnd = PxCreateFoundation(PX_PHYSICS_VERSION, gAlloc, gErr);
        phys = PxCreatePhysics(PX_PHYSICS_VERSION, *fnd, PxTolerancesScale(), false, nullptr);
        PxInitExtensions(*phys, nullptr);
        PxSceneDesc sd(phys->getTolerancesScale());
        sd.gravity = PxVec3(0, -9.81f, 0);
        disp = PxDefaultCpuDispatcherCreate(4);
        sd.cpuDispatcher = disp;
        sd.filterShader = PxDefaultSimulationFilterShader;
        sd.solverType = PxSolverType::eTGS;
        sd.broadPhaseType = PxBroadPhaseType::ePABP;
        if (ccd) {
            sd.flags |= PxSceneFlag::eENABLE_CCD;
            sd.ccdMaxPasses = 1;
        }
        sc = phys->createScene(sd);
        mat = phys->createMaterial(0.5f, 0.5f, 0.0f);
    }
    ~PCtx() {
        for (auto* m : cmeshes) m->release();
        for (auto* m : tmeshes) m->release();
        if (sc) sc->release();
        if (disp) disp->release();
        if (mat) mat->release();
        PxCloseExtensions();
        if (phys) phys->release();
        if (fnd) fnd->release();
    }
    PxRigidActor* add(const PxGeometry& g, PxVec3 pos, PxQuat q, bool dyn, float mass = 1.0f, bool ccd = false, PxVec3 vel = PxVec3(0), PxVec3 ang = PxVec3(0), float mu = 0.5f, float e = 0.0f) {
        PxTransform t(pos, q);
        PxMaterial* m = (mu == 0.5f && e == 0.0f) ? mat : phys->createMaterial(mu, mu, e);
        if (dyn) {
            PxRigidDynamic* b = phys->createRigidDynamic(t);
            PxRigidActorExt::createExclusiveShape(*b, g, *m);
            PxRigidBodyExt::setMassAndUpdateInertia(*b, mass);
            b->setLinearVelocity(vel);
            b->setAngularVelocity(ang);
            if (ccd) b->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD, true);
            sc->addActor(*b);
            return b;
        } else {
            PxRigidStatic* b = phys->createRigidStatic(t);
            PxRigidActorExt::createExclusiveShape(*b, g, *m);
            sc->addActor(*b);
            return b;
        }
    }
    void add_ground(float hw = 50.0f) { add(PxBoxGeometry(hw, 0.5f, hw), PxVec3(0, -0.5f, 0), PxQuat(PxIdentity), false); }
    void add_box_container(float h, float side, float depth) {
        add(PxBoxGeometry(depth, side, depth), PxVec3(0, -side, 0), PxQuat(PxIdentity), false);
        add(PxBoxGeometry(side, h, depth), PxVec3(depth, h, 0), PxQuat(PxIdentity), false);
        add(PxBoxGeometry(side, h, depth), PxVec3(-depth, h, 0), PxQuat(PxIdentity), false);
        add(PxBoxGeometry(depth, h, side), PxVec3(0, h, depth), PxQuat(PxIdentity), false);
        add(PxBoxGeometry(depth, h, side), PxVec3(0, h, -depth), PxQuat(PxIdentity), false);
    }
    PxConvexMesh* make_convex(float scale) {
        auto v = make_icosahedron(scale);
        PxConvexMeshDesc desc;
        desc.points.count = (PxU32)v.size();
        desc.points.stride = sizeof(V3);
        desc.points.data = v.data();
        desc.flags = PxConvexFlag::eCOMPUTE_CONVEX;
        PxCookingParams params(phys->getTolerancesScale());
        PxConvexMesh* m = PxCreateConvexMesh(params, desc, phys->getPhysicsInsertionCallback());
        cmeshes.push_back(m);
        return m;
    }
    PxTriangleMesh* make_mesh(const TriMeshData& td) {
        PxTriangleMeshDesc desc;
        desc.points.count = (PxU32)td.verts.size();
        desc.points.stride = sizeof(V3);
        desc.points.data = td.verts.data();
        desc.triangles.count = (PxU32)(td.indices.size() / 3);
        desc.triangles.stride = 3 * sizeof(uint32_t);
        desc.triangles.data = td.indices.data();
        PxCookingParams params(phys->getTolerancesScale());
        PxTriangleMesh* m = PxCreateTriangleMesh(params, desc, phys->getPhysicsInsertionCallback());
        tmeshes.push_back(m);
        return m;
    }
    std::vector<double> step_n(int n) {
        std::vector<double> s; s.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto t0 = Clock::now();
            sc->simulate(1.0f / 60.0f);
            sc->fetchResults(true);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        return s;
    }
};

static void run_cat_ccd(std::vector<RawRes>& out) {
    const float TWOPI = 6.28318530718f;
    // 1
    {
        PCtx c; c.add_box_container(4.0f, 0.01f, 10.0f);
        PxBoxGeometry g(1, 1, 1);
        std::vector<PxRigidActor*> ids;
        for (int i = 0; i < 10; ++i) {
            float a = i * TWOPI / 10.0f;
            PxVec3 p(std::cos(a) * 5.0f, 5.0f, std::sin(a) * 5.0f);
            PxVec3 d(p.x, 0, p.z); d.normalize();
            ids.push_back(c.add(g, p, PxQuat(PxIdentity), true, 1.0f, true, d * 400.0f));
        }
        auto s = c.step_n(20);
        double max_r = 0.0;
        for (auto* a : ids) { PxVec3 p = a->getGlobalPose().p; max_r = std::max(max_r, std::hypot((double)p.x, (double)p.z)); }
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_01", "CCD", "m", max_r, s));
    }
    // 2
    {
        PCtx c; c.add_box_container(4.0f, 0.01f, 10.0f);
        PxBoxGeometry g(0.4f, 0.4f, 0.4f);
        std::vector<PxRigidActor*> ids;
        for (int i = 0; i < 30; ++i) {
            float a = i * TWOPI / 30.0f;
            PxVec3 p(std::cos(a) * 5.0f, 5.0f, std::sin(a) * 5.0f);
            PxVec3 d(p.x, 0, p.z); d.normalize();
            ids.push_back(c.add(g, p, PxQuat(PxIdentity), true, 1.0f, true, d * 200.0f));
        }
        auto s = c.step_n(20);
        double max_r = 0.0;
        for (auto* a : ids) { PxVec3 p = a->getGlobalPose().p; max_r = std::max(max_r, std::hypot((double)p.x, (double)p.z)); }
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_02", "CCD", "m", max_r, s));
    }
    // 3
    {
        PCtx c;
        c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0.0f, 30.0f, 16, 0.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        PxBoxGeometry g(0.04f, 4.0f, 0.04f);
        std::vector<PxRigidActor*> ids;
        for (int i = 0; i < 40; ++i) {
            float a = i * TWOPI / 40.0f;
            PxVec3 p(std::cos(a) * 5.0f, 10.0f, std::sin(a) * 5.0f);
            PxVec3 d(p.x, 0, p.z); d.normalize();
            ids.push_back(c.add(g, p, PxQuat(PxIdentity), true, 1.0f, true, d * 4.0f));
        }
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_03", "CCD", "m", min_y, s));
    }
    // 4
    {
        PCtx c;
        c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0.0f, 40.0f, 24, 2.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        PxConvexMeshGeometry g(c.make_convex(0.5f));
        std::vector<PxRigidActor*> ids;
        for (int x = 0; x < 32; ++x) for (int z = 0; z < 32; ++z) {
            float px = -30.0f + x * (60.0f / 31.0f);
            float pz = -30.0f + z * (60.0f / 31.0f);
            ids.push_back(c.add(g, PxVec3(px, 10.0f, pz), PxQuat(PxIdentity), true, 1.0f, true, PxVec3(0, -100, 0)));
        }
        auto s = c.step_n(30);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_04", "CCD", "m", min_y, s));
    }
    // 5
    {
        PCtx c;
        c.add(PxTriangleMeshGeometry(c.make_mesh(make_sphere_mesh(0, 10, 0, 5.0f, 20))), PxVec3(0), PxQuat(PxIdentity), false);
        PxRigidActor* b = c.add(PxBoxGeometry(1, 1, 1), PxVec3(0, 10, 50), PxQuat(PxIdentity), true, 1.0f, true, PxVec3(0, 0, -1500));
        auto s = c.step_n(20);
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_05", "CCD", "m", b->getGlobalPose().p.z, s));
    }
    // 6
    {
        PCtx c;
        c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(1.0f, 40.0f, 24, 0.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        PxConvexMeshGeometry g(c.make_convex(0.15f));
        std::vector<PxRigidActor*> ids;
        for (int x = 0; x < 32; ++x) for (int z = 0; z < 32; ++z) {
            float px = -35.0f + x * (70.0f / 31.0f);
            float pz = -35.0f + z * (70.0f / 31.0f);
            ids.push_back(c.add(g, PxVec3(px, 20.0f, pz), PxQuat(PxIdentity), true, 1.0f, true, PxVec3(0, -100, 0)));
        }
        auto s = c.step_n(30);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_06", "CCD", "m", min_y, s));
    }
    // 7
    {
        PCtx c;
        c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(1.0f, 40.0f, 24, 0.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        PxConvexMeshGeometry g(c.make_convex(0.15f));
        std::vector<PxRigidActor*> ids;
        for (int x = 0; x < 2; ++x) for (int z = 0; z < 2; ++z) {
            ids.push_back(c.add(g, PxVec3(-3.0f + x * 6.0f, 20.0f, -3.0f + z * 6.0f), PxQuat(PxIdentity), true, 1.0f, true, PxVec3(-100, -200, 0)));
        }
        auto s = c.step_n(60);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_BehaviorAfterImpact", "CCD", "m", min_y, s));
    }
    // 8
    {
        PCtx c; c.add_ground(60.0f);
        PxBoxGeometry g(1, 1, 1);
        for (int i = 0; i < 20; ++i) c.add(g, PxVec3(0, 1.0f + i * 2.0f, 0), PxQuat(PxIdentity), true, 1.0f);
        PxRigidActor* b = c.add(g, PxVec3(0, 10, 110), PxQuat(PxIdentity), true, 1.0f, true, PxVec3(0, 0, -1500));
        auto s = c.step_n(30);
        out.push_back(finish_res("CCDTest_DynamicDynamic_BoxVsStack", "CCD", "m", b->getGlobalPose().p.z, s));
    }
    // 9
    {
        PCtx c; c.sc->setGravity(PxVec3(0));
        c.add(PxBoxGeometry(10.0f, 1.0f, 0.1f), PxVec3(0, 0, 0), PxQuat(PxIdentity), true, 1.0f, true, PxVec3(0), PxVec3(0, 10, 0));
        PxRigidActor* t = c.add(PxBoxGeometry(0.1f, 1.0f, 1.0f), PxVec3(0, 0, 10), PxQuat(PxIdentity), true, 1.0f, true);
        auto s = c.step_n(60);
        PxVec3 p = t->getGlobalPose().p - PxVec3(0, 0, 10);
        out.push_back(finish_res("CCDTest_DynamicDynamic_AngularCCD", "CCD", "m", p.magnitude(), s));
    }
    // 10
    {
        PCtx c; c.add_ground();
        PxBoxGeometry g1(1.5f, 0.5f, 0.5f), g2(0.5f, 0.5f, 1.5f);
        std::vector<PxRigidActor*> ids;
        for (int i = 0; i < 100; ++i) {
            PxRigidDynamic* b = c.phys->createRigidDynamic(PxTransform(PxVec3(0, 2.0f + i * 2.0f, 0)));
            PxRigidActorExt::createExclusiveShape(*b, g1, *c.mat);
            PxRigidActorExt::createExclusiveShape(*b, g2, *c.mat);
            PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f);
            b->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD, true);
            c.sc->addActor(*b);
            ids.push_back(b);
        }
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("CCDTest_DynamicDynamic_CompoundCascade", "CCD", "m", min_y, s));
    }
    // 11
    {
        PCtx c; c.add_ground();
        PxConvexMeshGeometry cv(c.make_convex(0.8f));
        PxBoxGeometry bx(10.0f, 0.1f, 10.0f);
        std::vector<PxRigidActor*> ids;
        for (int i = 0; i < 100; ++i) {
            ids.push_back(c.add((i & 1) ? (const PxGeometry&)cv : (const PxGeometry&)bx, PxVec3(0, 2.0f + i * 2.0f, 0), PxQuat(PxIdentity), true, 1.0f, true));
        }
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("CCDTest_DynamicDynamic_ConvexCascade", "CCD", "m", min_y, s));
    }
    // 12
    {
        PCtx c; c.add_ground();
        PxBoxGeometry bx(10.0f, 0.1f, 10.0f);
        PxRigidActor* top = nullptr;
        for (int i = 0; i < 64; ++i) top = c.add(bx, PxVec3(0, 0.1f + i * 0.2f, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("CCDTest_DynamicDynamic_PileOfThinBoxes", "CCD", "m", top->getGlobalPose().p.y, s));
    }
    // 13
    {
        PCtx c; c.add_ground();
        const float h = 0.01f; float y = h;
        PxRigidActor* top = nullptr;
        for (int i = 0; i < 64; ++i) {
            float coeff = 1.0f - 0.75f * (float(i) / 63.0f);
            top = c.add(PxBoxGeometry(coeff, h, coeff), PxVec3(0, y, 0), PxQuat(PxIdentity), true, 1.0f);
            y += h * 2.0f;
        }
        auto s = c.step_n(120);
        out.push_back(finish_res("CCDTest_DynamicDynamic_PileOfThinBoxes2", "CCD", "m", top->getGlobalPose().p.y, s));
    }
}

static void run_cat_behavior(std::vector<RawRes>& out) {
    // 1-3: Dominos
    auto run_dominos = [&](const char* id, int n, float mu, bool curved) {
        PCtx c(false); c.add_ground();
        PxBoxGeometry g(0.1f, 1.0f, 0.4f);
        PxRigidDynamic* first = nullptr; PxRigidActor* last = nullptr;
        for (int i = 0; i < n; ++i) {
            float a = curved ? i * 0.12f : 0.0f;
            float r = curved ? 8.0f : 0.0f;
            PxVec3 pos = curved ? PxVec3(std::cos(a) * r, 1.0f, std::sin(a) * r) : PxVec3(i * 1.1f, 1.0f, 0.0f);
            PxQuat q = curved ? PxQuat(-a + 1.5708f, PxVec3(0, 1, 0)) : PxQuat(PxIdentity);
            if (i == 0) q = q * PxQuat(-0.25f, PxVec3(0, 0, 1));
            auto* b = c.add(g, pos, q, true, 1.0f, false, PxVec3(0), PxVec3(0), mu, 0.0f);
            if (i == 0) first = (PxRigidDynamic*)b;
            last = b;
        }
        first->setAngularVelocity(PxVec3(0, 0, -3.0f));
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", last->getGlobalPose().p.y, s));
    };
    run_dominos("DominosHighFriction", 20, 0.8f, false);
    run_dominos("DominosLowFriction", 20, 0.1f, false);
    run_dominos("DominosEx", 30, 0.5f, true);

    // 4-5: CapsuleStack, CapsuleStack2 (PhysX capsule is X-aligned, rotate 90deg Z)
    auto run_cap_stack = [&](const char* id, int n, float r, float hh) {
        PCtx c(false); c.add_ground();
        PxCapsuleGeometry g(r, hh);
        PxQuat q(1.570796f, PxVec3(0, 0, 1));
        PxRigidActor* top = nullptr;
        for (int i = 0; i < n; ++i) top = c.add(g, PxVec3(0, (r + hh) + i * 2.0f * (r + hh), 0), q, true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", top->getGlobalPose().p.y, s));
    };
    run_cap_stack("CapsuleStack", 8, 0.4f, 0.4f);
    run_cap_stack("CapsuleStack2", 12, 0.25f, 0.5f);

    // 6. BoxTower
    {
        PCtx c(false); c.add_ground();
        PxBoxGeometry g(0.5f, 0.5f, 0.5f);
        PxRigidActor* top = nullptr;
        for (int i = 0; i < 30; ++i) top = c.add(g, PxVec3(0, 0.5f + i * 1.001f, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("BoxTower", "Behavior", "m", top->getGlobalPose().p.y, s));
    }
    // 7. StackedSpheres
    {
        PCtx c(false); c.add_ground();
        PxSphereGeometry g(0.5f);
        PxRigidActor* top = nullptr;
        for (int i = 0; i < 8; ++i) top = c.add(g, PxVec3(0, 0.5f + i * 1.0f, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("StackedSpheres", "Behavior", "m", top->getGlobalPose().p.y, s));
    }
    // 8. StackedCapsules
    {
        PCtx c(false); c.add_ground();
        PxCapsuleGeometry g(0.3f, 0.5f);
        PxRigidActor* top = nullptr;
        for (int i = 0; i < 8; ++i) {
            PxQuat q = (i & 1) ? PxQuat(1.570796f, PxVec3(0, 1, 0)) : PxQuat(PxIdentity);
            top = c.add(g, PxVec3(0, 0.3f + i * 0.61f, 0), q, true, 1.0f);
        }
        auto s = c.step_n(180);
        out.push_back(finish_res("StackedCapsules", "Behavior", "m", top->getGlobalPose().p.y, s));
    }
    // 9. InitialVelocities
    {
        PCtx c(false); c.add_ground();
        auto* b = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(0, 1, 0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(5, 10, 0), PxVec3(0, 15, 0));
        auto s = c.step_n(120);
        out.push_back(finish_res("InitialVelocities", "Behavior", "m", b->getGlobalPose().p.x, s));
    }
    // 10. GyroscopicPrecession
    {
        PCtx c(false); c.sc->setGravity(PxVec3(0));
        PxRigidDynamic* b = c.phys->createRigidDynamic(PxTransform(PxVec3(0)));
        PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(1.5f, 0.2f, 0.2f), *c.mat);
        PxShape* s2 = PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.2f, 0.8f, 0.2f), *c.mat);
        s2->setLocalPose(PxTransform(PxVec3(0, 0.8f, 0)));
        PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f);
        b->setAngularVelocity(PxVec3(15.0f, 0.5f, 0.0f));
        c.sc->addActor(*b);
        auto s = c.step_n(180);
        out.push_back(finish_res("GyroscopicPrecession", "Behavior", "rad/s", b->getAngularVelocity().magnitude(), s));
    }
    // 11. HighMassRatioCollisions
    {
        PCtx c(false); c.add_ground();
        c.add(PxBoxGeometry(1, 1, 1), PxVec3(-5, 1, 0), PxQuat(PxIdentity), true, 1000.0f, false, PxVec3(10, 0, 0), PxVec3(0), 0.3f, 0.0f);
        auto* l = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(0, 0.5f, 0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(0), PxVec3(0), 0.3f, 0.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("HighMassRatioCollisions", "Behavior", "m", l->getGlobalPose().p.x, s));
    }
    // 12. HighMassRatio
    {
        PCtx c(false); c.add_ground();
        auto* l = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(0, 0.5f, 0), PxQuat(PxIdentity), true, 1.0f);
        c.add(PxBoxGeometry(1, 1, 1), PxVec3(0, 2.02f, 0), PxQuat(PxIdentity), true, 1000.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("HighMassRatio", "Behavior", "m", l->getGlobalPose().p.y, s));
    }
    // 13. InitialPenetration
    {
        PCtx c(false); c.add_ground();
        PxBoxGeometry g(0.5f, 0.5f, 0.5f);
        std::vector<PxRigidActor*> ids;
        for (int i = 0; i < 8; ++i) ids.push_back(c.add(g, PxVec3(i * 0.05f, 0.5f + i * 0.1f, 0), PxQuat(PxIdentity), true, 1.0f));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("InitialPenetration", "Behavior", "m", min_y, s));
    }
    // 14-16: FrictionRamp, FrictionRamp2, FrictionRamp3
    auto run_ramp = [&](const char* id, float angle, float mu1, float mu2, bool sphere_vs_box) {
        PCtx c(false);
        PxQuat q(-angle, PxVec3(0, 0, 1));
        c.add(PxBoxGeometry(15.0f, 0.25f, 6.0f), PxVec3(0, 5.0f, 0), q, false, 0.0f, false, PxVec3(0), PxVec3(0), 1.0f, 0.0f);
        PxVec3 start = PxVec3(0, 5.0f, 0) + q.rotate(PxVec3(-8.0f, 0.75f, 0));
        auto* b1 = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), start + PxVec3(0, 0, -2), q, true, 1.0f, false, PxVec3(0), PxVec3(0), mu1, 0.0f);
        PxRigidActor* b2 = sphere_vs_box
            ? c.add(PxSphereGeometry(0.5f), start + PxVec3(0, 0, 2), q, true, 1.0f, false, PxVec3(0), PxVec3(0), mu2, 0.0f)
            : c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), start + PxVec3(0, 0, 2), q, true, 1.0f, false, PxVec3(0), PxVec3(0), mu2, 0.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", b1->getGlobalPose().p.x - b2->getGlobalPose().p.x, s));
    };
    run_ramp("FrictionRamp", 0.349066f, 0.05f, 0.85f, false);
    run_ramp("FrictionRamp2", 0.523599f, 0.2f, 0.9f, false);
    run_ramp("FrictionRamp3", 0.436332f, 0.5f, 0.5f, true);
    // 17. Restitution
    {
        PCtx c(false); c.add_ground();
        PxRigidActor* top_e = nullptr;
        for (int i = 0; i < 5; ++i) top_e = c.add(PxSphereGeometry(0.5f), PxVec3((i - 2) * 2.0f, 10.0f, 0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(0), PxVec3(0), 0.3f, i * 0.25f);
        auto s = c.step_n(120);
        out.push_back(finish_res("Restitution", "Behavior", "m", top_e->getGlobalPose().p.y, s));
    }
    // 18. GravityRace
    {
        PCtx c(false); c.add_ground();
        auto* b1 = c.add(PxSphereGeometry(0.5f), PxVec3(-2, 50, 0), PxQuat(PxIdentity), true, 1.0f);
        auto* b2 = c.add(PxSphereGeometry(0.5f), PxVec3(2, 50, 0), PxQuat(PxIdentity), true, 100.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("GravityRace", "Behavior", "m", std::abs(b1->getGlobalPose().p.y - b2->getGlobalPose().p.y), s));
    }
    // 19-20: ConvexCompoundsChain, BoxCompoundsChain
    auto run_chain = [&](const char* id, bool use_cv) {
        PCtx c(false);
        PxConvexMeshGeometry cv(use_cv ? c.make_convex(0.4f) : nullptr);
        PxBoxGeometry bx(0.4f, 0.4f, 0.4f);
        const PxGeometry& g = use_cv ? (const PxGeometry&)cv : (const PxGeometry&)bx;
        PxRigidActor* prev = c.add(g, PxVec3(0, 15, 0), PxQuat(PxIdentity), false);
        for (int i = 1; i <= 10; ++i) {
            PxRigidActor* cur = c.add(g, PxVec3(i * 1.0f, 15, 0), PxQuat(PxIdentity), true, 1.0f);
            PxSphericalJointCreate(*c.phys, prev, PxTransform(PxVec3(0.5f, 0, 0)), cur, PxTransform(PxVec3(-0.5f, 0, 0)));
            prev = cur;
        }
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", prev->getGlobalPose().p.y, s));
    };
    run_chain("ConvexCompoundsChain", true);
    run_chain("BoxCompoundsChain", false);
    // 21. BoxOnRotatingPlanarMesh
    {
        PCtx c(false);
        PxRigidDynamic* plat = c.phys->createRigidDynamic(PxTransform(PxVec3(0)));
        PxRigidActorExt::createExclusiveShape(*plat, PxBoxGeometry(10.0f, 0.25f, 10.0f), *c.mat);
        plat->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
        c.sc->addActor(*plat);
        auto* box = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(0, 0.75f, 0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(0), PxVec3(0), 0.8f, 0.0f);
        std::vector<double> s; s.reserve(120);
        for (int i = 0; i < 120; ++i) {
            float a = (i + 1) * 0.004f;
            plat->setKinematicTarget(PxTransform(PxVec3(0), PxQuat(a, PxVec3(0, 0, 1))));
            auto t0 = Clock::now();
            c.sc->simulate(1.0f / 60.0f);
            c.sc->fetchResults(true);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res("BoxOnRotatingPlanarMesh", "Behavior", "m", box->getGlobalPose().p.y, s));
    }
}

static void run_cat_contact(std::vector<RawRes>& out) {
    // 1
    {
        PCtx c(false); c.add(PxSphereGeometry(50.0f), PxVec3(0, -50, 0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(0, 1, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("DynamicBoxVsLargeStaticSphere", "Contact", "m", b->getGlobalPose().p.y, s));
    }
    // 2
    {
        PCtx c(false); c.add(PxSphereGeometry(200.0f), PxVec3(0, -200, 0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxConvexMeshGeometry(c.make_convex(0.5f)), PxVec3(0, 1, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("DynamicConvexVsVeryLargeStaticSphere", "Contact", "m", b->getGlobalPose().p.y, s));
    }
    // 3-6
    auto run_large_box = [&](const char* id, const PxGeometry& g, float y0, PxQuat q = PxQuat(PxIdentity)) {
        PCtx c(false); c.add(PxBoxGeometry(200, 50, 200), PxVec3(0, -50, 0), PxQuat(PxIdentity), false);
        auto* b = c.add(g, PxVec3(0, y0, 0), q, true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Contact", "m", b->getGlobalPose().p.y, s));
    };
    run_large_box("SphereOnLargeBox", PxSphereGeometry(0.5f), 1.0f);
    run_large_box("BoxOnLargeBox", PxBoxGeometry(0.5f, 0.5f, 0.5f), 1.0f);
    run_large_box("CapsuleOnLargeBox", PxCapsuleGeometry(0.4f, 0.5f), 1.5f, PxQuat(1.5708f, PxVec3(0, 0, 1)));
    run_large_box("ThinCapsuleOnBox", PxCapsuleGeometry(0.05f, 1.0f), 0.5f);
    // 7
    {
        PCtx c(false);
        for (int ix : {-1, 1}) for (int iz : {-1, 1})
            c.add(PxBoxGeometry(10, 1, 10), PxVec3(ix * 10.0f, -1.0f, iz * 10.0f), PxQuat(PxIdentity), false);
        auto* b = c.add(PxCapsuleGeometry(0.05f, 2.0f), PxVec3(0, 0.5f, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("ThinCapsuleOnBoxes", "Contact", "m", b->getGlobalPose().p.y, s));
    }
    // 8
    {
        PCtx c(false); c.add_ground();
        PxBoxGeometry g(0.5f, 0.5f, 0.5f);
        std::vector<PxRigidActor*> ids;
        for (int y = 0; y < 3; ++y) for (int x = 0; x < 10; ++x) for (int z = 0; z < 10; ++z)
            ids.push_back(c.add(g, PxVec3(-5.0f + x * 1.1f, 0.5f + y * 1.01f, -5.0f + z * 1.1f), PxQuat(PxIdentity), true, 1.0f));
        auto s = c.step_n(60);
        double min_y = 1e9;
        for (auto* a : ids) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("PCM_Stress", "Contact", "m", min_y, s));
    }
    // 9
    {
        PCtx c(false);
        c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0.0f, 20.0f, 20, 0.0f))), PxVec3(0), PxQuat(PxIdentity), false, 0.0f, false, PxVec3(0), PxVec3(0), 0.05f, 0.0f);
        auto* b = (PxRigidDynamic*)c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(-10, 0.51f, 0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(8, 0, 0), PxVec3(0), 0.05f, 0.0f);
        std::vector<double> s; s.reserve(120);
        double max_vy = 0.0;
        for (int i = 0; i < 120; ++i) {
            auto t0 = Clock::now();
            c.sc->simulate(1.0f / 60.0f); c.sc->fetchResults(true);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            max_vy = std::max(max_vy, (double)std::abs(b->getLinearVelocity().y));
        }
        out.push_back(finish_res("BoxSlidingOnPlanarMesh", "Contact", "m/s", max_vy, s));
    }
    // 10
    {
        PCtx c(false);
        TriMeshData td; td.verts = {{-500, 0, -500}, {0, 0, 500}, {500, 0, -500}}; td.indices = {0, 1, 2};
        c.add(PxTriangleMeshGeometry(c.make_mesh(td)), PxVec3(0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxSphereGeometry(0.5f), PxVec3(0, 1, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("VeryLargeTriangle", "Contact", "m", b->getGlobalPose().p.y, s));
    }
    // 11-14
    auto run_sph_mesh = [&](const char* id, float px, float pz, bool single_tri) {
        PCtx c(false);
        TriMeshData td = single_tri ? TriMeshData{{{-5, 0, -5}, {0, 0, 5}, {5, 0, -5}}, {0, 1, 2}} : make_grid_mesh(0.0f, 10.0f, 10, 0.0f);
        c.add(PxTriangleMeshGeometry(c.make_mesh(td)), PxVec3(0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxSphereGeometry(0.5f), PxVec3(px, 1.0f, pz), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Contact", "m", b->getGlobalPose().p.y, s));
    };
    run_sph_mesh("SphereMeshUnitTest", 0.3f, 0.3f, false);
    run_sph_mesh("SphereMeshUnitTest_FC", 0.0f, 0.0f, true);
    run_sph_mesh("SphereMeshUnitTest_VC", 0.0f, 0.0f, false);
    run_sph_mesh("SphereMeshUnitTest_EC", 1.0f, 0.0f, false);
}

static void run_cat_joints(std::vector<RawRes>& out) {
    // 1. SphericalJoint
    {
        PCtx c(false);
        auto* a = c.add(PxBoxGeometry(0.3f, 0.3f, 0.3f), PxVec3(0, 10, 0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(2, 10, 0), PxQuat(PxIdentity), true, 1.0f);
        PxSphericalJointCreate(*c.phys, a, PxTransform(PxVec3(0)), b, PxTransform(PxVec3(-2, 0, 0)));
        auto s = c.step_n(120);
        out.push_back(finish_res("SphericalJoint", "Joints", "m", b->getGlobalPose().p.y, s));
    }
    // 2-4: Hinges (PhysX revolute rotates around local X, rotate frame 90deg Y so X->Z)
    auto run_hinge = [&](const char* id, bool limited, bool two_link) {
        PCtx c(false);
        PxQuat fz(1.570796f, PxVec3(0, 1, 0));
        auto* base = c.add(PxBoxGeometry(0.3f, 0.3f, 0.3f), PxVec3(0, 10, 0), PxQuat(PxIdentity), false);
        auto* arm = c.add(PxBoxGeometry(1.2f, 0.15f, 0.15f), PxVec3(1.2f, 10, 0), PxQuat(PxIdentity), true, 1.0f);
        auto* j1 = PxRevoluteJointCreate(*c.phys, base, PxTransform(PxVec3(0), fz), arm, PxTransform(PxVec3(-1.2f, 0, 0), fz));
        if (limited) { j1->setLimit(PxJointAngularLimitPair(-0.5f, 0.5f)); j1->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, true); }
        PxRigidActor* tip = arm;
        if (two_link) {
            tip = c.add(PxBoxGeometry(1.2f, 0.15f, 0.15f), PxVec3(3.6f, 10, 0), PxQuat(PxIdentity), true, 1.0f);
            auto* j2 = PxRevoluteJointCreate(*c.phys, arm, PxTransform(PxVec3(1.2f, 0, 0), fz), tip, PxTransform(PxVec3(-1.2f, 0, 0), fz));
            j2->setLimit(PxJointAngularLimitPair(-0.4f, 0.4f)); j2->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, true);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", tip->getGlobalPose().p.y, s));
    };
    run_hinge("HingeJoint", false, false);
    run_hinge("LimitedHingeJoint", true, false);
    run_hinge("LimitedHingeJoint2", true, true);

    // 5-7: Prismatic
    auto run_prism = [&](const char* id, bool limited, bool spring) {
        PCtx c(false);
        auto* base = c.add(PxBoxGeometry(0.3f, 0.3f, 0.3f), PxVec3(0, 5, 0), PxQuat(PxIdentity), false);
        auto* sl = c.add(PxBoxGeometry(0.4f, 0.4f, 0.4f), PxVec3(0, 5, 0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(5, 0, 0));
        auto* j = PxPrismaticJointCreate(*c.phys, base, PxTransform(PxIdentity), sl, PxTransform(PxIdentity));
        if (limited) {
            PxJointLinearLimitPair lim(c.phys->getTolerancesScale(), -1.5f, 1.5f);
            if (spring) { lim.stiffness = 10.0f; lim.damping = 1.0f; }
            j->setLimit(lim); j->setPrismaticJointFlag(PxPrismaticJointFlag::eLIMIT_ENABLED, true);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", sl->getGlobalPose().p.x, s));
    };
    run_prism("PrismaticJoint", false, false);
    run_prism("LimitedPrismaticJoint", true, false);
    run_prism("PrismaticSpring", true, true);

    // 8. FixedJoint
    {
        PCtx c(false);
        auto* a = c.add(PxBoxGeometry(0.3f, 0.3f, 0.3f), PxVec3(0, 10, 0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxBoxGeometry(1.0f, 0.3f, 0.3f), PxVec3(1.3f, 10, 0), PxQuat(PxIdentity), true, 1.0f);
        PxFixedJointCreate(*c.phys, a, PxTransform(PxVec3(0.3f, 0, 0)), b, PxTransform(PxVec3(-1.0f, 0, 0)));
        auto s = c.step_n(120);
        out.push_back(finish_res("FixedJoint", "Joints", "m", b->getGlobalPose().p.y, s));
    }
    // 9. HingeJoint_CheckCollisionBetweenJointed
    {
        PCtx c(false); c.add_ground();
        PxQuat fz(1.570796f, PxVec3(0, 1, 0));
        auto* a = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(0, 2, 0), PxQuat(PxIdentity), true, 1.0f);
        auto* b = c.add(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxVec3(0.5f, 2, 0), PxQuat(PxIdentity), true, 1.0f);
        PxRevoluteJointCreate(*c.phys, a, PxTransform(PxVec3(0.25f, 0, 0), fz), b, PxTransform(PxVec3(-0.25f, 0, 0), fz));
        auto s = c.step_n(120);
        out.push_back(finish_res("HingeJoint_CheckCollisionBetweenJointed", "Joints", "m", std::abs(a->getGlobalPose().p.y - b->getGlobalPose().p.y), s));
    }
    // 10. DistanceJoint
    {
        PCtx c(false);
        auto* a = c.add(PxSphereGeometry(0.2f), PxVec3(0, 15, 0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxSphereGeometry(0.4f), PxVec3(3, 15, 0), PxQuat(PxIdentity), true, 1.0f);
        auto* j = PxDistanceJointCreate(*c.phys, a, PxTransform(PxIdentity), b, PxTransform(PxIdentity));
        j->setMinDistance(3.0f); j->setMaxDistance(3.0f); j->setDistanceJointFlag(PxDistanceJointFlag::eMIN_DISTANCE_ENABLED, true); j->setDistanceJointFlag(PxDistanceJointFlag::eMAX_DISTANCE_ENABLED, true);
        auto s = c.step_n(120);
        out.push_back(finish_res("DistanceJoint", "Joints", "m", (b->getGlobalPose().p - PxVec3(0, 15, 0)).magnitude(), s));
    }
    // 11-14: Torus
    auto run_torus = [&](const char* id, int n, bool multi, float y0) {
        PCtx c(false); c.add_ground();
        float r = n * 0.25f;
        std::vector<PxRigidActor*> ring;
        for (int i = 0; i < n; ++i) {
            float a = i * 6.2831853f / n;
            ring.push_back(c.add(PxBoxGeometry(0.25f, 0.25f, 0.5f), PxVec3(std::cos(a) * r, y0, std::sin(a) * r), PxQuat(-a, PxVec3(0, 1, 0)), true, 1.0f));
        }
        for (int i = 0; i < n; ++i) {
            PxRigidActor* b1 = ring[i], *b2 = ring[(i + 1) % n];
            PxTransform p1 = b1->getGlobalPose(), p2 = b2->getGlobalPose();
            PxTransform mid((p1.p + p2.p) * 0.5f);
            PxFixedJointCreate(*c.phys, b1, p1.getInverse() * mid, b2, p2.getInverse() * mid);
            if (multi) PxFixedJointCreate(*c.phys, b1, p1.getInverse() * mid, b2, p2.getInverse() * mid);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", ring[0]->getGlobalPose().p.y, s));
    };
    run_torus("FixedJointsTorus", 12, false, 3.0f);
    run_torus("FixedJointsTorusMultipleConstraints", 12, true, 3.0f);
    run_torus("FixedJointsTorusStressTest", 24, false, 5.0f);
    run_torus("FixedJointsTorusStressTestMultipleConstraints", 24, true, 5.0f);

    // 15-16 & 23: Chains
    auto run_jchain = [&](const char* id, int n, bool hinge, float tip_mass) {
        PCtx c(false);
        PxQuat fz(1.570796f, PxVec3(0, 1, 0));
        PxBoxGeometry bx(0.4f, 0.2f, 0.2f);
        PxRigidActor* prev = c.add(bx, PxVec3(0, 25, 0), PxQuat(PxIdentity), false);
        for (int i = 1; i <= n; ++i) {
            PxRigidActor* cur = c.add(bx, PxVec3(i * 1.0f, 25, 0), PxQuat(PxIdentity), true, (i == n) ? tip_mass : 1.0f);
            if (hinge) PxRevoluteJointCreate(*c.phys, prev, PxTransform(PxVec3(0.5f, 0, 0), fz), cur, PxTransform(PxVec3(-0.5f, 0, 0), fz));
            else PxSphericalJointCreate(*c.phys, prev, PxTransform(PxVec3(0.5f, 0, 0)), cur, PxTransform(PxVec3(-0.5f, 0, 0)));
            prev = cur;
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", prev->getGlobalPose().p.y, s));
    };
    run_jchain("SphericalJointChain", 16, false, 1.0f);
    run_jchain("HingeJointChain", 16, true, 1.0f);

    // 17-18: Bridges
    auto run_bridge = [&](const char* id, int n, bool hinge) {
        PCtx c(false);
        PxQuat fz(1.570796f, PxVec3(0, 1, 0));
        std::vector<PxRigidActor*> p;
        for (int i = 0; i < n; ++i) {
            float x = (i - (n - 1) * 0.5f) * 1.1f;
            p.push_back(c.add(PxBoxGeometry(0.5f, 0.15f, 1.0f), PxVec3(x, 10, 0), PxQuat(PxIdentity), i > 0 && i < n - 1, 1.0f));
        }
        for (int i = 0; i < n - 1; ++i) {
            if (hinge) PxRevoluteJointCreate(*c.phys, p[i], PxTransform(PxVec3(0.55f, 0, 0), fz), p[i + 1], PxTransform(PxVec3(-0.55f, 0, 0), fz));
            else PxSphericalJointCreate(*c.phys, p[i], PxTransform(PxVec3(0.55f, 0, 0)), p[i + 1], PxTransform(PxVec3(-0.55f, 0, 0)));
        }
        c.add(PxBoxGeometry(0.6f, 0.6f, 0.6f), PxVec3(0, 12, 0), PxQuat(PxIdentity), true, 5.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", p[n / 2]->getGlobalPose().p.y, s));
    };
    run_bridge("BridgeUsingHinges", 12, true);
    run_bridge("CatenaryBridge", 16, false);

    // 19-20: Nets
    auto run_net = [&](const char* id, int g) {
        PCtx c(false);
        std::vector<PxRigidActor*> nodes(g * g);
        PxSphereGeometry sp(0.2f);
        for (int z = 0; z < g; ++z) for (int x = 0; x < g; ++x) {
            bool pin = (x == 0 || x == g - 1) && (z == 0 || z == g - 1);
            nodes[z * g + x] = c.add(sp, PxVec3(x * 1.0f, 12.0f, z * 1.0f), PxQuat(PxIdentity), !pin, 1.0f);
        }
        for (int z = 0; z < g; ++z) for (int x = 0; x < g; ++x) {
            if (x + 1 < g) {
                auto* j = PxDistanceJointCreate(*c.phys, nodes[z * g + x], PxTransform(PxIdentity), nodes[z * g + x + 1], PxTransform(PxIdentity));
                j->setMinDistance(1.0f); j->setMaxDistance(1.0f); j->setDistanceJointFlag(PxDistanceJointFlag::eMIN_DISTANCE_ENABLED, true); j->setDistanceJointFlag(PxDistanceJointFlag::eMAX_DISTANCE_ENABLED, true);
            }
            if (z + 1 < g) {
                auto* j = PxDistanceJointCreate(*c.phys, nodes[z * g + x], PxTransform(PxIdentity), nodes[(z + 1) * g + x], PxTransform(PxIdentity));
                j->setMinDistance(1.0f); j->setMaxDistance(1.0f); j->setDistanceJointFlag(PxDistanceJointFlag::eMIN_DISTANCE_ENABLED, true); j->setDistanceJointFlag(PxDistanceJointFlag::eMAX_DISTANCE_ENABLED, true);
            }
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", nodes[(g / 2) * g + (g / 2)]->getGlobalPose().p.y, s));
    };
    run_net("SphericalJointNet", 6);
    run_net("SphericalJointNet2", 8);

    // 21-22: Ragdolls
    auto spawn_ragdoll = [&](PCtx& c, PxVec3 base) -> PxRigidActor* {
        PxRigidActor* torso = c.add(PxBoxGeometry(0.3f, 0.5f, 0.2f), base, PxQuat(PxIdentity), true, 10.0f);
        auto link = [&](PxVec3 off, PxVec3 he, PxVec3 joff) {
            PxRigidActor* part = c.add(PxBoxGeometry(he.x, he.y, he.z), base + off, PxQuat(PxIdentity), true, 2.0f);
            PxSphericalJointCreate(*c.phys, torso, PxTransform(joff), part, PxTransform(joff - off));
        };
        link(PxVec3(0, 0.8f, 0), PxVec3(0.2f, 0.2f, 0.2f), PxVec3(0, 0.55f, 0));
        link(PxVec3(-0.55f, 0.2f, 0), PxVec3(0.2f, 0.3f, 0.15f), PxVec3(-0.35f, 0.4f, 0));
        link(PxVec3(0.55f, 0.2f, 0), PxVec3(0.2f, 0.3f, 0.15f), PxVec3(0.35f, 0.4f, 0));
        link(PxVec3(-0.2f, -0.9f, 0), PxVec3(0.15f, 0.35f, 0.15f), PxVec3(-0.2f, -0.5f, 0));
        link(PxVec3(0.2f, -0.9f, 0), PxVec3(0.15f, 0.35f, 0.15f), PxVec3(0.2f, -0.5f, 0));
        return torso;
    };
    {
        PCtx c(false); c.add_ground();
        PxRigidActor* t = spawn_ragdoll(c, PxVec3(0, 2, 0));
        auto s = c.step_n(120);
        out.push_back(finish_res("ExplodingRagdoll", "Joints", "m", t->getGlobalPose().p.y, s));
    }
    {
        PCtx c(false); c.add_ground();
        std::vector<PxRigidActor*> ts;
        for (int i = 0; i < 16; ++i) ts.push_back(spawn_ragdoll(c, PxVec3((i % 4 - 1.5f) * 1.5f, 2.0f + (i / 4) * 2.5f, 0)));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* a : ts) min_y = std::min(min_y, (double)a->getGlobalPose().p.y);
        out.push_back(finish_res("PileOfRagdolls_16", "Joints", "m", min_y, s));
    }
    // 23
    run_jchain("StableSphericalChain", 20, false, 10.0f);
}

static void run_cat_perf(std::vector<RawRes>& out) {
    auto run_stacks = [&](const char* id, int cols, int h, float he) {
        PCtx c(false); c.add_ground();
        PxBoxGeometry g(he, he, he);
        for (int cx = 0; cx < cols; ++cx) for (int i = 0; i < h; ++i)
            c.add(g, PxVec3((cx - cols * 0.5f) * (he * 3.0f), he + i * (he * 2.001f), 0), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(60)));
    };
    run_stacks("LargeBoxStack50", 1, 50, 1.0f);
    run_stacks("LargeBoxStack30", 1, 30, 1.0f);
    run_stacks("MediumBoxStack20", 1, 20, 0.5f);
    run_stacks("MediumBoxStacks20", 10, 20, 0.5f);
    run_stacks("ManySmallBoxStacks10", 25, 10, 0.3f);

    auto run_grid_in_box = [&](const char* id, int nx, int ny, int nz, float spacing, int mode) {
        PCtx c(false); c.add_box_container(20.0f, 0.5f, 12.0f);
        PxSphereGeometry sp(0.4f); PxBoxGeometry bx(0.4f, 0.4f, 0.4f); PxCapsuleGeometry cp(0.35f, 0.3f);
        PxConvexMeshGeometry cv(mode == 4 ? c.make_convex(0.45f) : nullptr);
        int k = 0;
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) for (int z = 0; z < nz; ++z) {
            const PxGeometry* g = &sp;
            if (mode == 1) g = &bx;
            else if (mode == 2) g = &cp;
            else if (mode == 3) g = (k % 3 == 0) ? (const PxGeometry*)&sp : ((k % 3 == 1) ? (const PxGeometry*)&bx : (const PxGeometry*)&cp);
            else if (mode == 4) g = (k % 4 == 0) ? (const PxGeometry*)&sp : ((k % 4 == 1) ? (const PxGeometry*)&bx : ((k % 4 == 2) ? (const PxGeometry*)&cp : (const PxGeometry*)&cv));
            c.add(*g, PxVec3((x - nx * 0.5f) * spacing, 1.0f + y * spacing, (z - nz * 0.5f) * spacing), PxQuat(PxIdentity), true, 1.0f);
            ++k;
        }
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(60)));
    };
    run_grid_in_box("BoxContainerAndSpheres", 10, 10, 10, 1.0f, 0);
    run_grid_in_box("BoxContainerAndBoxes", 10, 10, 10, 1.0f, 1);
    run_grid_in_box("BoxContainerAndCapsules", 10, 10, 10, 1.2f, 2);
    run_grid_in_box("PotPourri_Box", 8, 8, 8, 1.1f, 3);
    run_grid_in_box("PotPourri_Box_WithConvexes", 8, 8, 8, 1.1f, 4);

    auto add_cross = [&](PCtx& c, PxVec3 pos) {
        PxRigidDynamic* b = c.phys->createRigidDynamic(PxTransform(pos));
        PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.6f, 0.2f, 0.2f), *c.mat);
        PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.2f, 0.2f, 0.6f), *c.mat);
        PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f);
        c.sc->addActor(*b);
    };
    {
        PCtx c(false); c.add_ground();
        for (int i = 0; i < 320; ++i) add_cross(c, PxVec3((i % 20 - 10) * 2.0f, 1.0f, (i / 20 - 8) * 2.0f));
        out.push_back(finish_res("Compounds320NotTouching", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        PCtx c(false); c.add_ground();
        for (int i = 0; i < 320; ++i) add_cross(c, PxVec3((i % 10 - 5) * 1.15f, 1.0f + (i / 100) * 0.5f, ((i / 10) % 10 - 5) * 1.15f));
        out.push_back(finish_res("Compounds320Touching", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        PCtx c(false); c.add_ground();
        for (int i = 0; i < 20; ++i) add_cross(c, PxVec3(0, 0.3f + i * 0.42f, 0));
        out.push_back(finish_res("StackOfSmallCompounds", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        PCtx c(false); c.add_ground();
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 8; ++x) for (int z = 0; z < 8; ++z)
            add_cross(c, PxVec3((x - 4) * 1.3f, 0.5f + y * 0.6f, (z - 4) * 1.3f));
        out.push_back(finish_res("PileOfSmallCompounds", "Perf", "ms", 0.0, c.step_n(60)));
    }

    auto run_cv_stack = [&](const char* id, int cols, int h) {
        PCtx c(false); c.add_ground(); PxConvexMeshGeometry cv(c.make_convex(0.5f));
        for (int cx = 0; cx < cols; ++cx) for (int i = 0; i < h; ++i)
            c.add(cv, PxVec3((cx - cols * 0.5f) * 1.5f, 0.5f + i * 0.9f, 0), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(60)));
    };
    run_cv_stack("ConvexStack", 1, 20);
    run_cv_stack("ConvexStack2", 1, 30);
    run_cv_stack("ConvexStack3", 10, 10);

    auto run_cv_pile = [&](const char* id, int nx, int ny, int nz, float scale) {
        PCtx c(false); c.add_ground(); PxConvexMeshGeometry cv(c.make_convex(scale));
        float sp = scale * 2.1f;
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) for (int z = 0; z < nz; ++z)
            c.add(cv, PxVec3((x - nx * 0.5f) * sp, scale + y * sp, (z - nz * 0.5f) * sp), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(45)));
    };
    run_cv_pile("PileOfLargeConvexes", 5, 8, 5, 1.0f);
    run_cv_pile("HugePileOfLargeConvexes", 8, 8, 8, 1.0f);
    run_cv_pile("PileOfMediumConvexes", 8, 8, 8, 0.5f);
    run_cv_pile("PileOfSmallConvexes", 10, 10, 10, 0.25f);
    run_cv_pile("ConvexGalore", 10, 5, 10, 0.4f);
    run_cv_pile("ConvexGalore2", 12, 5, 12, 0.4f);
    run_cv_pile("ConvexGalore3", 14, 5, 14, 0.4f);

    {
        PCtx c(false); c.add_ground(80.0f); PxSphereGeometry sp(0.4f);
        for (int y = 0; y < 10; ++y) for (int x = 0; x < 16; ++x) for (int z = 0; z < 16; ++z)
            c.add(sp, PxVec3((x - 8) * 1.0f, 0.5f + y * 0.9f, (z - 8) * 1.0f), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res("TenThousandsSpheres", "Perf", "ms", 0.0, c.step_n(30)));
    }
    {
        PCtx c(false); c.add_ground(80.0f); PxBoxGeometry bx(0.4f, 0.4f, 0.4f);
        for (int y = 0; y < 10; ++y) for (int x = 0; x < 16; ++x) for (int z = 0; z < 16; ++z)
            c.add(bx, PxVec3((x - 8) * 1.0f, 0.5f + y * 0.9f, (z - 8) * 1.0f), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res("TenThousandsBoxes", "Perf", "ms", 0.0, c.step_n(30)));
    }
    {
        PCtx c(false); c.add(PxBoxGeometry(200, 50, 200), PxVec3(0, -50, 0), PxQuat(PxIdentity), false); PxSphereGeometry sp(0.5f);
        for (int y = 0; y < 5; ++y) for (int x = 0; x < 20; ++x) for (int z = 0; z < 10; ++z)
            c.add(sp, PxVec3((x - 10) * 1.2f, 0.6f + y * 1.1f, (z - 5) * 1.2f), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res("SpheresOnLargeBox", "Perf", "ms", 0.0, c.step_n(60)));
    }

    auto run_add_static = [&](const char* id, int count) {
        PCtx c(false); PxBoxGeometry bx(0.5f, 0.5f, 0.5f);
        auto t0 = Clock::now();
        for (int i = 0; i < count; ++i) c.add(bx, PxVec3((i % 50) * 2.0f, 0.0f, (i / 50) * 2.0f), PxQuat(PxIdentity), false);
        double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        out.push_back(finish_res(id, "Perf", "ms", build_ms, c.step_n(10)));
    };
    run_add_static("AddStaticObjects", 2000);
    run_add_static("AddStaticObjects2", 4000);

    auto run_add_dyn = [&](const char* id, int per_frame, bool do_ray) {
        PCtx c(false); c.add_ground(80.0f); PxBoxGeometry bx(0.5f, 0.5f, 0.5f);
        std::vector<double> s; s.reserve(60);
        for (int f = 0; f < 60; ++f) {
            auto t0 = Clock::now();
            for (int i = 0; i < per_frame; ++i) c.add(bx, PxVec3((i - per_frame * 0.5f) * 1.2f, 10.0f + f * 0.2f, 0), PxQuat(PxIdentity), true, 1.0f);
            c.sc->simulate(1.0f / 60.0f); c.sc->fetchResults(true);
            if (do_ray) {
                PxRaycastBuffer hit;
                for (int r = 0; r < 200; ++r) c.sc->raycast(PxVec3((r % 20 - 10) * 1.0f, 30.0f, (r / 20 - 5) * 1.0f), PxVec3(0, -1, 0), 100.0f, hit);
            }
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res(id, "Perf", "ms", 0.0, s));
    };
    run_add_dyn("AddDynamicObjects", 20, false);
    run_add_dyn("AddDynamicObjects2", 40, false);
    run_add_dyn("AddDynamicObjectsAndDoRaycasts", 20, true);

    {
        PCtx c(false); c.add_ground(); PxConvexMeshGeometry cv(c.make_convex(0.4f));
        for (int i = 0; i < 250; ++i) {
            float a = i * 0.6180339f * 6.28318f;
            float y = 2.0f + (i % 10) * 0.5f;
            PxVec3 d(std::cos(a), 0.5f, std::sin(a));
            c.add(cv, PxVec3(d.x * 1.5f, y, d.z * 1.5f), PxQuat(PxIdentity), true, 1.0f, false, d * 15.0f, PxVec3(0), 0.5f, 0.2f);
        }
        out.push_back(finish_res("VoronoiFracture", "Perf", "ms", 0.0, c.step_n(60)));
    }
}

static void run_cat_queries(std::vector<RawRes>& out) {
    auto time_rays = [&](PCtx& c, const char* id, const char* cat, int nr, bool diag) {
        auto t0 = Clock::now();
        int hits = 0;
        PxRaycastBuffer hit;
        PxVec3 dir = diag ? PxVec3(0.1961f, -0.961f, 0.1961f) : PxVec3(0, -1, 0);
        for (int i = 0; i < nr; ++i) {
            float x = ((i % 32) - 16) * 2.0f, z = ((i / 32) % 32 - 16) * 2.0f;
            if (c.sc->raycast(PxVec3(x, 40, z), dir, 120.0f, hit)) ++hits;
        }
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, cat, "hits", (double)hits, s));
    };
    auto mk_pot = [&](PCtx& c, int n, bool dyn) {
        PxSphereGeometry sp(0.6f); PxBoxGeometry bx(0.6f,0.6f,0.6f); PxCapsuleGeometry cp(0.5f,0.4f);
        for (int i = 0; i < n; ++i) {
            const PxGeometry& g = (i%3==0)?(const PxGeometry&)sp:((i%3==1)?(const PxGeometry&)bx:(const PxGeometry&)cp);
            c.add(g, PxVec3(((i%20)-10)*3.0f, (i/400)*3.0f, (((i/20)%20)-10)*3.0f), PxQuat(PxIdentity), dyn, 1.0f);
        }
    };
    { PCtx c(false); mk_pot(c, 500, false); time_rays(c, "PotPourri_StaticRaycasts", "Raycast", 2048, false); }
    { PCtx c(false); mk_pot(c, 1000, false); time_rays(c, "PotPourri_StaticRaycasts2", "Raycast", 4096, false); }
    { PCtx c(false); mk_pot(c, 500, true); time_rays(c, "PotPourri_DynamicRaycasts", "Raycast", 2048, false); }
    { PCtx c(false); mk_pot(c, 1000, true); time_rays(c, "PotPourri_DynamicRaycasts2", "Raycast", 4096, false); }
    { PCtx c(false); c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, 60, 48, 3.0f))), PxVec3(0), PxQuat(PxIdentity), false); time_rays(c, "SceneRaycastVsStaticMeshes_Archipelago1024", "Raycast", 1024, false); }
    { PCtx c(false); c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, 60, 48, 3.0f))), PxVec3(0), PxQuat(PxIdentity), false); time_rays(c, "SceneRaycastVsStaticMeshes_Archipelago16384", "Raycast", 16384, false); }
    { PCtx c(false); for (int k=0;k<3;++k) c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(k*5.0f, 50, 32, 1.5f))), PxVec3(0), PxQuat(PxIdentity), false); time_rays(c, "SceneRaycastVsStaticMeshes_KP_Phantom", "Raycast", 4096, false); }
    { PCtx c(false); mk_pot(c, 512, true); time_rays(c, "SpecularBulletRays", "Raycast", 1024, true); }
    { PCtx c(false); c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, 200, 64, 5.0f))), PxVec3(0), PxQuat(PxIdentity), false); time_rays(c, "PlanetsideBulletRays", "Raycast", 4096, true); }

    auto run_sweep_acc = [&](const char* id, bool mesh) {
        PCtx c(false);
        if (mesh) c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, 20, 16, 0))), PxVec3(0), PxQuat(0.2f, PxVec3(0,0,1)), false);
        else c.add(PxBoxGeometry(10, 1, 10), PxVec3(0), PxQuat(0.2f, PxVec3(0,0,1)), false);
        auto t0 = Clock::now();
        PxSweepBuffer hit;
        bool ok = mesh ? c.sc->sweep(PxSphereGeometry(0.5f), PxTransform(PxVec3(0,20,0)), PxVec3(0,-1,0), 50.0f, hit)
                       : c.sc->sweep(PxBoxGeometry(0.5f,0.5f,0.5f), PxTransform(PxVec3(0,20,0)), PxVec3(0,-1,0), 50.0f, hit);
        double dist = (ok && hit.hasBlock) ? hit.block.distance : -1.0;
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, "Sweep", "m", dist, s));
    };
    run_sweep_acc("SweepAccuracy", false);
    run_sweep_acc("SweepAccuracy2", true);

    auto run_sweep_batch = [&](const char* id, int mode, int n, int scene) {
        PCtx c(false);
        if (scene == 0) c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, 60, 40, 3.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        else if (scene == 1) { for (int k=0;k<3;++k) c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(k*4.0f, 50, 24, 1.5f))), PxVec3(0), PxQuat(PxIdentity), false); }
        else if (scene == 2) c.add(PxTriangleMeshGeometry(c.make_mesh(make_sphere_mesh(0, 0, 0, 15.0f, 24))), PxVec3(0), PxQuat(PxIdentity), false);
        else c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, 150, 48, 4.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        PxBoxGeometry bx(0.5f,0.5f,0.5f); PxSphereGeometry sp(0.5f); PxCapsuleGeometry cp(0.3f,0.5f);
        PxConvexMeshGeometry cv(mode == 3 ? c.make_convex(0.5f) : nullptr);
        const PxGeometry& g = (mode==0)?(const PxGeometry&)bx:((mode==1)?(const PxGeometry&)sp:((mode==2)?(const PxGeometry&)cp:(const PxGeometry&)cv));
        auto t0 = Clock::now();
        int hits = 0; PxSweepBuffer hit;
        for (int i = 0; i < n; ++i) {
            float x = ((i % 16) - 8) * 3.0f, z = ((i / 16) % 16 - 8) * 3.0f;
            if (c.sc->sweep(g, PxTransform(PxVec3(x, 30, z)), PxVec3(0,-1,0), 60.0f, hit)) ++hits;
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

    auto run_ov_batch = [&](const char* id, int mode, int n, int scene, float r = 1.0f) {
        PCtx c(false);
        if (scene == 99) {
            PxSphereGeometry sp(0.5f);
            for (int i=0;i<1000;++i) c.add(sp, PxVec3((i%10-5)*2.0f, (i/100)*2.0f, ((i/10)%10-5)*2.0f), PxQuat(PxIdentity), true, 1.0f);
        } else if (scene == 2) c.add(PxTriangleMeshGeometry(c.make_mesh(make_sphere_mesh(0,0,0,15.0f,24))), PxVec3(0), PxQuat(PxIdentity), false);
        else if (scene == 1) { for (int k=0;k<3;++k) c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(k*4.0f, 50, 24, 1.5f))), PxVec3(0), PxQuat(PxIdentity), false); }
        else c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, 60, 40, 3.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        PxSphereGeometry sp(r); PxBoxGeometry bx(r,r,r); PxCapsuleGeometry cp(r*0.5f, r);
        const PxGeometry& g = (mode==0)?(const PxGeometry&)sp:((mode==1)?(const PxGeometry&)bx:(const PxGeometry&)cp);
        auto t0 = Clock::now();
        int hits = 0; PxOverlapBufferN<256> hit;
        for (int i = 0; i < n; ++i) {
            float x = ((i % 16) - 8) * 3.0f, z = ((i / 16) % 16 - 8) * 3.0f;
            c.sc->overlap(g, PxTransform(PxVec3(x, 0.5f, z)), hit);
            hits += (int)hit.getNbTouches();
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
    auto run_sea = [&](const char* id, int g, bool cv, bool rot) {
        PCtx c(false);
        PxConvexMeshGeometry cg(cv ? c.make_convex(0.45f) : nullptr);
        PxBoxGeometry bg(0.45f,0.45f,0.45f);
        const PxGeometry& sh = cv ? (const PxGeometry&)cg : (const PxGeometry&)bg;
        PxQuat q = rot ? PxQuat(0.5f, PxVec3(0,1,0)) : PxQuat(PxIdentity);
        for (int x=0;x<g;++x) for (int z=0;z<g;++z) c.add(sh, PxVec3((x-g*0.5f)*1.1f, 0, (z-g*0.5f)*1.1f), q, false);
        PxSphereGeometry sp(0.5f);
        for (int i=0;i<16;++i) c.add(sp, PxVec3((i%4-1.5f)*2.0f, 5.0f, (i/4-1.5f)*2.0f), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res(id, "StaticScene", "ms", 0.0, c.step_n(60)));
    };
    run_sea("SeaOfStaticConvexes", 32, true, false);
    run_sea("SeaOfStaticBoxes", 32, false, false);
    run_sea("SeaOfStaticBoxes2", 48, false, false);
    run_sea("SeaOfStaticBoxes3", 32, false, true);

    {
        PCtx c(false); TriMeshData td{{{-20,0,-20},{0,0,20},{20,0,-20}}, {0,1,2}};
        c.add(PxTriangleMeshGeometry(c.make_mesh(td)), PxVec3(0), PxQuat(PxIdentity), false);
        auto* b = c.add(PxSphereGeometry(0.5f), PxVec3(0, 2, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(60);
        out.push_back(finish_res("SingleTriangle", "StaticScene", "m", b->getGlobalPose().p.y, s));
    }
    auto run_mesh_drop = [&](const char* id, int divs, int nbox, float half_w) {
        PCtx c(false); c.add(PxTriangleMeshGeometry(c.make_mesh(make_grid_mesh(0, half_w, divs, 2.0f))), PxVec3(0), PxQuat(PxIdentity), false);
        PxBoxGeometry bx(0.4f,0.4f,0.4f);
        for (int i=0;i<nbox;++i) c.add(bx, PxVec3((i%20-10)*1.2f, 8.0f+(i/200)*1.5f, ((i/20)%10-5)*1.2f), PxQuat(PxIdentity), true, 1.0f);
        out.push_back(finish_res(id, "StaticScene", "ms", 0.0, c.step_n(45)));
    };
    run_mesh_drop("VenusMini100", 24, 100, 30.0f);
    run_mesh_drop("VenusMini1000", 24, 1000, 30.0f);
    run_mesh_drop("VenusMaxi100", 48, 100, 80.0f);
    run_mesh_drop("VenusMaxi1000", 48, 1000, 80.0f);
    run_mesh_drop("Valve", 32, 64, 40.0f);
    run_mesh_drop("Planetside", 64, 64, 150.0f);
    run_mesh_drop("Specular", 32, 64, 40.0f);

    auto run_kin = [&](const char* id, int nk, bool overlap, int ndyn, int nstat) {
        PCtx c(false); c.add_ground(60.0f); PxBoxGeometry kb(0.5f,0.5f,0.5f);
        std::vector<PxRigidDynamic*> ks; float sp = overlap ? 0.6f : 1.5f;
        for (int i=0;i<nk;++i) {
            PxRigidDynamic* k = c.phys->createRigidDynamic(PxTransform(PxVec3((i%8-4)*sp, 1.0f, (i/8-4)*sp)));
            PxRigidActorExt::createExclusiveShape(*k, kb, *c.mat);
            k->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true); c.sc->addActor(*k); ks.push_back(k);
        }
        for (int i=0;i<ndyn;++i) c.add(kb, PxVec3((i%8-4)*1.2f, 3.0f+(i/64)*1.2f, ((i/8)%8-4)*1.2f), PxQuat(PxIdentity), true, 1.0f);
        for (int i=0;i<nstat;++i) c.add(kb, PxVec3((i%8-4)*1.5f, 1.0f, (i/8-4)*1.5f), PxQuat(PxIdentity), false);
        std::vector<double> s; s.reserve(60);
        for (int f=0;f<60;++f) {
            float dx = std::sin(f * 0.1f) * 2.0f;
            for (int i=0;i<nk;++i) ks[i]->setKinematicTarget(PxTransform(PxVec3((i%8-4)*sp + dx, 1.0f, (i/8-4)*sp)));
            auto t0 = Clock::now(); c.sc->simulate(1.0f/60.0f); c.sc->fetchResults(true);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res(id, "Kinematics", "ms", 0.0, s));
    };
    run_kin("KinematicObjects_NoOverlap", 64, false, 0, 0);
    run_kin("KinematicObjects_Overlap", 64, true, 0, 0);
    run_kin("KinematicObjects_NoOverlap_DynamicObjects", 32, false, 128, 0);
    run_kin("KinematicObjects_Overlap_DynamicObjects", 32, true, 128, 0);
    run_kin("KinematicObjects_Overlap_StaticObjects", 32, true, 0, 64);

    auto mk_cyl_in = [](PCtx& c, float r, float hh) -> PxConvexMeshGeometry {
        std::vector<V3> pts;
        for (int i=0;i<16;++i) {
            float a = i * 6.2831853f / 16.0f;
            pts.push_back({std::cos(a)*r, -hh, std::sin(a)*r});
            pts.push_back({std::cos(a)*r,  hh, std::sin(a)*r});
        }
        PxConvexMeshDesc desc; desc.points.count=(PxU32)pts.size(); desc.points.stride=sizeof(V3); desc.points.data=pts.data();
        desc.flags = PxConvexFlag::eCOMPUTE_CONVEX;
        PxConvexMesh* m = PxCreateConvexMesh(PxCookingParams(c.phys->getTolerancesScale()), desc, c.phys->getPhysicsInsertionCallback());
        c.cmeshes.push_back(m);
        return PxConvexMeshGeometry(m);
    };
    {
        PCtx c(false); PxQuat q(-0.349066f, PxVec3(0,0,1));
        c.add(PxBoxGeometry(20, 0.25f, 5), PxVec3(0, 5, 0), q, false);
        auto* cyl = c.add(mk_cyl_in(c, 0.5f, 0.5f), PxVec3(0,5,0) + q.rotate(PxVec3(-12, 0.75f, 0)), q * PxQuat(1.5708f, PxVec3(1,0,0)), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("RollingCylinder", "Cylinders", "m", cyl->getGlobalPose().p.x, s));
    }
    {
        PCtx c(false); c.add_ground(); PxConvexMeshGeometry cg = mk_cyl_in(c, 0.5f, 0.5f);
        PxRigidActor* top = nullptr;
        for (int i=0;i<8;++i) top = c.add(cg, PxVec3(0, 0.5f+i*1.001f, 0), PxQuat(PxIdentity), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("CylinderStack", "Cylinders", "m", top->getGlobalPose().p.y, s));
    }

    // API (4)
    { PCtx c(false); c.add_ground(); auto* b = c.add(PxBoxGeometry(0.5f,0.5f,0.5f), PxVec3(0,1,0), PxQuat(PxIdentity), true, 1.0f); out.push_back(finish_res("CollisionGroups", "API", "m", b->getGlobalPose().p.y, c.step_n(60))); }
    {
        PCtx c(false); c.add_ground(); PxRigidDynamic* b = c.phys->createRigidDynamic(PxTransform(PxVec3(0,1,0)));
        PxShape* sh = PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.5f,0.5f,0.5f), *c.mat);
        sh->setLocalPose(PxTransform(PxVec3(0.4f,0,0))); PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f); c.sc->addActor(*b);
        out.push_back(finish_res("COMLocalOffset", "API", "m", b->getGlobalPose().p.y, c.step_n(60)));
    }
    {
        PCtx c(false); c.sc->setGravity(PxVec3(0));
        auto* b = (PxRigidDynamic*)c.add(PxBoxGeometry(0.5f,0.5f,0.5f), PxVec3(0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(0), PxVec3(0,20,0));
        auto s = c.step_n(60);
        out.push_back(finish_res("AngularVelocity", "API", "rad/s", b->getAngularVelocity().magnitude(), s));
    }
    {
        PCtx c(false); c.sc->setGravity(PxVec3(0));
        auto* b = (PxRigidDynamic*)c.add(PxBoxGeometry(0.5f,0.5f,0.5f), PxVec3(0), PxQuat(PxIdentity), true, 1.0f);
        std::vector<double> s; s.reserve(60);
        for (int i=0;i<60;++i) { b->addTorque(PxVec3(0,10,0)); auto t0=Clock::now(); c.sc->simulate(1.0f/60.0f); c.sc->fetchResults(true); s.push_back(std::chrono::duration<double,std::milli>(Clock::now()-t0).count()); }
        out.push_back(finish_res("AddLocalTorque", "API", "rad/s", b->getAngularVelocity().magnitude(), s));
    }

    // VehicleTest & EmptyScene
    {
        PCtx c(false); c.add_ground(80.0f);
        PxQuat fz(1.570796f, PxVec3(0, 1, 0));
        auto* ch = c.add(PxBoxGeometry(1.5f, 0.3f, 0.8f), PxVec3(0, 1.0f, 0), PxQuat(PxIdentity), true, 10.0f, false, PxVec3(8,0,0));
        PxSphereGeometry wh(0.4f);
        PxVec3 offs[4] = {{-1, 0.6f, -1}, {-1, 0.6f, 1}, {1, 0.6f, -1}, {1, 0.6f, 1}};
        for (auto& o : offs) {
            auto* w = c.add(wh, o + PxVec3(0, 0.4f, 0), PxQuat(PxIdentity), true, 1.0f, false, PxVec3(0), PxVec3(0), 0.9f, 0.0f);
            PxRevoluteJointCreate(*c.phys, ch, PxTransform(o, fz), w, PxTransform(PxVec3(0), fz));
        }
        auto s = c.step_n(120);
        out.push_back(finish_res("VehicleTest", "Joints_WIP", "m", ch->getGlobalPose().p.x, s));
    }
    { PCtx c(false); out.push_back(finish_res("EmptyScene", "API", "ms", 0.0, c.step_n(60))); }
}

int main(int argc, char** argv) {
    std::string cat = (argc > 1) ? argv[1] : "ccd";
    std::vector<RawRes> res;
    if (cat == "ccd" || cat == "all") run_cat_ccd(res);
    if (cat == "behavior" || cat == "all") run_cat_behavior(res);
    if (cat == "contact" || cat == "all") run_cat_contact(res);
    if (cat == "joints" || cat == "all") run_cat_joints(res);
    if (cat == "perf" || cat == "all") run_cat_perf(res);
    if (cat == "queries" || cat == "all") run_cat_queries(res);
    if (cat == "misc" || cat == "all") run_cat_misc(res);
    write_peel_json("peel_" + cat + "_physx.json", "NVIDIA PhysX v5.13.0 CPU-Only", res);
    std::printf("PEEL %s PhysX done (%zu tests)\n", cat.c_str(), res.size());
    return 0;
}
