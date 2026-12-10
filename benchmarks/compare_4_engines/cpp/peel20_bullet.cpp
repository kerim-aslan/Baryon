#include <btBulletDynamicsCommon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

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

struct BCtx {
    btDefaultCollisionConfiguration* cfg;
    btCollisionDispatcher* disp;
    btDbvtBroadphase* bp;
    btSequentialImpulseConstraintSolver* solver;
    btDiscreteDynamicsWorld* world;
    std::vector<btCollisionShape*> shapes;
    std::vector<btRigidBody*> bodies;
    std::vector<btTypedConstraint*> joints;
    BCtx(bool grav = true) {
        cfg = new btDefaultCollisionConfiguration();
        disp = new btCollisionDispatcher(cfg);
        bp = new btDbvtBroadphase();
        solver = new btSequentialImpulseConstraintSolver();
        world = new btDiscreteDynamicsWorld(disp, bp, solver, cfg);
        world->setGravity(grav ? btVector3(0, -9.81f, 0) : btVector3(0, 0, 0));
    }
    btRigidBody* add(btCollisionShape* sh, btVector3 pos, btQuaternion q, float mass, float mu = 0.6f, float e = 0.0f, bool own = false, bool ccd = false, btVector3 vel = btVector3(0, 0, 0)) {
        if (own) shapes.push_back(sh);
        btTransform tr; tr.setIdentity(); tr.setOrigin(pos); tr.setRotation(q);
        btVector3 inertia(0, 0, 0);
        if (mass > 0) sh->calculateLocalInertia(mass, inertia);
        btRigidBody::btRigidBodyConstructionInfo ci(mass, new btDefaultMotionState(tr), sh, inertia);
        ci.m_friction = mu; ci.m_restitution = e;
        auto* b = new btRigidBody(ci);
        b->setLinearVelocity(vel);
        if (ccd) { b->setCcdMotionThreshold(0.1f); b->setCcdSweptSphereRadius(0.18f); }
        world->addRigidBody(b); bodies.push_back(b);
        return b;
    }
    void add_ground(float hw = 30.0f) { add(new btBoxShape(btVector3(hw, 0.5f, hw)), btVector3(0, -0.5f, 0), btQuaternion::getIdentity(), 0, 0.6f, 0, true); }
    std::vector<double> step_n(int n) {
        std::vector<double> s; s.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto t0 = Clock::now();
            world->stepSimulation(1.0f / 60.0f, 0, 1.0f / 60.0f);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        return s;
    }
    ~BCtx() {
        for (auto* j : joints) { world->removeConstraint(j); delete j; }
        for (auto* b : bodies) { world->removeRigidBody(b); delete b->getMotionState(); delete b; }
        for (auto* s : shapes) delete s;
        delete world; delete solver; delete bp; delete disp; delete cfg;
    }
};

static RawRes run_ccd(const char* id, float thick, float speed, float yaw, btCollisionShape* sh) {
    BCtx c(false);
    btQuaternion q(btVector3(0, 1, 0), yaw);
    c.add(new btBoxShape(btVector3(thick * 0.5f, 50.0f, 200.0f)), btVector3(5.0f, 0, 0), q, 0, 0.3f, 0, true);
    auto* b = c.add(sh, btVector3(-5.0f, 0, 0), btQuaternion::getIdentity(), 1.0f, 0.3f, 0, true, true, btVector3(speed, 0, 0));
    auto s = c.step_n(20);
    btVector3 pos = b->getWorldTransform().getOrigin();
    btVector3 fn = quatRotate(q, btVector3(-1, 0, 0));
    double dist = (pos - btVector3(5.0f, 0, 0)).dot(fn);
    return finish(id, "m", dist, s);
}

static RawRes run_high_mass() {
    BCtx c; c.add_ground();
    auto* l = c.add(new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)), btVector3(0, 0.5f, 0), btQuaternion::getIdentity(), 1.0f, 0.6f, 0, true);
    c.add(new btBoxShape(btVector3(1, 1, 1)), btVector3(0, 2.02f, 0), btQuaternion::getIdentity(), 1000.0f, 0.6f, 0, true);
    auto s = c.step_n(180);
    return finish("Behavior_HighMassRatio_1000", "m", l->getWorldTransform().getOrigin().y(), s);
}

static RawRes run_tower(const char* id, int n) {
    BCtx c; c.add_ground();
    auto* bx = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bx);
    btRigidBody* top = nullptr;
    for (int i = 0; i < n; ++i) top = c.add(bx, btVector3(0, 0.5f + i * 1.001f, 0), btQuaternion::getIdentity(), 1.0f);
    auto s = c.step_n(180);
    return finish(id, "m", top->getWorldTransform().getOrigin().y(), s);
}

static RawRes run_friction_ramp() {
    BCtx c;
    float ang = 22.0f * 3.14159265f / 180.0f;
    btQuaternion q(btVector3(0, 0, 1), -ang);
    c.add(new btBoxShape(btVector3(12, 0.25f, 8)), btVector3(0, 3.0f, 0), q, 0, 1.0f, 0, true);
    auto* bx = new btBoxShape(btVector3(0.45f, 0.45f, 0.45f)); c.shapes.push_back(bx);
    auto* low = c.add(bx, btVector3(-5.0f, 5.5f, -2.0f), q, 1.0f, 0.05f);
    auto* high = c.add(bx, btVector3(-5.0f, 5.5f, 2.0f), q, 1.0f, 0.85f);
    auto s = c.step_n(120);
    double dx = low->getWorldTransform().getOrigin().x() - high->getWorldTransform().getOrigin().x();
    return finish("Behavior_FrictionRamp_Diff", "m", dx, s);
}

static RawRes run_init_pen() {
    BCtx c; c.add_ground();
    auto* bx = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bx);
    std::vector<btRigidBody*> bs;
    for (int i = 0; i < 8; ++i) bs.push_back(c.add(bx, btVector3(i * 0.15f, 0.5f, 0), btQuaternion::getIdentity(), 1.0f));
    auto s = c.step_n(120);
    double min_y = 1e9;
    for (auto* b : bs) min_y = std::min(min_y, (double)b->getWorldTransform().getOrigin().y());
    return finish("Behavior_InitialPenetration_8", "m", min_y, s);
}

static RawRes run_cyl_stack() {
    BCtx c; c.add_ground();
    auto* cyl = new btCylinderShape(btVector3(0.55f, 0.5f, 0.55f)); c.shapes.push_back(cyl);
    btRigidBody* top = nullptr;
    for (int i = 0; i < 8; ++i) top = c.add(cyl, btVector3(0, 0.5f + i * 1.002f, 0), btQuaternion::getIdentity(), 1.5f);
    auto s = c.step_n(240);
    return finish("Cylinder_Stack_8", "m", top->getWorldTransform().getOrigin().y(), s);
}

static btBvhTriangleMeshShape* build_flat_mesh(int g, float step, btTriangleMesh*& out_tm) {
    out_tm = new btTriangleMesh();
    for (int iz = 0; iz < g; ++iz) for (int ix = 0; ix < g; ++ix) {
        float x0 = (ix - g * 0.5f) * step, x1 = (ix + 1 - g * 0.5f) * step;
        float z0 = (iz - g * 0.5f) * step, z1 = (iz + 1 - g * 0.5f) * step;
        out_tm->addTriangle(btVector3(x0, 0, z0), btVector3(x0, 0, z1), btVector3(x1, 0, z0));
        out_tm->addTriangle(btVector3(x1, 0, z0), btVector3(x0, 0, z1), btVector3(x1, 0, z1));
    }
    return new btBvhTriangleMeshShape(out_tm, true);
}

static RawRes run_planar_slide() {
    BCtx c; btTriangleMesh* tm = nullptr;
    c.add(build_flat_mesh(20, 1.5f, tm), btVector3(0, 0, 0), btQuaternion::getIdentity(), 0, 0.05f, 0, true);
    auto* sl = c.add(new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)), btVector3(-10.0f, 0.5f, 0), btQuaternion::getIdentity(), 1.0f, 0.05f, 0, true, false, btVector3(12, 0, 0));
    std::vector<double> s; double max_vy = 0.0;
    for (int i = 0; i < 90; ++i) {
        auto t0 = Clock::now(); c.world->stepSimulation(1.0f / 60.0f, 0, 1.0f / 60.0f);
        s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        max_vy = std::max(max_vy, (double)std::abs(sl->getLinearVelocity().y()));
    }
    delete tm;
    return finish("Contact_BoxSlidingPlanarMesh", "m/s", max_vy, s);
}

static RawRes run_sphere_vc() {
    BCtx c; btTriangleMesh* tm = nullptr;
    c.add(build_flat_mesh(4, 4.0f, tm), btVector3(0, 0, 0), btQuaternion::getIdentity(), 0, 0.6f, 0, true);
    auto* sp = c.add(new btSphereShape(0.5f), btVector3(0, 1.5f, 0), btQuaternion::getIdentity(), 1.0f, 0.6f, 0, true);
    auto s = c.step_n(90);
    delete tm;
    return finish("Contact_SphereMesh_VC", "m", sp->getWorldTransform().getOrigin().y(), s);
}

static RawRes run_giant_sphere() {
    BCtx c;
    c.add(new btSphereShape(50.0f), btVector3(0, -50.0f, 0), btQuaternion::getIdentity(), 0, 0.6f, 0, true);
    auto* b = c.add(new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)), btVector3(0, 1.5f, 0), btQuaternion::getIdentity(), 1.0f, 0.6f, 0, true);
    auto s = c.step_n(120);
    return finish("Contact_DynamicBoxVsGiantSphere50", "m", b->getWorldTransform().getOrigin().y(), s);
}

static RawRes run_torus() {
    BCtx c; c.add_ground();
    auto* sh = new btBoxShape(btVector3(0.28f, 0.28f, 0.62f)); c.shapes.push_back(sh);
    const int N = 12; const float R = 2.8f; std::vector<btRigidBody*> bs;
    for (int i = 0; i < N; ++i) {
        float a = (float)i / N * 6.2831853f;
        bs.push_back(c.add(sh, btVector3(std::cos(a) * R, 5.5f, std::sin(a) * R), btQuaternion(btVector3(0, 1, 0), -a), 1.5f));
    }
    for (int i = 0; i < N; ++i) {
        auto* j = new btPoint2PointConstraint(*bs[i], *bs[(i + 1) % N], btVector3(0, 0, 0.68f), btVector3(0, 0, -0.68f));
        c.world->addConstraint(j, true); c.joints.push_back(j);
    }
    auto s = c.step_n(180);
    return finish("Joints_ClosedLoopTorus_12", "m", bs[0]->getWorldTransform().getOrigin().y(), s);
}

static RawRes run_chain_16() {
    BCtx c; c.add_ground();
    btRigidBody* prev = c.add(new btBoxShape(btVector3(0.2f, 0.2f, 0.2f)), btVector3(0, 14.0f, 0), btQuaternion::getIdentity(), 0, 0.5f, 0, true);
    auto* sh = new btBoxShape(btVector3(0.25f, 0.1f, 0.1f)); c.shapes.push_back(sh);
    for (int i = 0; i < 16; ++i) {
        btRigidBody* l = c.add(sh, btVector3((i + 0.5f) * 0.6f, 14.0f, 0), btQuaternion::getIdentity(), (i == 15) ? 15.0f : 1.0f);
        auto* j = new btPoint2PointConstraint(*prev, *l, i == 0 ? btVector3(0, 0, 0) : btVector3(0.3f, 0, 0), btVector3(-0.3f, 0, 0));
        c.world->addConstraint(j, true); c.joints.push_back(j);
        prev = l;
    }
    auto s = c.step_n(120);
    return finish("Joints_SphericalChain_16", "m", prev->getWorldTransform().getOrigin().y(), s);
}

static RawRes run_container(const char* id, bool spheres) {
    BCtx c; c.add_ground();
    c.add(new btBoxShape(btVector3(0.3f, 2.5f, 5.3f)), btVector3(-5, 2.5f, 0), btQuaternion::getIdentity(), 0, 0.4f, 0.1f, true);
    c.add(new btBoxShape(btVector3(0.3f, 2.5f, 5.3f)), btVector3(5, 2.5f, 0), btQuaternion::getIdentity(), 0, 0.4f, 0.1f, true);
    c.add(new btBoxShape(btVector3(5.3f, 2.5f, 0.3f)), btVector3(0, 2.5f, -5), btQuaternion::getIdentity(), 0, 0.4f, 0.1f, true);
    c.add(new btBoxShape(btVector3(5.3f, 2.5f, 0.3f)), btVector3(0, 2.5f, 5), btQuaternion::getIdentity(), 0, 0.4f, 0.1f, true);
    btCollisionShape* sh = spheres ? (btCollisionShape*)new btSphereShape(0.42f) : (btCollisionShape*)new btBoxShape(btVector3(0.4f, 0.4f, 0.4f));
    c.shapes.push_back(sh);
    for (int iy = 0; iy < 20; ++iy) for (int ix = 0; ix < 5; ++ix) for (int iz = 0; iz < 5; ++iz)
        c.add(sh, btVector3((ix - 2.0f) * 1.15f, 1.0f + iy * 1.0f, (iz - 2.0f) * 1.15f), btQuaternion::getIdentity(), 1.0f, 0.4f, spheres ? 0.2f : 0.1f);
    auto s = c.step_n(180);
    return finish(id, "ms", 0.0, s);
}

static RawRes run_2560_boxes() {
    BCtx c; c.add_ground(120.0f);
    auto* bx = new btBoxShape(btVector3(0.45f, 0.45f, 0.45f)); c.shapes.push_back(bx);
    for (int iy = 0; iy < 10; ++iy) for (int ix = 0; ix < 16; ++ix) for (int iz = 0; iz < 16; ++iz)
        c.add(bx, btVector3((ix - 7.5f) * 1.5f, 0.8f + iy * 1.5f, (iz - 7.5f) * 1.5f), btQuaternion::getIdentity(), 1.0f);
    auto s = c.step_n(20);
    return finish("Perf_TenThousandsBoxes_2560", "ms", 0.0, s);
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "peel20_bullet.json";
    std::vector<RawRes> res = {
        run_ccd("CCD_01_Sphere_200_Ortho", 0.05f, 200, 0.0f, new btSphereShape(0.25f)),
        run_ccd("CCD_02_Box_350_Ortho", 0.04f, 350, 0.0f, new btBoxShape(btVector3(0.2f, 0.2f, 0.2f))),
        run_ccd("CCD_03_Sphere_500_Angled", 0.03f, 500, 0.4f, new btSphereShape(0.2f)),
        run_ccd("CCD_04_Box_500_Angled", 0.04f, 500, -0.5f, new btBoxShape(btVector3(0.25f, 0.25f, 0.25f))),
        run_ccd("CCD_05_Capsule_400_Angled", 0.04f, 400, 0.2f, new btCapsuleShape(0.18f, 0.4f)),
        run_ccd("CCD_06_Sphere_850_Thin2cm", 0.02f, 850, 0.0f, new btSphereShape(0.2f)),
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
    f << "{\n  \"engine\": \"Bullet3 v3.27\",\n  \"tests\": [\n";
    for (size_t i = 0; i < res.size(); ++i) {
        const auto& r = res[i];
        f << "    {\"id\":\"" << r.id << "\",\"unit\":\"" << r.unit << "\",\"raw_val\":" << r.raw_val
          << ",\"avg_ms\":" << r.avg_ms << ",\"p95_ms\":" << r.p95_ms << ",\"max_ms\":" << r.max_ms << "}"
          << (i + 1 < res.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    std::printf("PEEL20 Bullet3 done -> %s\n", out);
    return 0;
}
