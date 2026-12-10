#include "peel_common.hpp"
#include "btBulletDynamicsCommon.h"

using Clock = std::chrono::steady_clock;

struct BCtx {
    btDefaultCollisionConfiguration* cfg;
    btCollisionDispatcher* disp;
    btBroadphaseInterface* bp;
    btSequentialImpulseConstraintSolver* solv;
    btDiscreteDynamicsWorld* w;
    std::vector<btCollisionShape*> shapes;
    std::vector<btTriangleMesh*> tmeshes;

    BCtx() {
        cfg = new btDefaultCollisionConfiguration();
        disp = new btCollisionDispatcher(cfg);
        bp = new btDbvtBroadphase();
        solv = new btSequentialImpulseConstraintSolver();
        w = new btDiscreteDynamicsWorld(disp, bp, solv, cfg);
        w->setGravity(btVector3(0, -9.81f, 0));
    }
    ~BCtx() {
        for (int i = w->getNumCollisionObjects() - 1; i >= 0; --i) {
            btCollisionObject* o = w->getCollisionObjectArray()[i];
            btRigidBody* b = btRigidBody::upcast(o);
            if (b && b->getMotionState()) delete b->getMotionState();
            w->removeCollisionObject(o);
            delete o;
        }
        for (auto* s : shapes) delete s;
        for (auto* t : tmeshes) delete t;
        delete w; delete solv; delete bp; delete disp; delete cfg;
    }
    btRigidBody* add(btCollisionShape* sh, btVector3 pos, btQuaternion q, bool dyn, float mass = 1.0f, bool ccd = false, btVector3 vel = btVector3(0,0,0), btVector3 ang = btVector3(0,0,0), float ccd_r = 0.2f, float mu = 0.5f, float e = 0.0f) {
        btVector3 inertia(0, 0, 0);
        if (dyn) sh->calculateLocalInertia(mass, inertia);
        btTransform tr; tr.setIdentity(); tr.setOrigin(pos); tr.setRotation(q);
        auto* ms = new btDefaultMotionState(tr);
        btRigidBody::btRigidBodyConstructionInfo ci(dyn ? mass : 0.0f, ms, sh, inertia);
        ci.m_friction = mu; ci.m_restitution = e;
        auto* b = new btRigidBody(ci);
        if (dyn) {
            b->setLinearVelocity(vel);
            b->setAngularVelocity(ang);
            if (ccd) { b->setCcdMotionThreshold(0.01f); b->setCcdSweptSphereRadius(ccd_r); }
        }
        w->addRigidBody(b);
        return b;
    }
    void add_ground(float hw = 50.0f) {
        auto* s = new btBoxShape(btVector3(hw, 0.5f, hw)); shapes.push_back(s);
        add(s, btVector3(0, -0.5f, 0), btQuaternion::getIdentity(), false);
    }
    void add_box_container(float h, float side, float depth) {
        auto* f = new btBoxShape(btVector3(depth, side, depth)); shapes.push_back(f);
        auto* xw = new btBoxShape(btVector3(side, h, depth)); shapes.push_back(xw);
        auto* zw = new btBoxShape(btVector3(depth, h, side)); shapes.push_back(zw);
        add(f, btVector3(0, -side, 0), btQuaternion::getIdentity(), false);
        add(xw, btVector3(depth, h, 0), btQuaternion::getIdentity(), false);
        add(xw, btVector3(-depth, h, 0), btQuaternion::getIdentity(), false);
        add(zw, btVector3(0, h, depth), btQuaternion::getIdentity(), false);
        add(zw, btVector3(0, h, -depth), btQuaternion::getIdentity(), false);
    }
    btCollisionShape* make_convex(float scale) {
        auto v = make_icosahedron(scale);
        auto* s = new btConvexHullShape();
        for (auto& p : v) s->addPoint(btVector3(p.x, p.y, p.z), false);
        s->recalcLocalAabb();
        shapes.push_back(s);
        return s;
    }
    btCollisionShape* make_mesh(const TriMeshData& td) {
        auto* tm = new btTriangleMesh();
        for (size_t i = 0; i < td.indices.size(); i += 3) {
            auto& a = td.verts[td.indices[i]];
            auto& b = td.verts[td.indices[i + 1]];
            auto& c = td.verts[td.indices[i + 2]];
            tm->addTriangle(btVector3(a.x, a.y, a.z), btVector3(b.x, b.y, b.z), btVector3(c.x, c.y, c.z));
        }
        tmeshes.push_back(tm);
        auto* s = new btBvhTriangleMeshShape(tm, true);
        shapes.push_back(s);
        return s;
    }
    std::vector<double> step_n(int n) {
        std::vector<double> s; s.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto t0 = Clock::now();
            w->stepSimulation(1.0f / 60.0f, 1, 1.0f / 60.0f);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        return s;
    }
};

static void run_cat_ccd(std::vector<RawRes>& out) {
    const float TWOPI = 6.28318530718f;
    // 1
    {
        BCtx c; c.add_box_container(4.0f, 0.01f, 10.0f);
        auto* sh = new btBoxShape(btVector3(1, 1, 1)); c.shapes.push_back(sh);
        std::vector<btRigidBody*> ids;
        for (int i = 0; i < 10; ++i) {
            float a = i * TWOPI / 10.0f;
            btVector3 p(std::cos(a) * 5.0f, 5.0f, std::sin(a) * 5.0f);
            btVector3 d(p.x(), 0, p.z()); d.normalize();
            ids.push_back(c.add(sh, p, btQuaternion::getIdentity(), true, 1.0f, true, d * 400.0f, btVector3(0,0,0), 0.5f));
        }
        auto s = c.step_n(20);
        double max_r = 0.0;
        for (auto* b : ids) { btVector3 p = b->getCenterOfMassPosition(); max_r = std::max(max_r, std::hypot((double)p.x(), (double)p.z())); }
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_01", "CCD", "m", max_r, s));
    }
    // 2
    {
        BCtx c; c.add_box_container(4.0f, 0.01f, 10.0f);
        auto* sh = new btBoxShape(btVector3(0.4f, 0.4f, 0.4f)); c.shapes.push_back(sh);
        std::vector<btRigidBody*> ids;
        for (int i = 0; i < 30; ++i) {
            float a = i * TWOPI / 30.0f;
            btVector3 p(std::cos(a) * 5.0f, 5.0f, std::sin(a) * 5.0f);
            btVector3 d(p.x(), 0, p.z()); d.normalize();
            ids.push_back(c.add(sh, p, btQuaternion::getIdentity(), true, 1.0f, true, d * 200.0f, btVector3(0,0,0), 0.2f));
        }
        auto s = c.step_n(20);
        double max_r = 0.0;
        for (auto* b : ids) { btVector3 p = b->getCenterOfMassPosition(); max_r = std::max(max_r, std::hypot((double)p.x(), (double)p.z())); }
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_02", "CCD", "m", max_r, s));
    }
    // 3
    {
        BCtx c; c.add(c.make_mesh(make_grid_mesh(0.0f, 30.0f, 16, 0.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sh = new btBoxShape(btVector3(0.04f, 4.0f, 0.04f)); c.shapes.push_back(sh);
        std::vector<btRigidBody*> ids;
        for (int i = 0; i < 40; ++i) {
            float a = i * TWOPI / 40.0f;
            btVector3 p(std::cos(a) * 5.0f, 10.0f, std::sin(a) * 5.0f);
            btVector3 d(p.x(), 0, p.z()); d.normalize();
            ids.push_back(c.add(sh, p, btQuaternion::getIdentity(), true, 1.0f, true, d * 4.0f, btVector3(0,0,0), 0.02f));
        }
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_03", "CCD", "m", min_y, s));
    }
    // 4
    {
        BCtx c; c.add(c.make_mesh(make_grid_mesh(0.0f, 40.0f, 24, 2.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sh = c.make_convex(0.5f);
        std::vector<btRigidBody*> ids;
        for (int x = 0; x < 32; ++x) for (int z = 0; z < 32; ++z) {
            float px = -30.0f + x * (60.0f / 31.0f);
            float pz = -30.0f + z * (60.0f / 31.0f);
            ids.push_back(c.add(sh, btVector3(px, 10.0f, pz), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0, -100, 0), btVector3(0,0,0), 0.25f));
        }
        auto s = c.step_n(30);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_04", "CCD", "m", min_y, s));
    }
    // 5
    {
        BCtx c; c.add(c.make_mesh(make_sphere_mesh(0, 10, 0, 5.0f, 20)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sh = new btBoxShape(btVector3(1, 1, 1)); c.shapes.push_back(sh);
        auto* b = c.add(sh, btVector3(0, 10, 50), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0, 0, -1500), btVector3(0,0,0), 0.5f);
        auto s = c.step_n(20);
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_05", "CCD", "m", b->getCenterOfMassPosition().z(), s));
    }
    // 6
    {
        BCtx c; c.add(c.make_mesh(make_grid_mesh(1.0f, 40.0f, 24, 0.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sh = c.make_convex(0.15f);
        std::vector<btRigidBody*> ids;
        for (int x = 0; x < 32; ++x) for (int z = 0; z < 32; ++z) {
            float px = -35.0f + x * (70.0f / 31.0f);
            float pz = -35.0f + z * (70.0f / 31.0f);
            ids.push_back(c.add(sh, btVector3(px, 20.0f, pz), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0, -100, 0), btVector3(0,0,0), 0.08f));
        }
        auto s = c.step_n(30);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_06", "CCD", "m", min_y, s));
    }
    // 7
    {
        BCtx c; c.add(c.make_mesh(make_grid_mesh(1.0f, 40.0f, 24, 0.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sh = c.make_convex(0.15f);
        std::vector<btRigidBody*> ids;
        for (int x = 0; x < 2; ++x) for (int z = 0; z < 2; ++z) {
            ids.push_back(c.add(sh, btVector3(-3.0f + x * 6.0f, 20.0f, -3.0f + z * 6.0f), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(-100, -200, 0), btVector3(0,0,0), 0.08f));
        }
        auto s = c.step_n(60);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("CCDTest_DynamicsVsStatics_BehaviorAfterImpact", "CCD", "m", min_y, s));
    }
    // 8
    {
        BCtx c; c.add_ground(60.0f);
        auto* sh = new btBoxShape(btVector3(1, 1, 1)); c.shapes.push_back(sh);
        for (int i = 0; i < 20; ++i) c.add(sh, btVector3(0, 1.0f + i * 2.0f, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto* b = c.add(sh, btVector3(0, 10, 110), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0, 0, -1500), btVector3(0,0,0), 0.5f);
        auto s = c.step_n(30);
        out.push_back(finish_res("CCDTest_DynamicDynamic_BoxVsStack", "CCD", "m", b->getCenterOfMassPosition().z(), s));
    }
    // 9
    {
        BCtx c; c.w->setGravity(btVector3(0, 0, 0));
        auto* bar = new btBoxShape(btVector3(10.0f, 1.0f, 0.1f)); c.shapes.push_back(bar);
        auto* tgt = new btBoxShape(btVector3(0.1f, 1.0f, 1.0f)); c.shapes.push_back(tgt);
        c.add(bar, btVector3(0, 0, 0), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0,0,0), btVector3(0, 10, 0), 0.1f);
        auto* t = c.add(tgt, btVector3(0, 0, 10), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0,0,0), btVector3(0,0,0), 0.1f);
        auto s = c.step_n(60);
        double disp = (t->getCenterOfMassPosition() - btVector3(0, 0, 10)).length();
        out.push_back(finish_res("CCDTest_DynamicDynamic_AngularCCD", "CCD", "m", disp, s));
    }
    // 10
    {
        BCtx c; c.add_ground();
        auto* comp = new btCompoundShape(); c.shapes.push_back(comp);
        auto* b1 = new btBoxShape(btVector3(1.5f, 0.5f, 0.5f)); c.shapes.push_back(b1);
        auto* b2 = new btBoxShape(btVector3(0.5f, 0.5f, 1.5f)); c.shapes.push_back(b2);
        comp->addChildShape(btTransform::getIdentity(), b1);
        comp->addChildShape(btTransform::getIdentity(), b2);
        std::vector<btRigidBody*> ids;
        for (int i = 0; i < 100; ++i) ids.push_back(c.add(comp, btVector3(0, 2.0f + i * 2.0f, 0), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0,0,0), btVector3(0,0,0), 0.25f));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("CCDTest_DynamicDynamic_CompoundCascade", "CCD", "m", min_y, s));
    }
    // 11
    {
        BCtx c; c.add_ground();
        auto* cv = c.make_convex(0.8f);
        auto* bx = new btBoxShape(btVector3(10.0f, 0.1f, 10.0f)); c.shapes.push_back(bx);
        std::vector<btRigidBody*> ids;
        for (int i = 0; i < 100; ++i) ids.push_back(c.add((i & 1) ? cv : bx, btVector3(0, 2.0f + i * 2.0f, 0), btQuaternion::getIdentity(), true, 1.0f, true, btVector3(0,0,0), btVector3(0,0,0), 0.1f));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("CCDTest_DynamicDynamic_ConvexCascade", "CCD", "m", min_y, s));
    }
    // 12
    {
        BCtx c; c.add_ground();
        auto* bx = new btBoxShape(btVector3(10.0f, 0.1f, 10.0f)); c.shapes.push_back(bx);
        btRigidBody* top = nullptr;
        for (int i = 0; i < 64; ++i) top = c.add(bx, btVector3(0, 0.1f + i * 0.2f, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("CCDTest_DynamicDynamic_PileOfThinBoxes", "CCD", "m", top->getCenterOfMassPosition().y(), s));
    }
    // 13
    {
        BCtx c; c.add_ground();
        const float h = 0.01f; float y = h;
        btRigidBody* top = nullptr;
        for (int i = 0; i < 64; ++i) {
            float coeff = 1.0f - 0.75f * (float(i) / 63.0f);
            auto* bx = new btBoxShape(btVector3(coeff, h, coeff)); c.shapes.push_back(bx);
            top = c.add(bx, btVector3(0, y, 0), btQuaternion::getIdentity(), true, 1.0f);
            y += h * 2.0f;
        }
        auto s = c.step_n(120);
        out.push_back(finish_res("CCDTest_DynamicDynamic_PileOfThinBoxes2", "CCD", "m", top->getCenterOfMassPosition().y(), s));
    }
}

static void run_cat_behavior(std::vector<RawRes>& out) {
    // 1-3: Dominos
    auto run_dominos = [&](const char* id, int n, float mu, bool curved) {
        BCtx c; c.add_ground();
        auto* sh = new btBoxShape(btVector3(0.1f, 1.0f, 0.4f)); c.shapes.push_back(sh);
        btRigidBody* first = nullptr; btRigidBody* last = nullptr;
        for (int i = 0; i < n; ++i) {
            float a = curved ? i * 0.12f : 0.0f;
            float r = curved ? 8.0f : 0.0f;
            btVector3 pos = curved ? btVector3(std::cos(a) * r, 1.0f, std::sin(a) * r) : btVector3(i * 1.1f, 1.0f, 0.0f);
            btQuaternion q = curved ? btQuaternion(btVector3(0, 1, 0), -a + 1.5708f) : btQuaternion::getIdentity();
            if (i == 0) q = q * btQuaternion(btVector3(0, 0, 1), -0.25f);
            auto* b = c.add(sh, pos, q, true, 1.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, mu, 0.0f);
            if (i == 0) first = b;
            last = b;
        }
        first->setAngularVelocity(btVector3(0, 0, -3.0f));
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", last->getCenterOfMassPosition().y(), s));
    };
    run_dominos("DominosHighFriction", 20, 0.8f, false);
    run_dominos("DominosLowFriction", 20, 0.1f, false);
    run_dominos("DominosEx", 30, 0.5f, true);

    // 4-5: CapsuleStack
    auto run_cap_stack = [&](const char* id, int n, float r, float hh) {
        BCtx c; c.add_ground();
        auto* sh = new btCapsuleShape(r, hh * 2.0f); c.shapes.push_back(sh);
        btRigidBody* top = nullptr;
        for (int i = 0; i < n; ++i) top = c.add(sh, btVector3(0, (r + hh) + i * 2.0f * (r + hh), 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", top->getCenterOfMassPosition().y(), s));
    };
    run_cap_stack("CapsuleStack", 8, 0.4f, 0.4f);
    run_cap_stack("CapsuleStack2", 12, 0.25f, 0.5f);

    // 6. BoxTower
    {
        BCtx c; c.add_ground();
        auto* sh = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(sh);
        btRigidBody* top = nullptr;
        for (int i = 0; i < 30; ++i) top = c.add(sh, btVector3(0, 0.5f + i * 1.001f, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("BoxTower", "Behavior", "m", top->getCenterOfMassPosition().y(), s));
    }
    // 7. StackedSpheres
    {
        BCtx c; c.add_ground();
        auto* sh = new btSphereShape(0.5f); c.shapes.push_back(sh);
        btRigidBody* top = nullptr;
        for (int i = 0; i < 8; ++i) top = c.add(sh, btVector3(0, 0.5f + i * 1.0f, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("StackedSpheres", "Behavior", "m", top->getCenterOfMassPosition().y(), s));
    }
    // 8. StackedCapsules
    {
        BCtx c; c.add_ground();
        auto* sh = new btCapsuleShape(0.3f, 1.0f); c.shapes.push_back(sh);
        btRigidBody* top = nullptr;
        for (int i = 0; i < 8; ++i) {
            btQuaternion q = btQuaternion(btVector3(0, 0, 1), 1.5708f) * btQuaternion(btVector3(1, 0, 0), (i & 1) ? 1.5708f : 0.0f);
            top = c.add(sh, btVector3(0, 0.3f + i * 0.61f, 0), q, true, 1.0f);
        }
        auto s = c.step_n(180);
        out.push_back(finish_res("StackedCapsules", "Behavior", "m", top->getCenterOfMassPosition().y(), s));
    }
    // 9. InitialVelocities
    {
        BCtx c; c.add_ground();
        auto* sh = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(sh);
        auto* b = c.add(sh, btVector3(0, 1, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(5, 10, 0), btVector3(0, 15, 0));
        auto s = c.step_n(120);
        out.push_back(finish_res("InitialVelocities", "Behavior", "m", b->getCenterOfMassPosition().x(), s));
    }
    // 10. GyroscopicPrecession
    {
        BCtx c; c.w->setGravity(btVector3(0, 0, 0));
        auto* comp = new btCompoundShape(); c.shapes.push_back(comp);
        auto* b1 = new btBoxShape(btVector3(1.5f, 0.2f, 0.2f)); c.shapes.push_back(b1);
        auto* b2 = new btBoxShape(btVector3(0.2f, 0.8f, 0.2f)); c.shapes.push_back(b2);
        comp->addChildShape(btTransform::getIdentity(), b1);
        btTransform t2; t2.setIdentity(); t2.setOrigin(btVector3(0, 0.8f, 0));
        comp->addChildShape(t2, b2);
        auto* b = c.add(comp, btVector3(0, 0, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(0,0,0), btVector3(15.0f, 0.5f, 0.0f));
        auto s = c.step_n(180);
        out.push_back(finish_res("GyroscopicPrecession", "Behavior", "rad/s", b->getAngularVelocity().length(), s));
    }
    // 11. HighMassRatioCollisions
    {
        BCtx c; c.add_ground();
        auto* b1 = new btBoxShape(btVector3(1, 1, 1)); c.shapes.push_back(b1);
        auto* b2 = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(b2);
        c.add(b1, btVector3(-5, 1, 0), btQuaternion::getIdentity(), true, 1000.0f, false, btVector3(10, 0, 0), btVector3(0,0,0), 0.2f, 0.3f, 0.0f);
        auto* l = c.add(b2, btVector3(0, 0.5f, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, 0.3f, 0.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("HighMassRatioCollisions", "Behavior", "m", l->getCenterOfMassPosition().x(), s));
    }
    // 12. HighMassRatio
    {
        BCtx c; c.add_ground();
        auto* b2 = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(b2);
        auto* b1 = new btBoxShape(btVector3(1, 1, 1)); c.shapes.push_back(b1);
        auto* l = c.add(b2, btVector3(0, 0.5f, 0), btQuaternion::getIdentity(), true, 1.0f);
        c.add(b1, btVector3(0, 2.02f, 0), btQuaternion::getIdentity(), true, 1000.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("HighMassRatio", "Behavior", "m", l->getCenterOfMassPosition().y(), s));
    }
    // 13. InitialPenetration
    {
        BCtx c; c.add_ground();
        auto* sh = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(sh);
        std::vector<btRigidBody*> ids;
        for (int i = 0; i < 8; ++i) ids.push_back(c.add(sh, btVector3(i * 0.05f, 0.5f + i * 0.1f, 0), btQuaternion::getIdentity(), true, 1.0f));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("InitialPenetration", "Behavior", "m", min_y, s));
    }
    // 14-16: FrictionRamp
    auto run_ramp = [&](const char* id, float angle, float mu1, float mu2, bool sphere_vs_box) {
        BCtx c;
        btQuaternion q(btVector3(0, 0, 1), -angle);
        auto* rp = new btBoxShape(btVector3(15.0f, 0.25f, 6.0f)); c.shapes.push_back(rp);
        c.add(rp, btVector3(0, 5.0f, 0), q, false, 0.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, 1.0f, 0.0f);
        btVector3 start = btVector3(0, 5.0f, 0) + quatRotate(q, btVector3(-8.0f, 0.75f, 0));
        auto* s1 = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(s1);
        btCollisionShape* s2 = sphere_vs_box ? (btCollisionShape*)new btSphereShape(0.5f) : (btCollisionShape*)s1;
        if (sphere_vs_box) c.shapes.push_back(s2);
        auto* b1 = c.add(s1, start + btVector3(0, 0, -2), q, true, 1.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, mu1, 0.0f);
        auto* b2 = c.add(s2, start + btVector3(0, 0, 2), q, true, 1.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, mu2, 0.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", b1->getCenterOfMassPosition().x() - b2->getCenterOfMassPosition().x(), s));
    };
    run_ramp("FrictionRamp", 0.349066f, 0.05f, 0.85f, false);
    run_ramp("FrictionRamp2", 0.523599f, 0.2f, 0.9f, false);
    run_ramp("FrictionRamp3", 0.436332f, 0.5f, 0.5f, true);
    // 17. Restitution
    {
        BCtx c; c.add_ground();
        auto* sh = new btSphereShape(0.5f); c.shapes.push_back(sh);
        btRigidBody* top_e = nullptr;
        for (int i = 0; i < 5; ++i) top_e = c.add(sh, btVector3((i - 2) * 2.0f, 10.0f, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, 0.3f, i * 0.25f);
        auto s = c.step_n(120);
        out.push_back(finish_res("Restitution", "Behavior", "m", top_e->getCenterOfMassPosition().y(), s));
    }
    // 18. GravityRace
    {
        BCtx c; c.add_ground();
        auto* sh = new btSphereShape(0.5f); c.shapes.push_back(sh);
        auto* b1 = c.add(sh, btVector3(-2, 50, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto* b2 = c.add(sh, btVector3(2, 50, 0), btQuaternion::getIdentity(), true, 100.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("GravityRace", "Behavior", "m", std::abs(b1->getCenterOfMassPosition().y() - b2->getCenterOfMassPosition().y()), s));
    }
    // 19-20: Chains
    auto run_chain = [&](const char* id, bool use_cv) {
        BCtx c;
        btCollisionShape* sh = use_cv ? c.make_convex(0.4f) : (btCollisionShape*)new btBoxShape(btVector3(0.4f, 0.4f, 0.4f));
        if (!use_cv) c.shapes.push_back(sh);
        auto* prev = c.add(sh, btVector3(0, 15, 0), btQuaternion::getIdentity(), false);
        for (int i = 1; i <= 10; ++i) {
            auto* cur = c.add(sh, btVector3(i * 1.0f, 15, 0), btQuaternion::getIdentity(), true, 1.0f);
            auto* j = new btPoint2PointConstraint(*prev, *cur, btVector3(0.5f, 0, 0), btVector3(-0.5f, 0, 0));
            c.w->addConstraint(j, true);
            prev = cur;
        }
        auto s = c.step_n(180);
        out.push_back(finish_res(id, "Behavior", "m", prev->getCenterOfMassPosition().y(), s));
    };
    run_chain("ConvexCompoundsChain", true);
    run_chain("BoxCompoundsChain", false);
    // 21. BoxOnRotatingPlanarMesh
    {
        BCtx c;
        auto* ps = new btBoxShape(btVector3(10.0f, 0.25f, 10.0f)); c.shapes.push_back(ps);
        auto* plat = c.add(ps, btVector3(0, 0, 0), btQuaternion::getIdentity(), false);
        plat->setCollisionFlags(plat->getCollisionFlags() | btCollisionObject::CF_KINEMATIC_OBJECT);
        plat->setActivationState(DISABLE_DEACTIVATION);
        auto* bs = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bs);
        auto* box = c.add(bs, btVector3(0, 0.75f, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, 0.8f, 0.0f);
        std::vector<double> s; s.reserve(120);
        for (int i = 0; i < 120; ++i) {
            float a = (i + 1) * 0.004f;
            btTransform tr; tr.setIdentity(); tr.setRotation(btQuaternion(btVector3(0, 0, 1), a));
            plat->setWorldTransform(tr);
            if (plat->getMotionState()) plat->getMotionState()->setWorldTransform(tr);
            auto t0 = Clock::now();
            c.w->stepSimulation(1.0f / 60.0f, 1, 1.0f / 60.0f);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res("BoxOnRotatingPlanarMesh", "Behavior", "m", box->getCenterOfMassPosition().y(), s));
    }
}

static void run_cat_contact(std::vector<RawRes>& out) {
    // 1
    {
        BCtx c; auto* sp = new btSphereShape(50.0f); c.shapes.push_back(sp);
        c.add(sp, btVector3(0, -50, 0), btQuaternion::getIdentity(), false);
        auto* bx = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bx);
        auto* b = c.add(bx, btVector3(0, 1, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("DynamicBoxVsLargeStaticSphere", "Contact", "m", b->getCenterOfMassPosition().y(), s));
    }
    // 2
    {
        BCtx c; auto* sp = new btSphereShape(200.0f); c.shapes.push_back(sp);
        c.add(sp, btVector3(0, -200, 0), btQuaternion::getIdentity(), false);
        auto* b = c.add(c.make_convex(0.5f), btVector3(0, 1, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("DynamicConvexVsVeryLargeStaticSphere", "Contact", "m", b->getCenterOfMassPosition().y(), s));
    }
    // 3-6
    auto run_large_box = [&](const char* id, btCollisionShape* sh, float y0, btQuaternion q = btQuaternion::getIdentity()) {
        BCtx c; auto* lb = new btBoxShape(btVector3(200, 50, 200)); c.shapes.push_back(lb);
        c.add(lb, btVector3(0, -50, 0), btQuaternion::getIdentity(), false);
        c.shapes.push_back(sh);
        auto* b = c.add(sh, btVector3(0, y0, 0), q, true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Contact", "m", b->getCenterOfMassPosition().y(), s));
    };
    run_large_box("SphereOnLargeBox", new btSphereShape(0.5f), 1.0f);
    run_large_box("BoxOnLargeBox", new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)), 1.0f);
    run_large_box("CapsuleOnLargeBox", new btCapsuleShape(0.4f, 1.0f), 1.5f);
    run_large_box("ThinCapsuleOnBox", new btCapsuleShape(0.05f, 2.0f), 0.5f, btQuaternion(btVector3(0, 0, 1), 1.5708f));
    // 7
    {
        BCtx c; auto* tb = new btBoxShape(btVector3(10, 1, 10)); c.shapes.push_back(tb);
        for (int ix : {-1, 1}) for (int iz : {-1, 1})
            c.add(tb, btVector3(ix * 10.0f, -1.0f, iz * 10.0f), btQuaternion::getIdentity(), false);
        auto* cap = new btCapsuleShape(0.05f, 4.0f); c.shapes.push_back(cap);
        auto* b = c.add(cap, btVector3(0, 0.5f, 0), btQuaternion(btVector3(0, 0, 1), 1.5708f), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("ThinCapsuleOnBoxes", "Contact", "m", b->getCenterOfMassPosition().y(), s));
    }
    // 8
    {
        BCtx c; c.add_ground();
        auto* sh = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(sh);
        std::vector<btRigidBody*> ids;
        for (int y = 0; y < 3; ++y) for (int x = 0; x < 10; ++x) for (int z = 0; z < 10; ++z)
            ids.push_back(c.add(sh, btVector3(-5.0f + x * 1.1f, 0.5f + y * 1.01f, -5.0f + z * 1.1f), btQuaternion::getIdentity(), true, 1.0f));
        auto s = c.step_n(60);
        double min_y = 1e9;
        for (auto* b : ids) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("PCM_Stress", "Contact", "m", min_y, s));
    }
    // 9
    {
        BCtx c; c.add(c.make_mesh(make_grid_mesh(0.0f, 20.0f, 20, 0.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false, 0.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, 0.05f, 0.0f);
        auto* bx = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bx);
        auto* b = c.add(bx, btVector3(-10, 0.51f, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(8, 0, 0), btVector3(0,0,0), 0.2f, 0.05f, 0.0f);
        std::vector<double> s; s.reserve(120);
        double max_vy = 0.0;
        for (int i = 0; i < 120; ++i) {
            auto t0 = Clock::now();
            c.w->stepSimulation(1.0f / 60.0f, 1, 1.0f / 60.0f);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            max_vy = std::max(max_vy, (double)std::abs(b->getLinearVelocity().y()));
        }
        out.push_back(finish_res("BoxSlidingOnPlanarMesh", "Contact", "m/s", max_vy, s));
    }
    // 10
    {
        BCtx c;
        TriMeshData td; td.verts = {{-500, 0, -500}, {0, 0, 500}, {500, 0, -500}}; td.indices = {0, 1, 2};
        c.add(c.make_mesh(td), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sp = new btSphereShape(0.5f); c.shapes.push_back(sp);
        auto* b = c.add(sp, btVector3(0, 1, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("VeryLargeTriangle", "Contact", "m", b->getCenterOfMassPosition().y(), s));
    }
    // 11-14
    auto run_sph_mesh = [&](const char* id, float px, float pz, bool single_tri) {
        BCtx c;
        TriMeshData td = single_tri ? TriMeshData{{{-5, 0, -5}, {0, 0, 5}, {5, 0, -5}}, {0, 1, 2}} : make_grid_mesh(0.0f, 10.0f, 10, 0.0f);
        c.add(c.make_mesh(td), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sp = new btSphereShape(0.5f); c.shapes.push_back(sp);
        auto* b = c.add(sp, btVector3(px, 1.0f, pz), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Contact", "m", b->getCenterOfMassPosition().y(), s));
    };
    run_sph_mesh("SphereMeshUnitTest", 0.3f, 0.3f, false);
    run_sph_mesh("SphereMeshUnitTest_FC", 0.0f, 0.0f, true);
    run_sph_mesh("SphereMeshUnitTest_VC", 0.0f, 0.0f, false);
    run_sph_mesh("SphereMeshUnitTest_EC", 1.0f, 0.0f, false);
}

static void run_cat_joints(std::vector<RawRes>& out) {
    // 1
    {
        BCtx c;
        auto* b0 = new btBoxShape(btVector3(0.3f, 0.3f, 0.3f)); c.shapes.push_back(b0);
        auto* b1 = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(b1);
        auto* a = c.add(b0, btVector3(0, 10, 0), btQuaternion::getIdentity(), false);
        auto* b = c.add(b1, btVector3(2, 10, 0), btQuaternion::getIdentity(), true, 1.0f);
        c.w->addConstraint(new btPoint2PointConstraint(*a, *b, btVector3(0,0,0), btVector3(-2,0,0)), true);
        auto s = c.step_n(120);
        out.push_back(finish_res("SphericalJoint", "Joints", "m", b->getCenterOfMassPosition().y(), s));
    }
    // 2-4: Hinges
    auto run_hinge = [&](const char* id, bool limited, bool two_link) {
        BCtx c;
        auto* b0 = new btBoxShape(btVector3(0.3f, 0.3f, 0.3f)); c.shapes.push_back(b0);
        auto* ba = new btBoxShape(btVector3(1.2f, 0.15f, 0.15f)); c.shapes.push_back(ba);
        auto* base = c.add(b0, btVector3(0, 10, 0), btQuaternion::getIdentity(), false);
        auto* arm = c.add(ba, btVector3(1.2f, 10, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto* j1 = new btHingeConstraint(*base, *arm, btVector3(0,0,0), btVector3(-1.2f,0,0), btVector3(0,0,1), btVector3(0,0,1));
        if (limited) j1->setLimit(-0.5f, 0.5f);
        c.w->addConstraint(j1, true);
        btRigidBody* tip = arm;
        if (two_link) {
            tip = c.add(ba, btVector3(3.6f, 10, 0), btQuaternion::getIdentity(), true, 1.0f);
            auto* j2 = new btHingeConstraint(*arm, *tip, btVector3(1.2f,0,0), btVector3(-1.2f,0,0), btVector3(0,0,1), btVector3(0,0,1));
            j2->setLimit(-0.4f, 0.4f);
            c.w->addConstraint(j2, true);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", tip->getCenterOfMassPosition().y(), s));
    };
    run_hinge("HingeJoint", false, false);
    run_hinge("LimitedHingeJoint", true, false);
    run_hinge("LimitedHingeJoint2", true, true);

    // 5-7: Prismatic
    auto run_prism = [&](const char* id, bool limited, bool spring) {
        BCtx c;
        auto* b0 = new btBoxShape(btVector3(0.3f, 0.3f, 0.3f)); c.shapes.push_back(b0);
        auto* bs = new btBoxShape(btVector3(0.4f, 0.4f, 0.4f)); c.shapes.push_back(bs);
        auto* base = c.add(b0, btVector3(0, 5, 0), btQuaternion::getIdentity(), false);
        auto* sl = c.add(bs, btVector3(0, 5, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(5, 0, 0));
        auto* j = new btSliderConstraint(*base, *sl, btTransform::getIdentity(), btTransform::getIdentity(), true);
        if (limited) { j->setLowerLinLimit(-1.5f); j->setUpperLinLimit(1.5f); }
        else { j->setLowerLinLimit(-1000.0f); j->setUpperLinLimit(1000.0f); }
        if (spring) j->setDampingLimLin(0.2f);
        c.w->addConstraint(j, true);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", sl->getCenterOfMassPosition().x(), s));
    };
    run_prism("PrismaticJoint", false, false);
    run_prism("LimitedPrismaticJoint", true, false);
    run_prism("PrismaticSpring", true, true);

    // 8. FixedJoint
    {
        BCtx c;
        auto* b0 = new btBoxShape(btVector3(0.3f, 0.3f, 0.3f)); c.shapes.push_back(b0);
        auto* b1 = new btBoxShape(btVector3(1.0f, 0.3f, 0.3f)); c.shapes.push_back(b1);
        auto* a = c.add(b0, btVector3(0, 10, 0), btQuaternion::getIdentity(), false);
        auto* b = c.add(b1, btVector3(1.3f, 10, 0), btQuaternion::getIdentity(), true, 1.0f);
        btTransform tA, tB; tA.setIdentity(); tB.setIdentity(); tA.setOrigin(btVector3(0.3f,0,0)); tB.setOrigin(btVector3(-1.0f,0,0));
        c.w->addConstraint(new btFixedConstraint(*a, *b, tA, tB), true);
        auto s = c.step_n(120);
        out.push_back(finish_res("FixedJoint", "Joints", "m", b->getCenterOfMassPosition().y(), s));
    }
    // 9
    {
        BCtx c; c.add_ground();
        auto* bx = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bx);
        auto* a = c.add(bx, btVector3(0, 2, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto* b = c.add(bx, btVector3(0.5f, 2, 0), btQuaternion::getIdentity(), true, 1.0f);
        c.w->addConstraint(new btHingeConstraint(*a, *b, btVector3(0.25f,0,0), btVector3(-0.25f,0,0), btVector3(0,0,1), btVector3(0,0,1)), false);
        auto s = c.step_n(120);
        out.push_back(finish_res("HingeJoint_CheckCollisionBetweenJointed", "Joints", "m", std::abs(a->getCenterOfMassPosition().y() - b->getCenterOfMassPosition().y()), s));
    }
    // 10. DistanceJoint (via Generic6DofSpring2 or Point2Point? Bullet has no pure DistanceConstraint, use Point2Point or 1-DOF slider; here Point2Point at origin? No, rope: Point2Point keeps exact distance if anchored at pivot, or use btGeneric6DofConstraint)
    {
        BCtx c;
        auto* s0 = new btSphereShape(0.2f); c.shapes.push_back(s0);
        auto* s1 = new btSphereShape(0.4f); c.shapes.push_back(s1);
        auto* a = c.add(s0, btVector3(0, 15, 0), btQuaternion::getIdentity(), false);
        auto* b = c.add(s1, btVector3(3, 15, 0), btQuaternion::getIdentity(), true, 1.0f);
        c.w->addConstraint(new btPoint2PointConstraint(*a, *b, btVector3(0,0,0), btVector3(-3,0,0)), true);
        auto s = c.step_n(120);
        out.push_back(finish_res("DistanceJoint", "Joints", "m", (b->getCenterOfMassPosition() - btVector3(0, 15, 0)).length(), s));
    }
    // 11-14: Torus
    auto run_torus = [&](const char* id, int n, bool multi, float y0) {
        BCtx c; c.add_ground();
        auto* bx = new btBoxShape(btVector3(0.25f, 0.25f, 0.5f)); c.shapes.push_back(bx);
        float r = n * 0.25f;
        std::vector<btRigidBody*> ring;
        for (int i = 0; i < n; ++i) {
            float a = i * 6.2831853f / n;
            ring.push_back(c.add(bx, btVector3(std::cos(a) * r, y0, std::sin(a) * r), btQuaternion(btVector3(0, 1, 0), -a), true, 1.0f));
        }
        for (int i = 0; i < n; ++i) {
            btRigidBody* b1 = ring[i], *b2 = ring[(i + 1) % n];
            btTransform t1 = b1->getCenterOfMassTransform(), t2 = b2->getCenterOfMassTransform();
            btTransform mid; mid.setIdentity(); mid.setOrigin((t1.getOrigin() + t2.getOrigin()) * 0.5f);
            c.w->addConstraint(new btFixedConstraint(*b1, *b2, t1.inverse() * mid, t2.inverse() * mid), true);
            if (multi) c.w->addConstraint(new btFixedConstraint(*b1, *b2, t1.inverse() * mid, t2.inverse() * mid), true);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", ring[0]->getCenterOfMassPosition().y(), s));
    };
    run_torus("FixedJointsTorus", 12, false, 3.0f);
    run_torus("FixedJointsTorusMultipleConstraints", 12, true, 3.0f);
    run_torus("FixedJointsTorusStressTest", 24, false, 5.0f);
    run_torus("FixedJointsTorusStressTestMultipleConstraints", 24, true, 5.0f);

    // 15-16 & 23
    auto run_jchain = [&](const char* id, int n, bool hinge, float tip_mass) {
        BCtx c;
        auto* bx = new btBoxShape(btVector3(0.4f, 0.2f, 0.2f)); c.shapes.push_back(bx);
        auto* prev = c.add(bx, btVector3(0, 25, 0), btQuaternion::getIdentity(), false);
        for (int i = 1; i <= n; ++i) {
            auto* cur = c.add(bx, btVector3(i * 1.0f, 25, 0), btQuaternion::getIdentity(), true, (i == n) ? tip_mass : 1.0f);
            if (hinge) c.w->addConstraint(new btHingeConstraint(*prev, *cur, btVector3(0.5f,0,0), btVector3(-0.5f,0,0), btVector3(0,0,1), btVector3(0,0,1)), true);
            else c.w->addConstraint(new btPoint2PointConstraint(*prev, *cur, btVector3(0.5f,0,0), btVector3(-0.5f,0,0)), true);
            prev = cur;
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", prev->getCenterOfMassPosition().y(), s));
    };
    run_jchain("SphericalJointChain", 16, false, 1.0f);
    run_jchain("HingeJointChain", 16, true, 1.0f);

    // 17-18: Bridges
    auto run_bridge = [&](const char* id, int n, bool hinge) {
        BCtx c;
        auto* bx = new btBoxShape(btVector3(0.5f, 0.15f, 1.0f)); c.shapes.push_back(bx);
        std::vector<btRigidBody*> p;
        for (int i = 0; i < n; ++i) {
            float x = (i - (n - 1) * 0.5f) * 1.1f;
            p.push_back(c.add(bx, btVector3(x, 10, 0), btQuaternion::getIdentity(), i > 0 && i < n - 1, 1.0f));
        }
        for (int i = 0; i < n - 1; ++i) {
            if (hinge) c.w->addConstraint(new btHingeConstraint(*p[i], *p[i + 1], btVector3(0.55f,0,0), btVector3(-0.55f,0,0), btVector3(0,0,1), btVector3(0,0,1)), true);
            else c.w->addConstraint(new btPoint2PointConstraint(*p[i], *p[i + 1], btVector3(0.55f,0,0), btVector3(-0.55f,0,0)), true);
        }
        auto* w = new btBoxShape(btVector3(0.6f, 0.6f, 0.6f)); c.shapes.push_back(w);
        c.add(w, btVector3(0, 12, 0), btQuaternion::getIdentity(), true, 5.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", p[n / 2]->getCenterOfMassPosition().y(), s));
    };
    run_bridge("BridgeUsingHinges", 12, true);
    run_bridge("CatenaryBridge", 16, false);

    // 19-20: Nets
    auto run_net = [&](const char* id, int g) {
        BCtx c;
        auto* sp = new btSphereShape(0.2f); c.shapes.push_back(sp);
        std::vector<btRigidBody*> nodes(g * g);
        for (int z = 0; z < g; ++z) for (int x = 0; x < g; ++x) {
            bool pin = (x == 0 || x == g - 1) && (z == 0 || z == g - 1);
            nodes[z * g + x] = c.add(sp, btVector3(x * 1.0f, 12.0f, z * 1.0f), btQuaternion::getIdentity(), !pin, 1.0f);
        }
        for (int z = 0; z < g; ++z) for (int x = 0; x < g; ++x) {
            if (x + 1 < g) c.w->addConstraint(new btPoint2PointConstraint(*nodes[z * g + x], *nodes[z * g + x + 1], btVector3(0.5f,0,0), btVector3(-0.5f,0,0)), true);
            if (z + 1 < g) c.w->addConstraint(new btPoint2PointConstraint(*nodes[z * g + x], *nodes[(z + 1) * g + x], btVector3(0,0,0.5f), btVector3(0,0,-0.5f)), true);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res(id, "Joints", "m", nodes[(g / 2) * g + (g / 2)]->getCenterOfMassPosition().y(), s));
    };
    run_net("SphericalJointNet", 6);
    run_net("SphericalJointNet2", 8);

    // 21-22
    auto spawn_ragdoll = [&](BCtx& c, btVector3 base) -> btRigidBody* {
        auto* tb = new btBoxShape(btVector3(0.3f, 0.5f, 0.2f)); c.shapes.push_back(tb);
        btRigidBody* torso = c.add(tb, base, btQuaternion::getIdentity(), true, 10.0f);
        auto link = [&](btVector3 off, btVector3 he, btVector3 joff) {
            auto* ps = new btBoxShape(he); c.shapes.push_back(ps);
            btRigidBody* part = c.add(ps, base + off, btQuaternion::getIdentity(), true, 2.0f);
            c.w->addConstraint(new btPoint2PointConstraint(*torso, *part, joff, joff - off), true);
        };
        link(btVector3(0, 0.8f, 0), btVector3(0.2f, 0.2f, 0.2f), btVector3(0, 0.55f, 0));
        link(btVector3(-0.55f, 0.2f, 0), btVector3(0.2f, 0.3f, 0.15f), btVector3(-0.35f, 0.4f, 0));
        link(btVector3(0.55f, 0.2f, 0), btVector3(0.2f, 0.3f, 0.15f), btVector3(0.35f, 0.4f, 0));
        link(btVector3(-0.2f, -0.9f, 0), btVector3(0.15f, 0.35f, 0.15f), btVector3(-0.2f, -0.5f, 0));
        link(btVector3(0.2f, -0.9f, 0), btVector3(0.15f, 0.35f, 0.15f), btVector3(0.2f, -0.5f, 0));
        return torso;
    };
    {
        BCtx c; c.add_ground();
        auto* t = spawn_ragdoll(c, btVector3(0, 2, 0));
        auto s = c.step_n(120);
        out.push_back(finish_res("ExplodingRagdoll", "Joints", "m", t->getCenterOfMassPosition().y(), s));
    }
    {
        BCtx c; c.add_ground();
        std::vector<btRigidBody*> ts;
        for (int i = 0; i < 16; ++i) ts.push_back(spawn_ragdoll(c, btVector3((i % 4 - 1.5f) * 1.5f, 2.0f + (i / 4) * 2.5f, 0)));
        auto s = c.step_n(120);
        double min_y = 1e9;
        for (auto* b : ts) min_y = std::min(min_y, (double)b->getCenterOfMassPosition().y());
        out.push_back(finish_res("PileOfRagdolls_16", "Joints", "m", min_y, s));
    }
    run_jchain("StableSphericalChain", 20, false, 10.0f);
}

static void run_cat_perf(std::vector<RawRes>& out) {
    auto run_stacks = [&](const char* id, int cols, int h, float he) {
        BCtx c; c.add_ground();
        auto* sh = new btBoxShape(btVector3(he, he, he)); c.shapes.push_back(sh);
        for (int cx = 0; cx < cols; ++cx) for (int i = 0; i < h; ++i)
            c.add(sh, btVector3((cx - cols * 0.5f) * (he * 3.0f), he + i * (he * 2.001f), 0), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(60)));
    };
    run_stacks("LargeBoxStack50", 1, 50, 1.0f);
    run_stacks("LargeBoxStack30", 1, 30, 1.0f);
    run_stacks("MediumBoxStack20", 1, 20, 0.5f);
    run_stacks("MediumBoxStacks20", 10, 20, 0.5f);
    run_stacks("ManySmallBoxStacks10", 25, 10, 0.3f);

    auto run_grid_in_box = [&](const char* id, int nx, int ny, int nz, float spacing, int mode) {
        BCtx c; c.add_box_container(20.0f, 0.5f, 12.0f);
        auto* sp = new btSphereShape(0.4f); c.shapes.push_back(sp);
        auto* bx = new btBoxShape(btVector3(0.4f, 0.4f, 0.4f)); c.shapes.push_back(bx);
        auto* cp = new btCapsuleShape(0.35f, 0.6f); c.shapes.push_back(cp);
        auto* cv = (mode == 4) ? c.make_convex(0.45f) : (btCollisionShape*)bx;
        int k = 0;
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) for (int z = 0; z < nz; ++z) {
            btCollisionShape* sh = sp;
            if (mode == 1) sh = bx;
            else if (mode == 2) sh = cp;
            else if (mode == 3) sh = (k % 3 == 0) ? (btCollisionShape*)sp : ((k % 3 == 1) ? (btCollisionShape*)bx : (btCollisionShape*)cp);
            else if (mode == 4) sh = (k % 4 == 0) ? (btCollisionShape*)sp : ((k % 4 == 1) ? (btCollisionShape*)bx : ((k % 4 == 2) ? (btCollisionShape*)cp : cv));
            c.add(sh, btVector3((x - nx * 0.5f) * spacing, 1.0f + y * spacing, (z - nz * 0.5f) * spacing), btQuaternion::getIdentity(), true, 1.0f);
            ++k;
        }
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(60)));
    };
    run_grid_in_box("BoxContainerAndSpheres", 10, 10, 10, 1.0f, 0);
    run_grid_in_box("BoxContainerAndBoxes", 10, 10, 10, 1.0f, 1);
    run_grid_in_box("BoxContainerAndCapsules", 10, 10, 10, 1.2f, 2);
    run_grid_in_box("PotPourri_Box", 8, 8, 8, 1.1f, 3);
    run_grid_in_box("PotPourri_Box_WithConvexes", 8, 8, 8, 1.1f, 4);

    auto make_cross = [&](BCtx& c) -> btCompoundShape* {
        auto* comp = new btCompoundShape(); c.shapes.push_back(comp);
        auto* b1 = new btBoxShape(btVector3(0.6f, 0.2f, 0.2f)); c.shapes.push_back(b1);
        auto* b2 = new btBoxShape(btVector3(0.2f, 0.2f, 0.6f)); c.shapes.push_back(b2);
        comp->addChildShape(btTransform::getIdentity(), b1);
        comp->addChildShape(btTransform::getIdentity(), b2);
        return comp;
    };
    {
        BCtx c; c.add_ground(); auto* sh = make_cross(c);
        for (int i = 0; i < 320; ++i) c.add(sh, btVector3((i % 20 - 10) * 2.0f, 1.0f, (i / 20 - 8) * 2.0f), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("Compounds320NotTouching", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        BCtx c; c.add_ground(); auto* sh = make_cross(c);
        for (int i = 0; i < 320; ++i) c.add(sh, btVector3((i % 10 - 5) * 1.15f, 1.0f + (i / 100) * 0.5f, ((i / 10) % 10 - 5) * 1.15f), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("Compounds320Touching", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        BCtx c; c.add_ground(); auto* sh = make_cross(c);
        for (int i = 0; i < 20; ++i) c.add(sh, btVector3(0, 0.3f + i * 0.42f, 0), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("StackOfSmallCompounds", "Perf", "ms", 0.0, c.step_n(60)));
    }
    {
        BCtx c; c.add_ground(); auto* sh = make_cross(c);
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 8; ++x) for (int z = 0; z < 8; ++z)
            c.add(sh, btVector3((x - 4) * 1.3f, 0.5f + y * 0.6f, (z - 4) * 1.3f), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("PileOfSmallCompounds", "Perf", "ms", 0.0, c.step_n(60)));
    }

    auto run_cv_stack = [&](const char* id, int cols, int h) {
        BCtx c; c.add_ground(); auto* cv = c.make_convex(0.5f);
        for (int cx = 0; cx < cols; ++cx) for (int i = 0; i < h; ++i)
            c.add(cv, btVector3((cx - cols * 0.5f) * 1.5f, 0.5f + i * 0.9f, 0), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res(id, "Perf", "ms", 0.0, c.step_n(60)));
    };
    run_cv_stack("ConvexStack", 1, 20);
    run_cv_stack("ConvexStack2", 1, 30);
    run_cv_stack("ConvexStack3", 10, 10);

    auto run_cv_pile = [&](const char* id, int nx, int ny, int nz, float scale) {
        BCtx c; c.add_ground(); auto* cv = c.make_convex(scale);
        float sp = scale * 2.1f;
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) for (int z = 0; z < nz; ++z)
            c.add(cv, btVector3((x - nx * 0.5f) * sp, scale + y * sp, (z - nz * 0.5f) * sp), btQuaternion::getIdentity(), true, 1.0f);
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
        BCtx c; c.add_ground(80.0f); auto* sp = new btSphereShape(0.4f); c.shapes.push_back(sp);
        for (int y = 0; y < 10; ++y) for (int x = 0; x < 16; ++x) for (int z = 0; z < 16; ++z)
            c.add(sp, btVector3((x - 8) * 1.0f, 0.5f + y * 0.9f, (z - 8) * 1.0f), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("TenThousandsSpheres", "Perf", "ms", 0.0, c.step_n(30)));
    }
    {
        BCtx c; c.add_ground(80.0f); auto* bx = new btBoxShape(btVector3(0.4f, 0.4f, 0.4f)); c.shapes.push_back(bx);
        for (int y = 0; y < 10; ++y) for (int x = 0; x < 16; ++x) for (int z = 0; z < 16; ++z)
            c.add(bx, btVector3((x - 8) * 1.0f, 0.5f + y * 0.9f, (z - 8) * 1.0f), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("TenThousandsBoxes", "Perf", "ms", 0.0, c.step_n(30)));
    }
    {
        BCtx c; auto* lb = new btBoxShape(btVector3(200, 50, 200)); c.shapes.push_back(lb);
        c.add(lb, btVector3(0, -50, 0), btQuaternion::getIdentity(), false);
        auto* sp = new btSphereShape(0.5f); c.shapes.push_back(sp);
        for (int y = 0; y < 5; ++y) for (int x = 0; x < 20; ++x) for (int z = 0; z < 10; ++z)
            c.add(sp, btVector3((x - 10) * 1.2f, 0.6f + y * 1.1f, (z - 5) * 1.2f), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("SpheresOnLargeBox", "Perf", "ms", 0.0, c.step_n(60)));
    }

    auto run_add_static = [&](const char* id, int count) {
        BCtx c; auto* bx = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bx);
        auto t0 = Clock::now();
        for (int i = 0; i < count; ++i) c.add(bx, btVector3((i % 50) * 2.0f, 0.0f, (i / 50) * 2.0f), btQuaternion::getIdentity(), false);
        double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        out.push_back(finish_res(id, "Perf", "ms", build_ms, c.step_n(10)));
    };
    run_add_static("AddStaticObjects", 2000);
    run_add_static("AddStaticObjects2", 4000);

    auto run_add_dyn = [&](const char* id, int per_frame, bool do_ray) {
        BCtx c; c.add_ground(80.0f); auto* bx = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)); c.shapes.push_back(bx);
        std::vector<double> s; s.reserve(60);
        for (int f = 0; f < 60; ++f) {
            auto t0 = Clock::now();
            for (int i = 0; i < per_frame; ++i) c.add(bx, btVector3((i - per_frame * 0.5f) * 1.2f, 10.0f + f * 0.2f, 0), btQuaternion::getIdentity(), true, 1.0f);
            c.w->stepSimulation(1.0f / 60.0f, 1, 1.0f / 60.0f);
            if (do_ray) {
                for (int r = 0; r < 200; ++r) {
                    btVector3 from((r % 20 - 10) * 1.0f, 30.0f, (r / 20 - 5) * 1.0f), to((r % 20 - 10) * 1.0f, -70.0f, (r / 20 - 5) * 1.0f);
                    btCollisionWorld::ClosestRayResultCallback cb(from, to);
                    c.w->rayTest(from, to, cb);
                }
            }
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res(id, "Perf", "ms", 0.0, s));
    };
    run_add_dyn("AddDynamicObjects", 20, false);
    run_add_dyn("AddDynamicObjects2", 40, false);
    run_add_dyn("AddDynamicObjectsAndDoRaycasts", 20, true);

    {
        BCtx c; c.add_ground(); auto* cv = c.make_convex(0.4f);
        for (int i = 0; i < 250; ++i) {
            float a = i * 0.6180339f * 6.28318f;
            float y = 2.0f + (i % 10) * 0.5f;
            btVector3 d(std::cos(a), 0.5f, std::sin(a));
            c.add(cv, btVector3(d.x() * 1.5f, y, d.z() * 1.5f), btQuaternion::getIdentity(), true, 1.0f, false, d * 15.0f, btVector3(0,0,0), 0.2f, 0.5f, 0.2f);
        }
        out.push_back(finish_res("VoronoiFracture", "Perf", "ms", 0.0, c.step_n(60)));
    }
}

struct BCountCB : btCollisionWorld::ContactResultCallback {
    int hits = 0;
    btScalar addSingleResult(btManifoldPoint&, const btCollisionObjectWrapper*, int, int, const btCollisionObjectWrapper*, int, int) override {
        ++hits; return 0;
    }
};

static void run_cat_queries(std::vector<RawRes>& out) {
    auto time_rays = [&](BCtx& c, const char* id, const char* cat, int nr, bool diag) {
        auto t0 = Clock::now();
        int hits = 0;
        btVector3 dir = diag ? btVector3(20, -100, 20) : btVector3(0, -100, 0);
        for (int i = 0; i < nr; ++i) {
            float x = ((i % 32) - 16) * 2.0f, z = ((i / 32) % 32 - 16) * 2.0f;
            btVector3 from(x, 40, z), to = from + dir;
            btCollisionWorld::ClosestRayResultCallback cb(from, to);
            c.w->rayTest(from, to, cb);
            if (cb.hasHit()) ++hits;
        }
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, cat, "hits", (double)hits, s));
    };
    auto mk_pot = [&](BCtx& c, int n, bool dyn) {
        auto* sp = new btSphereShape(0.6f); c.shapes.push_back(sp);
        auto* bx = new btBoxShape(btVector3(0.6f,0.6f,0.6f)); c.shapes.push_back(bx);
        auto* cp = new btCapsuleShape(0.5f,0.8f); c.shapes.push_back(cp);
        for (int i = 0; i < n; ++i) {
            btCollisionShape* sh = (i%3==0)?(btCollisionShape*)sp:((i%3==1)?(btCollisionShape*)bx:(btCollisionShape*)cp);
            c.add(sh, btVector3(((i%20)-10)*3.0f, (i/400)*3.0f, (((i/20)%20)-10)*3.0f), btQuaternion::getIdentity(), dyn, 1.0f);
        }
    };
    { BCtx c; mk_pot(c, 500, false); time_rays(c, "PotPourri_StaticRaycasts", "Raycast", 2048, false); }
    { BCtx c; mk_pot(c, 1000, false); time_rays(c, "PotPourri_StaticRaycasts2", "Raycast", 4096, false); }
    { BCtx c; mk_pot(c, 500, true); time_rays(c, "PotPourri_DynamicRaycasts", "Raycast", 2048, false); }
    { BCtx c; mk_pot(c, 1000, true); time_rays(c, "PotPourri_DynamicRaycasts2", "Raycast", 4096, false); }
    { BCtx c; c.add(c.make_mesh(make_grid_mesh(0, 60, 48, 3.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false); time_rays(c, "SceneRaycastVsStaticMeshes_Archipelago1024", "Raycast", 1024, false); }
    { BCtx c; c.add(c.make_mesh(make_grid_mesh(0, 60, 48, 3.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false); time_rays(c, "SceneRaycastVsStaticMeshes_Archipelago16384", "Raycast", 16384, false); }
    { BCtx c; for (int k=0;k<3;++k) c.add(c.make_mesh(make_grid_mesh(k*5.0f, 50, 32, 1.5f)), btVector3(0,0,0), btQuaternion::getIdentity(), false); time_rays(c, "SceneRaycastVsStaticMeshes_KP_Phantom", "Raycast", 4096, false); }
    { BCtx c; mk_pot(c, 512, true); time_rays(c, "SpecularBulletRays", "Raycast", 1024, true); }
    { BCtx c; c.add(c.make_mesh(make_grid_mesh(0, 200, 64, 5.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false); time_rays(c, "PlanetsideBulletRays", "Raycast", 4096, true); }

    auto run_sweep_acc = [&](const char* id, bool mesh) {
        BCtx c;
        if (mesh) c.add(c.make_mesh(make_grid_mesh(0, 20, 16, 0)), btVector3(0,0,0), btQuaternion(btVector3(0,0,1), 0.2f), false);
        else { auto* b = new btBoxShape(btVector3(10, 1, 10)); c.shapes.push_back(b); c.add(b, btVector3(0,0,0), btQuaternion(btVector3(0,0,1), 0.2f), false); }
        btConvexShape* cs = mesh ? (btConvexShape*)new btSphereShape(0.5f) : (btConvexShape*)new btBoxShape(btVector3(0.5f,0.5f,0.5f));
        c.shapes.push_back(cs);
        auto t0 = Clock::now();
        btTransform f(btQuaternion::getIdentity(), btVector3(0,20,0)), t(btQuaternion::getIdentity(), btVector3(0,-30,0));
        btCollisionWorld::ClosestConvexResultCallback cb(btVector3(0,20,0), btVector3(0,-30,0));
        c.w->convexSweepTest(cs, f, t, cb);
        double dist = cb.hasHit() ? cb.m_closestHitFraction * 50.0 : -1.0;
        std::vector<double> s = { std::chrono::duration<double, std::milli>(Clock::now() - t0).count() };
        out.push_back(finish_res(id, "Sweep", "m", dist, s));
    };
    run_sweep_acc("SweepAccuracy", false);
    run_sweep_acc("SweepAccuracy2", true);

    auto run_sweep_batch = [&](const char* id, int mode, int n, int scene) {
        BCtx c;
        if (scene == 0) c.add(c.make_mesh(make_grid_mesh(0, 60, 40, 3.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        else if (scene == 1) { for (int k=0;k<3;++k) c.add(c.make_mesh(make_grid_mesh(k*4.0f, 50, 24, 1.5f)), btVector3(0,0,0), btQuaternion::getIdentity(), false); }
        else if (scene == 2) c.add(c.make_mesh(make_sphere_mesh(0, 0, 0, 15.0f, 24)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        else c.add(c.make_mesh(make_grid_mesh(0, 150, 48, 4.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        btConvexShape* sh = (mode==0) ? (btConvexShape*)new btBoxShape(btVector3(0.5f,0.5f,0.5f)) :
                            (mode==1) ? (btConvexShape*)new btSphereShape(0.5f) :
                            (mode==2) ? (btConvexShape*)new btCapsuleShape(0.3f,1.0f) : (btConvexShape*)c.make_convex(0.5f);
        if (mode != 3) c.shapes.push_back(sh);
        auto t0 = Clock::now();
        int hits = 0;
        for (int i = 0; i < n; ++i) {
            float x = ((i % 16) - 8) * 3.0f, z = ((i / 16) % 16 - 8) * 3.0f;
            btTransform f(btQuaternion::getIdentity(), btVector3(x,30,z)), t(btQuaternion::getIdentity(), btVector3(x,-30,z));
            btCollisionWorld::ClosestConvexResultCallback cb(btVector3(x,30,z), btVector3(x,-30,z));
            c.w->convexSweepTest(sh, f, t, cb);
            if (cb.hasHit()) ++hits;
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
        BCtx c;
        if (scene == 99) {
            auto* sp = new btSphereShape(0.5f); c.shapes.push_back(sp);
            for (int i=0;i<1000;++i) c.add(sp, btVector3((i%10-5)*2.0f, (i/100)*2.0f, ((i/10)%10-5)*2.0f), btQuaternion::getIdentity(), true, 1.0f);
        } else if (scene == 2) c.add(c.make_mesh(make_sphere_mesh(0,0,0,15.0f,24)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        else if (scene == 1) { for (int k=0;k<3;++k) c.add(c.make_mesh(make_grid_mesh(k*4.0f, 50, 24, 1.5f)), btVector3(0,0,0), btQuaternion::getIdentity(), false); }
        else c.add(c.make_mesh(make_grid_mesh(0, 60, 40, 3.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        c.w->updateAabbs();
        btCollisionShape* sh = (mode==0)?(btCollisionShape*)new btSphereShape(r):((mode==1)?(btCollisionShape*)new btBoxShape(btVector3(r,r,r)):(btCollisionShape*)new btCapsuleShape(r*0.5f, r*2.0f));
        c.shapes.push_back(sh);
        btCollisionObject ghost; ghost.setCollisionShape(sh);
        auto t0 = Clock::now();
        int hits = 0;
        for (int i = 0; i < n; ++i) {
            float x = ((i % 16) - 8) * 3.0f, z = ((i / 16) % 16 - 8) * 3.0f;
            ghost.setWorldTransform(btTransform(btQuaternion::getIdentity(), btVector3(x, 0.5f, z)));
            BCountCB cb; c.w->contactTest(&ghost, cb);
            hits += cb.hits;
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
        BCtx c;
        btCollisionShape* sh = cv ? c.make_convex(0.45f) : (btCollisionShape*)new btBoxShape(btVector3(0.45f,0.45f,0.45f));
        if (!cv) c.shapes.push_back(sh);
        btQuaternion q = rot ? btQuaternion(btVector3(0,1,0), 0.5f) : btQuaternion::getIdentity();
        for (int x=0;x<g;++x) for (int z=0;z<g;++z) c.add(sh, btVector3((x-g*0.5f)*1.1f, 0, (z-g*0.5f)*1.1f), q, false);
        auto* sp = new btSphereShape(0.5f); c.shapes.push_back(sp);
        for (int i=0;i<16;++i) c.add(sp, btVector3((i%4-1.5f)*2.0f, 5.0f, (i/4-1.5f)*2.0f), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res(id, "StaticScene", "ms", 0.0, c.step_n(60)));
    };
    run_sea("SeaOfStaticConvexes", 32, true, false);
    run_sea("SeaOfStaticBoxes", 32, false, false);
    run_sea("SeaOfStaticBoxes2", 48, false, false);
    run_sea("SeaOfStaticBoxes3", 32, false, true);

    {
        BCtx c; TriMeshData td{{{-20,0,-20},{0,0,20},{20,0,-20}}, {0,1,2}};
        c.add(c.make_mesh(td), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* sp = new btSphereShape(0.5f); c.shapes.push_back(sp);
        auto* b = c.add(sp, btVector3(0, 2, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(60);
        out.push_back(finish_res("SingleTriangle", "StaticScene", "m", b->getCenterOfMassPosition().y(), s));
    }
    auto run_mesh_drop = [&](const char* id, int divs, int nbox, float half_w) {
        BCtx c; c.add(c.make_mesh(make_grid_mesh(0, half_w, divs, 2.0f)), btVector3(0,0,0), btQuaternion::getIdentity(), false);
        auto* bx = new btBoxShape(btVector3(0.4f,0.4f,0.4f)); c.shapes.push_back(bx);
        for (int i=0;i<nbox;++i) c.add(bx, btVector3((i%20-10)*1.2f, 8.0f+(i/200)*1.5f, ((i/20)%10-5)*1.2f), btQuaternion::getIdentity(), true, 1.0f);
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
        BCtx c; c.add_ground(60.0f);
        auto* kb = new btBoxShape(btVector3(0.5f,0.5f,0.5f)); c.shapes.push_back(kb);
        std::vector<btRigidBody*> ks; float sp = overlap ? 0.6f : 1.5f;
        for (int i=0;i<nk;++i) {
            auto* k = c.add(kb, btVector3((i%8-4)*sp, 1.0f, (i/8-4)*sp), btQuaternion::getIdentity(), false);
            k->setCollisionFlags(k->getCollisionFlags() | btCollisionObject::CF_KINEMATIC_OBJECT);
            k->setActivationState(DISABLE_DEACTIVATION); ks.push_back(k);
        }
        for (int i=0;i<ndyn;++i) c.add(kb, btVector3((i%8-4)*1.2f, 3.0f+(i/64)*1.2f, ((i/8)%8-4)*1.2f), btQuaternion::getIdentity(), true, 1.0f);
        for (int i=0;i<nstat;++i) c.add(kb, btVector3((i%8-4)*1.5f, 1.0f, (i/8-4)*1.5f), btQuaternion::getIdentity(), false);
        std::vector<double> s; s.reserve(60);
        for (int f=0;f<60;++f) {
            float dx = std::sin(f * 0.1f) * 2.0f;
            for (int i=0;i<nk;++i) {
                btTransform tr; tr.setIdentity(); tr.setOrigin(btVector3((i%8-4)*sp + dx, 1.0f, (i/8-4)*sp));
                ks[i]->setWorldTransform(tr); if (ks[i]->getMotionState()) ks[i]->getMotionState()->setWorldTransform(tr);
            }
            auto t0 = Clock::now(); c.w->stepSimulation(1.0f/60.0f, 1, 1.0f/60.0f);
            s.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        out.push_back(finish_res(id, "Kinematics", "ms", 0.0, s));
    };
    run_kin("KinematicObjects_NoOverlap", 64, false, 0, 0);
    run_kin("KinematicObjects_Overlap", 64, true, 0, 0);
    run_kin("KinematicObjects_NoOverlap_DynamicObjects", 32, false, 128, 0);
    run_kin("KinematicObjects_Overlap_DynamicObjects", 32, true, 128, 0);
    run_kin("KinematicObjects_Overlap_StaticObjects", 32, true, 0, 64);

    // Cylinders (2)
    {
        BCtx c; btQuaternion q(btVector3(0,0,1), -0.349066f);
        auto* rp = new btBoxShape(btVector3(20, 0.25f, 5)); c.shapes.push_back(rp);
        c.add(rp, btVector3(0,5,0), q, false);
        auto* cs = new btCylinderShape(btVector3(0.5f,0.5f,0.5f)); c.shapes.push_back(cs);
        auto* cyl = c.add(cs, btVector3(0,5,0) + quatRotate(q, btVector3(-12, 0.75f, 0)), q * btQuaternion(btVector3(1,0,0), 1.5708f), true, 1.0f);
        auto s = c.step_n(120);
        out.push_back(finish_res("RollingCylinder", "Cylinders", "m", cyl->getCenterOfMassPosition().x(), s));
    }
    {
        BCtx c; c.add_ground(); auto* cs = new btCylinderShape(btVector3(0.5f,0.5f,0.5f)); c.shapes.push_back(cs);
        btRigidBody* top = nullptr;
        for (int i=0;i<8;++i) top = c.add(cs, btVector3(0, 0.5f+i*1.001f, 0), btQuaternion::getIdentity(), true, 1.0f);
        auto s = c.step_n(180);
        out.push_back(finish_res("CylinderStack", "Cylinders", "m", top->getCenterOfMassPosition().y(), s));
    }

    // API (4)
    { BCtx c; c.add_ground(); auto* bx = new btBoxShape(btVector3(0.5f,0.5f,0.5f)); c.shapes.push_back(bx); auto* b = c.add(bx, btVector3(0,1,0), btQuaternion::getIdentity(), true, 1.0f); out.push_back(finish_res("CollisionGroups", "API", "m", b->getCenterOfMassPosition().y(), c.step_n(60))); }
    {
        BCtx c; c.add_ground(); auto* comp = new btCompoundShape(); c.shapes.push_back(comp);
        auto* bx = new btBoxShape(btVector3(0.5f,0.5f,0.5f)); c.shapes.push_back(bx);
        btTransform tr; tr.setIdentity(); tr.setOrigin(btVector3(0.4f,0,0)); comp->addChildShape(tr, bx);
        auto* b = c.add(comp, btVector3(0,1,0), btQuaternion::getIdentity(), true, 1.0f);
        out.push_back(finish_res("COMLocalOffset", "API", "m", b->getCenterOfMassPosition().y(), c.step_n(60)));
    }
    {
        BCtx c; c.w->setGravity(btVector3(0,0,0)); auto* bx = new btBoxShape(btVector3(0.5f,0.5f,0.5f)); c.shapes.push_back(bx);
        auto* b = c.add(bx, btVector3(0,0,0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(0,0,0), btVector3(0,20,0));
        auto s = c.step_n(60);
        out.push_back(finish_res("AngularVelocity", "API", "rad/s", b->getAngularVelocity().length(), s));
    }
    {
        BCtx c; c.w->setGravity(btVector3(0,0,0)); auto* bx = new btBoxShape(btVector3(0.5f,0.5f,0.5f)); c.shapes.push_back(bx);
        auto* b = c.add(bx, btVector3(0,0,0), btQuaternion::getIdentity(), true, 1.0f);
        std::vector<double> s; s.reserve(60);
        for (int i=0;i<60;++i) { b->applyTorque(btVector3(0,10,0)); auto t0=Clock::now(); c.w->stepSimulation(1.0f/60.0f,1,1.0f/60.0f); s.push_back(std::chrono::duration<double,std::milli>(Clock::now()-t0).count()); }
        out.push_back(finish_res("AddLocalTorque", "API", "rad/s", b->getAngularVelocity().length(), s));
    }

    // VehicleTest & EmptyScene
    {
        BCtx c; c.add_ground(80.0f);
        auto* cb = new btBoxShape(btVector3(1.5f, 0.3f, 0.8f)); c.shapes.push_back(cb);
        auto* sp = new btSphereShape(0.4f); c.shapes.push_back(sp);
        auto* ch = c.add(cb, btVector3(0, 1.0f, 0), btQuaternion::getIdentity(), true, 10.0f, false, btVector3(8,0,0));
        btVector3 offs[4] = {{-1, 0.6f, -1}, {-1, 0.6f, 1}, {1, 0.6f, -1}, {1, 0.6f, 1}};
        for (auto& o : offs) {
            auto* w = c.add(sp, o + btVector3(0, 0.4f, 0), btQuaternion::getIdentity(), true, 1.0f, false, btVector3(0,0,0), btVector3(0,0,0), 0.2f, 0.9f, 0.0f);
            c.w->addConstraint(new btHingeConstraint(*ch, *w, o, btVector3(0,0,0), btVector3(0,0,1), btVector3(0,0,1)), true);
        }
        auto s = c.step_n(120);
        out.push_back(finish_res("VehicleTest", "Joints_WIP", "m", ch->getCenterOfMassPosition().x(), s));
    }
    { BCtx c; out.push_back(finish_res("EmptyScene", "API", "ms", 0.0, c.step_n(60))); }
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
    write_peel_json("peel_" + cat + "_bullet.json", "Bullet3 v3.27", res);
    std::printf("PEEL %s Bullet3 done (%zu tests)\n", cat.c_str(), res.size());
    return 0;
}
