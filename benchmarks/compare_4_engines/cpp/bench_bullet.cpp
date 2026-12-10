#include <btBulletDynamicsCommon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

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

struct WorldCtx {
    btDefaultCollisionConfiguration* config;
    btCollisionDispatcher* dispatcher;
    btDbvtBroadphase* broadphase;
    btSequentialImpulseConstraintSolver* solver;
    btDiscreteDynamicsWorld* world;
    std::vector<btCollisionShape*> shapes;
    std::vector<btRigidBody*> bodies;

    WorldCtx() {
        config = new btDefaultCollisionConfiguration();
        dispatcher = new btCollisionDispatcher(config);
        broadphase = new btDbvtBroadphase();
        solver = new btSequentialImpulseConstraintSolver();
        world = new btDiscreteDynamicsWorld(dispatcher, broadphase, solver, config);
        world->setGravity(btVector3(0, -9.81f, 0));
    }

    btRigidBody* add_box(btVector3 half_extents, btVector3 pos, float mass, float friction = 0.5f, float restitution = 0.1f, btCollisionShape* shared = nullptr) {
        btCollisionShape* shape = shared;
        if (!shape) {
            shape = new btBoxShape(half_extents);
            shapes.push_back(shape);
        }
        btTransform tr;
        tr.setIdentity();
        tr.setOrigin(pos);
        btVector3 inertia(0, 0, 0);
        if (mass > 0.0f) shape->calculateLocalInertia(mass, inertia);
        auto* ms = new btDefaultMotionState(tr);
        btRigidBody::btRigidBodyConstructionInfo info(mass, ms, shape, inertia);
        info.m_friction = friction;
        info.m_restitution = restitution;
        auto* body = new btRigidBody(info);
        world->addRigidBody(body);
        bodies.push_back(body);
        return body;
    }

    btRigidBody* add_sphere(float radius, btVector3 pos, float mass, btVector3 lin_vel) {
        auto* shape = new btSphereShape(radius);
        shapes.push_back(shape);
        btTransform tr;
        tr.setIdentity();
        tr.setOrigin(pos);
        btVector3 inertia(0, 0, 0);
        if (mass > 0.0f) shape->calculateLocalInertia(mass, inertia);
        auto* ms = new btDefaultMotionState(tr);
        btRigidBody::btRigidBodyConstructionInfo info(mass, ms, shape, inertia);
        info.m_friction = 0.5f;
        info.m_restitution = 0.1f;
        auto* body = new btRigidBody(info);
        body->setLinearVelocity(lin_vel);
        world->addRigidBody(body);
        bodies.push_back(body);
        return body;
    }

    ~WorldCtx() {
        for (auto* b : bodies) {
            world->removeRigidBody(b);
            delete b->getMotionState();
            delete b;
        }
        for (auto* s : shapes) delete s;
        delete world;
        delete solver;
        delete broadphase;
        delete dispatcher;
        delete config;
    }
};

static SceneResult run_dense_pile_1000(double& ray_total_ms, int& ray_hits) {
    WorldCtx ctx;
    ctx.add_box(btVector3(50, 1, 50), btVector3(0, -1, 0), 0.0f);
    auto* boxShape = new btBoxShape(btVector3(0.45f, 0.45f, 0.45f));
    ctx.shapes.push_back(boxShape);
    for (int iy = 0; iy < 10; ++iy) {
        for (int ix = 0; ix < 10; ++ix) {
            for (int iz = 0; iz < 10; ++iz) {
                float x = (ix - 4.5f) * 1.05f;
                float y = 0.6f + iy * 1.05f;
                float z = (iz - 4.5f) * 1.05f;
                ctx.add_box(btVector3(0.45f, 0.45f, 0.45f), btVector3(x, y, z), 1.0f, 0.5f, 0.1f, boxShape);
            }
        }
    }

    SceneResult r;
    r.id = "dense_pile_1000";
    r.bodies = (int)ctx.bodies.size();
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.world->stepSimulation(dt, 0, dt);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        r.series_ms.push_back(ms);
        if (s == 59) {
            const int N = 10000;
            ray_hits = 0;
            auto rt0 = Clock::now();
            for (int i = 0; i < N; ++i) {
                float a = (float)i * 0.618034f * 6.2831853f;
                btVector3 from(std::cos(a) * 16.0f, 12.0f + (float)(i % 7) * 0.5f, std::sin(a) * 16.0f);
                btVector3 target(((i % 13) - 6.0f) * 0.6f, (float)(i % 5) * 0.8f, (((i / 13) % 13) - 6.0f) * 0.6f);
                btVector3 dir = (target - from).normalized();
                btVector3 to = from + dir * 60.0f;
                btCollisionWorld::ClosestRayResultCallback cb(from, to);
                ctx.world->rayTest(from, to, cb);
                if (cb.hasHit()) ray_hits++;
            }
            ray_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - rt0).count();
        }
    }
    compute_stats(r);
    return r;
}

static SceneResult run_pyramid_3d() {
    WorldCtx ctx;
    ctx.add_box(btVector3(50, 1, 50), btVector3(0, -1, 0), 0.0f);
    auto* boxShape = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f));
    ctx.shapes.push_back(boxShape);
    for (int layer = 0; layer < 8; ++layer) {
        int n = 8 - layer;
        float half = (n - 1) * 0.525f;
        float y = 0.55f + layer * 1.02f;
        for (int ix = 0; ix < n; ++ix) {
            for (int iz = 0; iz < n; ++iz) {
                ctx.add_box(btVector3(0.5f, 0.5f, 0.5f), btVector3(ix * 1.05f - half, y, iz * 1.05f - half), 1.0f, 0.5f, 0.1f, boxShape);
            }
        }
    }
    ctx.add_sphere(1.5f, btVector3(0, 4.0f, 14.0f), 50.0f, btVector3(0, 0, -18.0f));

    SceneResult r;
    r.id = "pyramid_3d";
    r.bodies = (int)ctx.bodies.size();
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.world->stepSimulation(dt, 0, dt);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        r.series_ms.push_back(ms);
    }
    compute_stats(r);
    return r;
}

static SceneResult run_tall_stack_20() {
    WorldCtx ctx;
    ctx.add_box(btVector3(50, 1, 50), btVector3(0, -1, 0), 0.0f);
    auto* boxShape = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f));
    ctx.shapes.push_back(boxShape);
    btRigidBody* top = nullptr;
    for (int i = 0; i < 20; ++i) {
        top = ctx.add_box(btVector3(0.5f, 0.5f, 0.5f), btVector3(0, 0.5f + i * 1.001f, 0), 1.0f, 0.6f, 0.0f, boxShape);
    }

    SceneResult r;
    r.id = "tall_stack_20";
    r.bodies = (int)ctx.bodies.size();
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 240; ++s) {
        auto t0 = Clock::now();
        ctx.world->stepSimulation(dt, 0, dt);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        r.series_ms.push_back(ms);
    }
    r.top_y = top->getWorldTransform().getOrigin().y();
    compute_stats(r);
    return r;
}

static SceneResult run_multi_island_grid() {
    WorldCtx ctx;
    ctx.add_box(btVector3(80, 1, 80), btVector3(0, -1, 0), 0.0f);
    auto* boxShape = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f));
    ctx.shapes.push_back(boxShape);
    for (int gx = 0; gx < 5; ++gx) {
        for (int gz = 0; gz < 5; ++gz) {
            float bx = (gx - 2.0f) * 12.0f;
            float bz = (gz - 2.0f) * 12.0f;
            for (int iy = 0; iy < 10; ++iy) {
                ctx.add_box(btVector3(0.5f, 0.5f, 0.5f), btVector3(bx, 0.55f + iy * 1.02f, bz), 1.0f, 0.5f, 0.1f, boxShape);
            }
        }
    }

    SceneResult r;
    r.id = "multi_island_grid";
    r.bodies = (int)ctx.bodies.size();
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.world->stepSimulation(dt, 0, dt);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        r.series_ms.push_back(ms);
    }
    compute_stats(r);
    return r;
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "bullet_results.json";
    double ray_ms = 0.0;
    int ray_hits = 0;
    std::vector<SceneResult> results;
    results.push_back(run_dense_pile_1000(ray_ms, ray_hits));
    results.push_back(run_pyramid_3d());
    results.push_back(run_tall_stack_20());
    results.push_back(run_multi_island_grid());

    std::ofstream f(out);
    f << "{\n  \"engine\": \"Bullet3 v3.27\",\n  \"scenes\": [\n";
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
    std::printf("Bullet3 done -> %s\n", out);
    return 0;
}
