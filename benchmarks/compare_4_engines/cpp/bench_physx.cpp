#include "PxPhysicsAPI.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace physx;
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

struct PhysXCtx {
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errorCb;
    PxFoundation* foundation = nullptr;
    PxPhysics* physics = nullptr;
    PxDefaultCpuDispatcher* dispatcher = nullptr;
    PxScene* scene = nullptr;
    PxMaterial* mat = nullptr;
    PxMaterial* stackMat = nullptr;
    int body_count = 0;

    PhysXCtx() {
        foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errorCb);
        physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, nullptr);
        dispatcher = PxDefaultCpuDispatcherCreate(4);
        PxSceneDesc desc(physics->getTolerancesScale());
        desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
        desc.cpuDispatcher = dispatcher;
        desc.filterShader = PxDefaultSimulationFilterShader;
        desc.solverType = PxSolverType::eTGS;
        desc.broadPhaseType = PxBroadPhaseType::ePABP;
        scene = physics->createScene(desc);
        mat = physics->createMaterial(0.5f, 0.5f, 0.1f);
        stackMat = physics->createMaterial(0.6f, 0.6f, 0.0f);
    }

    PxRigidStatic* add_static_box(PxVec3 he, PxVec3 pos) {
        PxRigidStatic* actor = PxCreateStatic(*physics, PxTransform(pos), PxBoxGeometry(he), *mat);
        scene->addActor(*actor);
        body_count++;
        return actor;
    }

    PxRigidDynamic* add_box(PxVec3 he, PxVec3 pos, float mass, PxMaterial* m = nullptr) {
        PxRigidDynamic* actor = PxCreateDynamic(*physics, PxTransform(pos), PxBoxGeometry(he), *(m ? m : mat), 1.0f);
        PxRigidBodyExt::setMassAndUpdateInertia(*actor, mass);
        scene->addActor(*actor);
        body_count++;
        return actor;
    }

    PxRigidDynamic* add_sphere(float radius, PxVec3 pos, float mass, PxVec3 vel) {
        PxRigidDynamic* actor = PxCreateDynamic(*physics, PxTransform(pos), PxSphereGeometry(radius), *mat, 1.0f);
        PxRigidBodyExt::setMassAndUpdateInertia(*actor, mass);
        actor->setLinearVelocity(vel);
        scene->addActor(*actor);
        body_count++;
        return actor;
    }

    ~PhysXCtx() {
        if (scene) scene->release();
        if (dispatcher) dispatcher->release();
        if (stackMat) stackMat->release();
        if (mat) mat->release();
        if (physics) physics->release();
        if (foundation) foundation->release();
    }
};

static SceneResult run_dense_pile_1000(double& ray_total_ms, int& ray_hits) {
    PhysXCtx ctx;
    ctx.add_static_box(PxVec3(50, 1, 50), PxVec3(0, -1, 0));
    for (int iy = 0; iy < 10; ++iy)
        for (int ix = 0; ix < 10; ++ix)
            for (int iz = 0; iz < 10; ++iz)
                ctx.add_box(PxVec3(0.45f, 0.45f, 0.45f), PxVec3((ix - 4.5f) * 1.05f, 0.6f + iy * 1.05f, (iz - 4.5f) * 1.05f), 1.0f);

    SceneResult r;
    r.id = "dense_pile_1000";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.scene->simulate(dt);
        ctx.scene->fetchResults(true);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        if (s == 59) {
            const int N = 10000;
            ray_hits = 0;
            auto rt0 = Clock::now();
            for (int i = 0; i < N; ++i) {
                float a = (float)i * 0.618034f * 6.2831853f;
                PxVec3 from(std::cos(a) * 16.0f, 12.0f + (float)(i % 7) * 0.5f, std::sin(a) * 16.0f);
                PxVec3 target(((i % 13) - 6.0f) * 0.6f, (float)(i % 5) * 0.8f, (((i / 13) % 13) - 6.0f) * 0.6f);
                PxVec3 dir = (target - from).getNormalized();
                PxRaycastBuffer hit;
                if (ctx.scene->raycast(from, dir, 60.0f, hit)) ray_hits++;
            }
            ray_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - rt0).count();
        }
    }
    compute_stats(r);
    return r;
}

static SceneResult run_pyramid_3d() {
    PhysXCtx ctx;
    ctx.add_static_box(PxVec3(50, 1, 50), PxVec3(0, -1, 0));
    for (int layer = 0; layer < 8; ++layer) {
        int n = 8 - layer;
        float half = (n - 1) * 0.525f;
        float y = 0.55f + layer * 1.02f;
        for (int ix = 0; ix < n; ++ix)
            for (int iz = 0; iz < n; ++iz)
                ctx.add_box(PxVec3(0.5f, 0.5f, 0.5f), PxVec3(ix * 1.05f - half, y, iz * 1.05f - half), 1.0f);
    }
    ctx.add_sphere(1.5f, PxVec3(0, 4.0f, 14.0f), 50.0f, PxVec3(0, 0, -18.0f));

    SceneResult r;
    r.id = "pyramid_3d";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.scene->simulate(dt);
        ctx.scene->fetchResults(true);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    compute_stats(r);
    return r;
}

static SceneResult run_tall_stack_20() {
    PhysXCtx ctx;
    ctx.add_static_box(PxVec3(50, 1, 50), PxVec3(0, -1, 0));
    PxRigidDynamic* top = nullptr;
    for (int i = 0; i < 20; ++i)
        top = ctx.add_box(PxVec3(0.5f, 0.5f, 0.5f), PxVec3(0, 0.5f + i * 1.001f, 0), 1.0f, ctx.stackMat);

    SceneResult r;
    r.id = "tall_stack_20";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 240; ++s) {
        auto t0 = Clock::now();
        ctx.scene->simulate(dt);
        ctx.scene->fetchResults(true);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    r.top_y = top->getGlobalPose().p.y;
    compute_stats(r);
    return r;
}

static SceneResult run_multi_island_grid() {
    PhysXCtx ctx;
    ctx.add_static_box(PxVec3(80, 1, 80), PxVec3(0, -1, 0));
    for (int gx = 0; gx < 5; ++gx)
        for (int gz = 0; gz < 5; ++gz) {
            float bx = (gx - 2.0f) * 12.0f;
            float bz = (gz - 2.0f) * 12.0f;
            for (int iy = 0; iy < 10; ++iy)
                ctx.add_box(PxVec3(0.5f, 0.5f, 0.5f), PxVec3(bx, 0.55f + iy * 1.02f, bz), 1.0f);
        }

    SceneResult r;
    r.id = "multi_island_grid";
    r.bodies = ctx.body_count;
    const float dt = 1.0f / 60.0f;
    for (int s = 0; s < 180; ++s) {
        auto t0 = Clock::now();
        ctx.scene->simulate(dt);
        ctx.scene->fetchResults(true);
        r.series_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    compute_stats(r);
    return r;
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "physx_results.json";
    double ray_ms = 0.0;
    int ray_hits = 0;
    std::vector<SceneResult> results;
    results.push_back(run_dense_pile_1000(ray_ms, ray_hits));
    results.push_back(run_pyramid_3d());
    results.push_back(run_tall_stack_20());
    results.push_back(run_multi_island_grid());

    std::ofstream f(out);
    f << "{\n  \"engine\": \"NVIDIA PhysX v5.13.0 (TGS)\",\n  \"scenes\": [\n";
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
    std::printf("PhysX done -> %s\n", out);
    return 0;
}
