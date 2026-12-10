#define BT_THREADSAFE 1
#include <btBulletDynamicsCommon.h>
#include <BulletCollision/CollisionDispatch/btCollisionDispatcherMt.h>
#include <BulletDynamics/Dynamics/btDiscreteDynamicsWorldMt.h>
#include <BulletDynamics/ConstraintSolver/btSequentialImpulseConstraintSolverMt.h>
#include <LinearMath/btThreads.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

using Clock = std::chrono::steady_clock;

static float terrain_y(float x, float z) {
    return 2.5f * std::sin(x * 0.16f) * std::cos(z * 0.16f) + 1.2f * std::sin((x + z) * 0.09f);
}

static double run_once(int threads, bool ccd, int steps, btITaskScheduler* ts) {
    if (ts) {
        ts->setNumThreads(threads);
        btSetTaskScheduler(ts);
    }

    btDefaultCollisionConstructionInfo cci;
    cci.m_defaultMaxPersistentManifoldPoolSize = 80000;
    cci.m_defaultMaxCollisionAlgorithmPoolSize = 80000;
    auto* config = new btDefaultCollisionConfiguration(cci);
    auto* dispatcher = new btCollisionDispatcherMt(config, 40);
    auto* broadphase = new btDbvtBroadphase();
    auto* solverPool = new btConstraintSolverPoolMt(std::max(1, threads));
    auto* solverMt = new btSequentialImpulseConstraintSolverMt();
    auto* world = new btDiscreteDynamicsWorldMt(dispatcher, broadphase, solverPool, solverMt, config);
    world->setGravity(btVector3(0, -9.81f, 0));
    world->getSolverInfo().m_numIterations = 5; // Fair: matches JoltPhysicsMulticoreScaling.pdf p.7

    // 32x32 quad = 2048-triangle terrain mesh
    const int G = 32;
    auto* triMesh = new btTriangleMesh();
    for (int iz = 0; iz < G; ++iz) {
        for (int ix = 0; ix < G; ++ix) {
            float x0 = (ix - 16) * 2.5f, x1 = (ix - 15) * 2.5f;
            float z0 = (iz - 16) * 2.5f, z1 = (iz - 15) * 2.5f;
            btVector3 v00(x0, terrain_y(x0, z0), z0);
            btVector3 v10(x1, terrain_y(x1, z0), z0);
            btVector3 v01(x0, terrain_y(x0, z1), z1);
            btVector3 v11(x1, terrain_y(x1, z1), z1);
            triMesh->addTriangle(v00, v01, v10);
            triMesh->addTriangle(v10, v01, v11);
        }
    }
    auto* meshShape = new btBvhTriangleMeshShape(triMesh, true);
    btTransform id; id.setIdentity();
    auto* meshMs = new btDefaultMotionState(id);
    btRigidBody::btRigidBodyConstructionInfo meshInfo(0.0f, meshMs, meshShape);
    meshInfo.m_friction = 0.5f;
    meshInfo.m_restitution = 0.1f;
    auto* meshBody = new btRigidBody(meshInfo);
    world->addRigidBody(meshBody);

    auto* boxShape = new btBoxShape(btVector3(0.5f, 0.5f, 0.5f));
    auto* sphShape = new btSphereShape(0.55f);
    auto* capShape = new btCapsuleShape(0.35f, 1.0f);
    std::vector<btRigidBody*> bodies;
    bodies.push_back(meshBody);

    for (int iz = 0; iz < 22; ++iz) {
        for (int ix = 0; ix < 22; ++ix) {
            float x = (ix - 10.5f) * 3.0f;
            float z = (iz - 10.5f) * 3.0f;
            float y = 10.0f + (float)((ix * 7 + iz * 13) % 5) * 1.2f;
            int kind = (ix + iz) % 3;
            btCollisionShape* sh = (kind == 0) ? (btCollisionShape*)boxShape : ((kind == 1) ? (btCollisionShape*)sphShape : (btCollisionShape*)capShape);
            btVector3 inertia(0, 0, 0);
            sh->calculateLocalInertia(1.0f, inertia);
            btTransform tr; tr.setIdentity(); tr.setOrigin(btVector3(x, y, z));
            auto* ms = new btDefaultMotionState(tr);
            btRigidBody::btRigidBodyConstructionInfo info(1.0f, ms, sh, inertia);
            info.m_friction = 0.5f;
            info.m_restitution = 0.1f;
            auto* body = new btRigidBody(info);
            if (ccd) {
                body->setCcdMotionThreshold(0.25f);
                body->setCcdSweptSphereRadius(0.3f);
            }
            world->addRigidBody(body);
            bodies.push_back(body);
        }
    }

    const float dt = 1.0f / 60.0f;
    auto t0 = Clock::now();
    for (int s = 0; s < steps; ++s) {
        world->stepSimulation(dt, 0, dt);
    }
    double sec = std::chrono::duration<double>(Clock::now() - t0).count();

    for (auto* b : bodies) {
        world->removeRigidBody(b);
        delete b->getMotionState();
        delete b;
    }
    delete boxShape;
    delete sphShape;
    delete capShape;
    delete meshShape;
    delete triMesh;
    delete world;
    delete solverMt;
    delete solverPool;
    delete broadphase;
    delete dispatcher;
    delete config;

    return (double)steps / sec;
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "scale_bullet.json";
    int max_threads = argc > 2 ? std::atoi(argv[2]) : 12;
    const int steps = 300;
    const int trials = 2;

    btITaskScheduler* ts = btCreateDefaultTaskScheduler();
    std::printf("Bullet3 scheduler: %s (max=%d)\n", ts ? ts->getName() : "NONE", ts ? ts->getMaxNumThreads() : 1);

    std::vector<double> disc(max_threads), ccd_r(max_threads);
    for (int t = 1; t <= max_threads; ++t) {
        double best_d = 0.0, best_c = 0.0;
        for (int k = 0; k < trials; ++k) {
            best_d = std::max(best_d, run_once(t, false, steps, ts));
            best_c = std::max(best_c, run_once(t, true, steps, ts));
        }
        disc[t - 1] = best_d;
        ccd_r[t - 1] = best_c;
        std::printf("Bullet3 %2dT: discrete=%.1f steps/s, ccd=%.1f steps/s\n", t, best_d, best_c);
    }

    std::ofstream f(out);
    f << "{\n  \"engine\": \"Bullet3 v3.27 (MT)\",\n  \"discrete_sps\": [";
    for (int i = 0; i < max_threads; ++i) f << (i ? "," : "") << disc[i];
    f << "],\n  \"ccd_sps\": [";
    for (int i = 0; i < max_threads; ++i) f << (i ? "," : "") << ccd_r[i];
    f << "]\n}\n";
    return 0;
}
