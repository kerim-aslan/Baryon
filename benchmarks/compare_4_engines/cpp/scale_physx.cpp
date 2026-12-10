#include "PxPhysicsAPI.h"
#include "cooking/PxCooking.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace physx;
using Clock = std::chrono::steady_clock;

static float terrain_y(float x, float z) {
    return 2.5f * std::sin(x * 0.16f) * std::cos(z * 0.16f) + 1.2f * std::sin((x + z) * 0.09f);
}

static PxFilterFlags ccdFilterShader(
    PxFilterObjectAttributes attributes0, PxFilterData filterData0,
    PxFilterObjectAttributes attributes1, PxFilterData filterData1,
    PxPairFlags& pairFlags, const void* constantBlock, PxU32 constantBlockSize)
{
    PX_UNUSED(attributes0); PX_UNUSED(filterData0);
    PX_UNUSED(attributes1); PX_UNUSED(filterData1);
    PX_UNUSED(constantBlock); PX_UNUSED(constantBlockSize);
    pairFlags = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eDETECT_CCD_CONTACT;
    return PxFilterFlag::eDEFAULT;
}

static double run_once(PxPhysics* physics, PxTriangleMesh* triMesh, int threads, bool ccd, int steps) {
    // Strictly CPU-only dispatcher (hardware GPU/CUDA acceleration disabled at compile & runtime)
    PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(threads);
    PxSceneDesc desc(physics->getTolerancesScale());
    desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
    desc.cpuDispatcher = dispatcher;
    desc.filterShader = ccd ? ccdFilterShader : PxDefaultSimulationFilterShader;
    desc.solverType = PxSolverType::eTGS;
    desc.broadPhaseType = PxBroadPhaseType::ePABP;
    if (ccd) {
        desc.flags |= PxSceneFlag::eENABLE_CCD;
        desc.ccdMaxPasses = 1; // Fair: matches JoltPhysicsMulticoreScaling.pdf p.7
    }
    PxScene* scene = physics->createScene(desc);
    PxMaterial* mat = physics->createMaterial(0.5f, 0.5f, 0.1f);

    PxTriangleMeshGeometry meshGeom(triMesh);
    PxRigidStatic* terrain = PxCreateStatic(*physics, PxTransform(PxIdentity), meshGeom, *mat);
    scene->addActor(*terrain);

    for (int iz = 0; iz < 22; ++iz) {
        for (int ix = 0; ix < 22; ++ix) {
            float x = (ix - 10.5f) * 3.0f;
            float z = (iz - 10.5f) * 3.0f;
            float y = 10.0f + (float)((ix * 7 + iz * 13) % 5) * 1.2f;
            int kind = (ix + iz) % 3;
            PxRigidDynamic* actor = nullptr;
            if (kind == 0)
                actor = PxCreateDynamic(*physics, PxTransform(PxVec3(x, y, z)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.0f);
            else if (kind == 1)
                actor = PxCreateDynamic(*physics, PxTransform(PxVec3(x, y, z)), PxSphereGeometry(0.55f), *mat, 1.0f);
            else
                actor = PxCreateDynamic(*physics, PxTransform(PxVec3(x, y, z)), PxCapsuleGeometry(0.35f, 0.5f), *mat, 1.0f);
            PxRigidBodyExt::setMassAndUpdateInertia(*actor, 1.0f);
            actor->setSolverIterationCounts(4, 1); // Fair: 4 pos + 1 vel (matches Jolt PDF p.7)
            if (ccd) actor->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD, true);
            scene->addActor(*actor);
        }
    }

    const float dt = 1.0f / 60.0f;
    auto t0 = Clock::now();
    for (int s = 0; s < steps; ++s) {
        scene->simulate(dt);
        scene->fetchResults(true);
    }
    double sec = std::chrono::duration<double>(Clock::now() - t0).count();

    scene->release();
    mat->release();
    dispatcher->release();
    return (double)steps / sec;
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "scale_physx.json";
    int max_threads = argc > 2 ? std::atoi(argv[2]) : 12;
    const int steps = 300;
    const int trials = 2;

    PxDefaultAllocator alloc;
    PxDefaultErrorCallback err;
    PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, err);
    PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, nullptr);

    // Cook 32x32 quad = 2048-triangle terrain mesh once
    const int G = 32;
    std::vector<PxVec3> verts;
    verts.reserve((G + 1) * (G + 1));
    for (int iz = 0; iz <= G; ++iz)
        for (int ix = 0; ix <= G; ++ix) {
            float x = (ix - 16) * 2.5f;
            float z = (iz - 16) * 2.5f;
            verts.push_back(PxVec3(x, terrain_y(x, z), z));
        }
    std::vector<PxU32> inds;
    inds.reserve(G * G * 6);
    for (int iz = 0; iz < G; ++iz)
        for (int ix = 0; ix < G; ++ix) {
            PxU32 i00 = iz * (G + 1) + ix;
            PxU32 i10 = i00 + 1;
            PxU32 i01 = i00 + (G + 1);
            PxU32 i11 = i01 + 1;
            inds.push_back(i00); inds.push_back(i01); inds.push_back(i10);
            inds.push_back(i10); inds.push_back(i01); inds.push_back(i11);
        }

    PxTriangleMeshDesc meshDesc;
    meshDesc.points.count = (PxU32)verts.size();
    meshDesc.points.stride = sizeof(PxVec3);
    meshDesc.points.data = verts.data();
    meshDesc.triangles.count = (PxU32)(inds.size() / 3);
    meshDesc.triangles.stride = 3 * sizeof(PxU32);
    meshDesc.triangles.data = inds.data();

    PxCookingParams cparams(physics->getTolerancesScale());
    PxTriangleMesh* triMesh = PxCreateTriangleMesh(cparams, meshDesc, physics->getPhysicsInsertionCallback());

    std::vector<double> disc(max_threads), ccd_r(max_threads);
    for (int t = 1; t <= max_threads; ++t) {
        double best_d = 0.0, best_c = 0.0;
        for (int k = 0; k < trials; ++k) {
            best_d = std::max(best_d, run_once(physics, triMesh, t, false, steps));
            best_c = std::max(best_c, run_once(physics, triMesh, t, true, steps));
        }
        disc[t - 1] = best_d;
        ccd_r[t - 1] = best_c;
        std::printf("PhysX(CPU) %2dT: discrete=%.1f steps/s, ccd=%.1f steps/s\n", t, best_d, best_c);
    }

    std::ofstream f(out);
    f << "{\n  \"engine\": \"NVIDIA PhysX v5.13.0 (CPU-Only, TGS)\",\n  \"discrete_sps\": [";
    for (int i = 0; i < max_threads; ++i) f << (i ? "," : "") << disc[i];
    f << "],\n  \"ccd_sps\": [";
    for (int i = 0; i < max_threads; ++i) f << (i ? "," : "") << ccd_r[i];
    f << "]\n}\n";

    triMesh->release();
    physics->release();
    foundation->release();
    return 0;
}
