// Lightweight C++ validator linked directly against ~/git/voxworld/build/libvox_core.a
// Proves every generated .vox and VOXBLD06 .bld file loads cleanly in VoxWorld's real C++ engine!

#include "core/io/vox_loader.hpp"
#include "core/world/structure_map.hpp"

#include <iostream>
#include <string>

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: validate_voxworld <file.vox | file.bld> [...]\n";
        return 2;
    }

    int failures = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string path = argv[i];
        if (ends_with(path, ".vox")) {
            vox::VoxScene scene;
            std::string err;
            if (!vox::load_vox_file(path, scene, &err, 2)) {
                std::cerr << "[FAIL .vox] " << path << ": " << err << "\n";
                ++failures;
                continue;
            }
            if (!scene.valid() || scene.voxel_count == 0) {
                std::cerr << "[FAIL .vox] " << path << ": invalid or empty scene\n";
                ++failures;
                continue;
            }
            if (scene.water_voxel_count > 0) {
                std::cerr << "[FAIL .vox] " << path << ": water_voxel_count="
                          << scene.water_voxel_count << " (window glass misclassified as water!)\n";
                ++failures;
                continue;
            }
            const auto gpu_pal = scene.build_gpu_palette_bytes();
            std::cout << "[PASS .vox] " << path
                      << " dims=" << scene.dim_x << "x" << scene.dim_y << "x" << scene.dim_z
                      << " voxels=" << scene.voxel_count
                      << " water=" << scene.water_voxel_count
                      << " gpu_pal_bytes=" << gpu_pal.size() << "\n";
        } else if (ends_with(path, ".bld")) {
            vox::StructureMap sm;
            std::string err;
            if (!sm.load(path, err)) {
                std::cerr << "[FAIL .bld] " << path << ": " << err << "\n";
                ++failures;
                continue;
            }
            if (sm.brick_count() == 0) {
                std::cerr << "[FAIL .bld] " << path << ": 0 bricks loaded\n";
                ++failures;
                continue;
            }
            std::cout << "[PASS .bld] " << path
                      << " bricks=" << sm.brick_count()
                      << " brick_dim=" << sm.brick_dim()
                      << " geom_only=" << (sm.geometry_only() ? "true" : "false")
                      << " hash=0x" << std::hex << sm.data_hash() << std::dec << "\n";
        } else {
            std::cerr << "[SKIP] unknown extension: " << path << "\n";
        }
    }
    return failures == 0 ? 0 : 1;
}
