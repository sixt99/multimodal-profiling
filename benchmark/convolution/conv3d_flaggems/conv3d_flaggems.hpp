#pragma once
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>
#include <spawn.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

// Anonymous RAM-backed files preserve the exact C++ inputs/reference without
// leaving multi-GB files on disk. Run Python only after releasing the ACL context.
struct FlagGemsComparison {
    int descriptors[3] = {-1, -1, -1};
    std::string summary;
    float referenceMs = 0;
    FlagGemsComparison() = default;
    FlagGemsComparison(const FlagGemsComparison&) = delete;
    FlagGemsComparison& operator=(const FlagGemsComparison&) = delete;
    ~FlagGemsComparison() { for (int fd : descriptors) if (fd >= 0) close(fd); }
    void Save(int index, const void* data, size_t bytes)
    {
        int fd = static_cast<int>(syscall(SYS_memfd_create, "fconv-comparison", 0));
        if (fd < 0) throw std::runtime_error("Cannot allocate FlagGems shared input");
        auto* cursor = static_cast<const char*>(data);
        while (bytes) {
            const auto n = write(fd, cursor, bytes);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                close(fd);
                throw std::runtime_error("Cannot write FlagGems shared input");
            }
            bytes -= n;
            cursor += n;
        }
        if (descriptors[index] >= 0) close(descriptors[index]);
        descriptors[index] = fd;
    }
    int Run(const std::vector<int64_t>& x, const std::vector<int64_t>& w,
            const std::vector<int64_t>& y, const std::string& dtype, bool bias, bool matchingBias)
    {
        std::cout << "\nconv3d_flaggems\n---------------\n" << std::flush;
        const char* source = std::getenv("FCONV_BENCHMARK_SOURCE");
        const auto root = source && *source ? std::filesystem::path(source)
            : std::filesystem::read_symlink("/proc/self/exe").parent_path().parent_path().parent_path();
        const auto script = root / "benchmark/convolution/conv3d_flaggems/conv3d_flaggems.py";
        if (!std::filesystem::is_regular_file(script))
            throw std::runtime_error("FlagGems helper missing; set FCONV_BENCHMARK_SOURCE to this checkout");
        const char* python = std::getenv("FCONV_PYTHON");
        std::vector<std::string> args = {python && *python ? python : "python3", script.string(), dtype,
                                       std::to_string(bias), std::to_string(matchingBias), std::to_string(referenceMs)};
        for (int fd : descriptors) args.push_back(std::to_string(fd));
        for (const auto* shape : {&x, &w, &y})
            for (auto d : *shape) args.push_back(std::to_string(d));
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        pid_t pid;
        if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ))
            throw std::runtime_error("Cannot start FlagGems Python; check FCONV_PYTHON");
        int status;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) throw std::runtime_error("Cannot wait for FlagGems Python");
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status)) {
            std::cout << "  conv3d_flaggems execution error: Python backend did not complete\n";
            return 500001;
        }
        return 0;
    }
};
