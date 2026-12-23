#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

struct PsxExeHeader {
    uint32_t pc = 0;
    uint32_t gp = 0;
    uint32_t destination = 0;
    uint32_t size = 0;
    uint32_t bssAddress = 0;
    uint32_t bssSize = 0;
    uint32_t stackBase = 0;
    uint32_t stackOffset = 0;

    uint32_t initialStack() const {
        return stackBase == 0 ? 0 : stackBase + stackOffset;
    }
};

constexpr std::size_t kPsxExeHeaderSize = 0x800;

inline uint32_t readPsxExe32(const uint8_t* data, std::size_t offset) {
    return static_cast<uint32_t>(data[offset]) |
           (static_cast<uint32_t>(data[offset + 1]) << 8) |
           (static_cast<uint32_t>(data[offset + 2]) << 16) |
           (static_cast<uint32_t>(data[offset + 3]) << 24);
}

inline bool parsePsxExe(
        const uint8_t* data,
        std::size_t size,
        PsxExeHeader& header) {
    if (data == nullptr || size < kPsxExeHeaderSize) {
        return false;
    }

    if (std::memcmp(data, "PS-X EXE", 8) != 0) {
        return false;
    }

    PsxExeHeader parsed;
    parsed.pc = readPsxExe32(data, 0x10);
    parsed.gp = readPsxExe32(data, 0x14);
    parsed.destination = readPsxExe32(data, 0x18);
    parsed.size = readPsxExe32(data, 0x1C);
    parsed.bssAddress = readPsxExe32(data, 0x28);
    parsed.bssSize = readPsxExe32(data, 0x2C);
    parsed.stackBase = readPsxExe32(data, 0x30);
    parsed.stackOffset = readPsxExe32(data, 0x34);

    if (parsed.size == 0 ||
        parsed.size > size - kPsxExeHeaderSize) {
        return false;
    }

    header = parsed;
    return true;
}