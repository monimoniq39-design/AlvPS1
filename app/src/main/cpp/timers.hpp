#pragma once

#include <cstdint>

// Mega sistema 2: los 3 timers de la PS1.
// Registros en 1F801100h, 1F801110h y 1F801120h:
// +0 contador, +4 modo, +8 objetivo.
class PsxTimers {
public:
    void tick(uint32_t cycles, uint32_t& interruptStatus) {
        for (uint32_t c = 0; c < cycles; ++c) {
            for (int i = 0; i < 3; ++i) {
                const uint32_t source = (timers_[i].mode >> 8) & 3;
                uint32_t divisor = 1;
                if (i == 0 && (source & 1) != 0) divisor = 6;    // dotclock aprox
                if (i == 1 && (source & 1) != 0) divisor = 2146; // hblank aprox
                if (i == 2 && (source & 2) != 0) divisor = 8;    // sistema / 8

                if (++timers_[i].divider >= divisor) {
                    timers_[i].divider = 0;
                    increment(i, interruptStatus);
                }
            }
        }
    }

    uint8_t read8(uint32_t address) const {
        const uint32_t offset = address - 0x1F801100;
        if (offset >= 0x30) return 0;

        const int i = static_cast<int>(offset >> 4);
        const uint32_t reg = (offset >> 2) & 3;
        const uint32_t byte = offset & 3;
        if (reg > 2 || byte > 1) return 0;

        const TimerState& t = timers_[i];
        uint16_t value = 0;
        if (reg == 0) {
            value = t.counter;
        } else if (reg == 1) {
            value = static_cast<uint16_t>(
                (t.mode & 0x03FF) |
                (t.irqPending ? 0 : 0x0400) |
                (t.reachedTarget ? 0x0800 : 0) |
                (t.reachedOverflow ? 0x1000 : 0));
        } else {
            value = t.target;
        }

        const uint8_t result =
            static_cast<uint8_t>(value >> (byte * 8));

        // Leer el byte alto del modo limpia los avisos.
        if (reg == 1 && byte == 1) {
            t.reachedTarget = false;
            t.reachedOverflow = false;
            t.irqPending = false;
        }
        return result;
    }

    void write8(uint32_t address, uint8_t value) {
        const uint32_t offset = address - 0x1F801100;
        if (offset >= 0x30) return;

        const int i = static_cast<int>(offset >> 4);
        const uint32_t reg = (offset >> 2) & 3;
        const uint32_t byte = offset & 3;
        if (reg > 2 || byte > 1) return;

        TimerState& t = timers_[i];
        uint16_t* target = reg == 0 ? &t.counter
                           : reg == 1 ? &t.mode
                                      : &t.target;
        if (byte == 0) {
            *target = static_cast<uint16_t>(
                (*target & 0xFF00) | value);
        } else {
            *target = static_cast<uint16_t>(
                (*target & 0x00FF) | (value << 8));
        }

        if (reg == 1) {
            t.mode &= 0x03FF;
            if (byte == 1) {
                // Escribir el modo reinicia el contador.
                t.counter = 0;
                t.divider = 0;
                t.reachedTarget = false;
                t.reachedOverflow = false;
                t.irqPending = false;
                t.irqDone = false;
            }
        }
    }

private:
    struct TimerState {
        uint16_t counter = 0;
        uint16_t mode = 0;
        uint16_t target = 0;
        uint32_t divider = 0;
        mutable bool reachedTarget = false;
        mutable bool reachedOverflow = false;
        mutable bool irqPending = false;
        bool irqDone = false;
    };
    TimerState timers_[3];

    void increment(int i, uint32_t& interruptStatus) {
        TimerState& t = timers_[i];
        const bool overflow = t.counter == 0xFFFF;
        t.counter = static_cast<uint16_t>(t.counter + 1);

        if (overflow) {
            t.reachedOverflow = true;
            if ((t.mode & 0x20) != 0 && !t.irqDone) {
                t.irqPending = true;
                interruptStatus |= 1u << (4 + i);
                if ((t.mode & 0x40) == 0) t.irqDone = true;
            }
        } else if (t.counter == t.target) {
            t.reachedTarget = true;
            if ((t.mode & 0x10) != 0 && !t.irqDone) {
                t.irqPending = true;
                interruptStatus |= 1u << (4 + i);
                if ((t.mode & 0x40) == 0) t.irqDone = true;
            }
            if ((t.mode & 0x08) != 0) t.counter = 0;
        }
    }
};