#pragma once

#include <array>
#include <cstdint>

// Mega sistema 3: DMA.
// Canales: 0 MDEC entrada, 1 MDEC salida, 2 GPU,
// 3 CD-ROM, 4 SPU, 5 PIO, 6 OTC.
class PsxDma {
public:
    PsxDma() {
        reset();
    }

    void reset() {
        channels_.fill(Channel{});
        dpcr_ = 0x07654321;
        dicr_ = 0;
        irqLine_ = false;
    }

    uint8_t read8(uint32_t address) const {
        const uint32_t offset = address - 0x1F801080;
        uint32_t value = 0;

        if (offset < 0x70) {
            const Channel& channel = channels_[offset >> 4];
            switch ((offset >> 2) & 3) {
                case 0: value = channel.madr; break;
                case 1: value = channel.bcr; break;
                case 2: value = channel.chcr; break;
                default: value = 0; break;
            }
        } else if (offset >= 0x70 && offset < 0x74) {
            value = dpcr_;
        } else if (offset >= 0x74 && offset < 0x78) {
            value = dicr_;
        }

        return static_cast<uint8_t>(
            value >> ((offset & 3) * 8));
    }

    template <typename ReadRam, typename WriteRam,
              typename WriteGpu, typename ReadGpu,
              typename RaiseIrq>
    void write8(uint32_t address, uint8_t value,
                ReadRam readRam, WriteRam writeRam,
                WriteGpu writeGpu, ReadGpu readGpu,
                RaiseIrq raiseIrq) {
        const uint32_t offset = address - 0x1F801080;
        const uint32_t shift = (offset & 3) * 8;
        const uint32_t mask = 0xFFu << shift;

        if (offset < 0x70) {
            Channel& channel = channels_[offset >> 4];
            uint32_t* reg = nullptr;

            switch ((offset >> 2) & 3) {
                case 0: reg = &channel.madr; break;
                case 1: reg = &channel.bcr; break;
                case 2: reg = &channel.chcr; break;
                default: return;
            }

            *reg = (*reg & ~mask) |
                   (static_cast<uint32_t>(value) << shift);

            // El DMA recien puede arrancar cuando llega
            // el byte alto del CHCR, donde esta el bit 24.
            if (((offset >> 2) & 3) == 2 && (offset & 3) == 3) {
                tryStart(offset >> 4, readRam, writeRam,
                         writeGpu, readGpu, raiseIrq);
            }
            return;
        }

        if (offset >= 0x70 && offset < 0x74) {
            dpcr_ = (dpcr_ & ~mask) |
                    (static_cast<uint32_t>(value) << shift);

            // Si un canal estaba esperando ser habilitado,
            // arranca ahora.
            for (uint32_t i = 0; i < 7; ++i) {
                tryStart(i, readRam, writeRam,
                         writeGpu, readGpu, raiseIrq);
            }
            return;
        }

        if (offset >= 0x74 && offset < 0x78) {
            writeDicrByte(offset & 3, value);
            updateIrqLine(raiseIrq);
        }
    }

private:
    struct Channel {
        uint32_t madr = 0; // direccion en RAM
        uint32_t bcr = 0;  // cantidad / bloques
        uint32_t chcr = 0; // control
    };

    std::array<Channel, 7> channels_{};
    uint32_t dpcr_ = 0; // prioridades y canales habilitados
    uint32_t dicr_ = 0; // interrupciones DMA
    bool irqLine_ = false;

    bool channelEnabled(uint32_t channel) const {
        return ((dpcr_ >> (channel * 4 + 3)) & 1) != 0;
    }

    static uint32_t syncMode(const Channel& channel) {
        return (channel.chcr >> 9) & 3;
    }

    bool readyToStart(uint32_t index) const {
        const Channel& channel = channels_[index];

        if (!channelEnabled(index)) {
            return false;
        }
        if ((channel.chcr & (1u << 24)) == 0) {
            return false;
        }
        // En modo bloque simple tambien hace falta
        // el gatillo manual, bit 28.
        if (syncMode(channel) == 0 &&
            (channel.chcr & (1u << 28)) == 0) {
            return false;
        }
        return true;
    }

    template <typename ReadRam, typename WriteRam,
              typename WriteGpu, typename ReadGpu,
              typename RaiseIrq>
    void tryStart(uint32_t index,
                  ReadRam readRam, WriteRam writeRam,
                  WriteGpu writeGpu, ReadGpu readGpu,
                  RaiseIrq raiseIrq) {
        if (readyToStart(index)) {
            execute(index, readRam, writeRam,
                    writeGpu, readGpu, raiseIrq);
        }
    }

    void writeDicrByte(uint32_t byte, uint8_t value) {
        if (byte == 1) {
            // Bit 15: forzar interrupcion DMA.
            if ((value & 0x80) != 0) {
                dicr_ |= 1u << 15;
            } else {
                dicr_ &= ~(1u << 15);
            }
        } else if (byte == 2) {
            // Bits 16-22: canales con aviso.
            // Bit 23: llave general de avisos DMA.
            dicr_ &= ~0x00FF0000u;
            dicr_ |= static_cast<uint32_t>(value) << 16;
        } else if (byte == 3) {
            // Bits 24-30: escribir 1 confirma el aviso.
            dicr_ &= ~(static_cast<uint32_t>(value & 0x7F) << 24);
        }
    }

    bool irqLine() const {
        if ((dicr_ & (1u << 15)) != 0) {
            return true;
        }
        if ((dicr_ & (1u << 23)) == 0) {
            return false;
        }
        for (uint32_t i = 0; i < 7; ++i) {
            const bool enabled =
                (dicr_ & (1u << (16 + i))) != 0;
            const bool flagged =
                (dicr_ & (1u << (24 + i))) != 0;
            if (enabled && flagged) {
                return true;
            }
        }
        return false;
    }

    template <typename RaiseIrq>
    void updateIrqLine(RaiseIrq raiseIrq) {
        const bool now = irqLine();
        if (now && !irqLine_) {
            raiseIrq(); // IRQ3 en I_STAT
        }
        irqLine_ = now;
    }

    template <typename RaiseIrq>
    void finish(uint32_t index, RaiseIrq raiseIrq) {
        channels_[index].chcr &=
            ~((1u << 24) | (1u << 28));

        if ((dicr_ & (1u << (16 + index))) != 0) {
            dicr_ |= 1u << (24 + index);
        }
        updateIrqLine(raiseIrq);
    }

    template <typename ReadRam, typename WriteRam,
              typename WriteGpu, typename ReadGpu,
              typename RaiseIrq>
    void execute(uint32_t index,
                 ReadRam readRam, WriteRam writeRam,
                 WriteGpu writeGpu, ReadGpu readGpu,
                 RaiseIrq raiseIrq) {
        Channel& channel = channels_[index];
        const bool fromRam = (channel.chcr & 1) != 0;
        const int32_t step =
            (channel.chcr & 2) != 0 ? -4 : 4;
        const uint32_t sync = syncMode(channel);
        uint32_t address = channel.madr & 0x1FFFFC;

        // Canal 6, OTC: arma la tabla de ordenamiento
        // hacia atras, como una cadena de punteros.
        if (index == 6) {
            uint32_t count = channel.bcr & 0xFFFF;
            if (count == 0) {
                count = 0x10000;
            }

            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t value = (i + 1 == count)
                    ? 0x00FFFFFF
                    : ((address - 4) & 0x1FFFFF);
                writeRam(address, value);
                address = (address - 4) & 0x1FFFFC;
            }

            channel.madr = address;
            finish(index, raiseIrq);
            return;
        }

        // Lista enlazada: cada nodo dice cuantas palabras
        // siguen y donde esta el proximo nodo.
        if (sync == 2) {
            uint32_t guard = 0;

            while (guard++ < 100000) {
                const uint32_t header = readRam(address);
                const uint32_t count = header >> 24;
                const uint32_t next = header & 0x00FFFFFF;

                for (uint32_t i = 0; i < count; ++i) {
                    address = (address + 4) & 0x1FFFFC;
                    if (index == 2 && fromRam) {
                        writeGpu(readRam(address));
                    }
                }

                if (next == 0x00FFFFFF) {
                    channel.madr = next;
                    break;
                }
                address = next & 0x1FFFFC;
                channel.madr = address;
            }

            finish(index, raiseIrq);
            return;
        }

        uint32_t words = 0;
        if (sync == 0) {
            words = channel.bcr & 0xFFFF;
            if (words == 0) {
                words = 0x10000;
            }
        } else if (sync == 1) {
            words = (channel.bcr & 0xFFFF) *
                    ((channel.bcr >> 16) & 0xFFFF);
        }

        for (uint32_t i = 0; i < words; ++i) {
            if (index == 2) {
                if (fromRam) {
                    writeGpu(readRam(address));
                } else {
                    writeRam(address, readGpu());
                }
            }
            // Los demas canales todavia no tienen
            // aparato del otro lado: MDEC, CD, SPU y PIO
            // se conectan cuando existan.
            address =
                static_cast<uint32_t>(
                    static_cast<int32_t>(address) + step) &
                0x1FFFFC;
        }

        channel.madr = address;
        finish(index, raiseIrq);
    }
};