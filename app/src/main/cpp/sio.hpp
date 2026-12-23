#pragma once

#include <array>
#include <cstdint>

// Mega Pad 1: SIO0, el puerto del mando y la memory card.
// Registros en 1F801040h..1F80104Fh.
// Mando digital: se manda 01h, 42h, 00h, 00h, 00h y responde
// FFh, 41h, 5Ah, botones bajos, botones altos.
// Los botones responden al reves: apretado = bit en 0.
class PsxSio {
public:
    PsxSio() {
        reset();
    }

    void reset() {
        mode_ = 0;
        ctrl_ = 0;
        baud_ = 0;
        rxHead_ = 0;
        rxCount_ = 0;
        ackLevel_ = false;
        irq_ = false;
        irqEvent_ = false;
        resetTransfer();
        // Los botones no se borran: son los dedos del usuario.
    }

    void setButtons(uint16_t mask) {
        buttons_ = mask;
    }

    uint8_t read8(uint32_t physical) {
        switch (physical) {
            case 0x1F801040: return readData();       // JOY_DATA
            case 0x1F801044: return static_cast<uint8_t>(status());
            case 0x1F801045: return static_cast<uint8_t>(status() >> 8);
            case 0x1F801048: return static_cast<uint8_t>(mode_);
            case 0x1F801049: return static_cast<uint8_t>(mode_ >> 8);
            case 0x1F80104A: return static_cast<uint8_t>(ctrl_);
            case 0x1F80104B: return static_cast<uint8_t>(ctrl_ >> 8);
            case 0x1F80104E: return static_cast<uint8_t>(baud_);
            case 0x1F80104F: return static_cast<uint8_t>(baud_ >> 8);
            default: return 0;
        }
    }

    void write8(uint32_t physical, uint8_t value) {
        switch (physical) {
            case 0x1F801040: // JOY_DATA
                writeData(value);
                break;
            case 0x1F801048:
                mode_ = static_cast<uint16_t>((mode_ & 0xFF00) | value);
                break;
            case 0x1F801049:
                mode_ = static_cast<uint16_t>(
                    (mode_ & 0x00FF) |
                    (static_cast<uint16_t>(value) << 8));
                break;
            case 0x1F80104A: // JOY_CTRL bajo
                writeCtrlByte(false, value);
                break;
            case 0x1F80104B: // JOY_CTRL alto
                writeCtrlByte(true, value);
                break;
            case 0x1F80104E:
                baud_ = static_cast<uint16_t>((baud_ & 0xFF00) | value);
                break;
            case 0x1F80104F:
                baud_ = static_cast<uint16_t>(
                    (baud_ & 0x00FF) |
                    (static_cast<uint16_t>(value) << 8));
                break;
            default:
                break;
        }
    }

    // true una sola vez por ACK con IRQ habilitada.
    // El Bus lo convierte en IRQ7.
    bool takeIrq() {
        const bool result = irqEvent_;
        irqEvent_ = false;
        return result;
    }

private:
    enum class Device { None, Pad, Ignore };

    uint16_t status() const {
        uint16_t value = 0x0005; // TX listo
        if (rxCount_ != 0) {
            value |= 0x0002; // hay byte para leer
        }
        if (ackLevel_) {
            value |= 0x0080; // el mando hizo ACK
        }
        if (irq_) {
            value |= 0x0200; // IRQ del SIO pendiente
        }
        return value;
    }

    void resetTransfer() {
        device_ = Device::None;
        transferIndex_ = 0;
        snapshotButtons_ = buttons_;
    }

    void pushRx(uint8_t value) {
        if (rxCount_ < rx_.size()) {
            rx_[(rxHead_ + rxCount_) & 7] = value;
            ++rxCount_;
        }
    }

    uint8_t readData() {
        if (rxCount_ == 0) {
            return 0xFF;
        }
        const uint8_t value = rx_[rxHead_];
        rxHead_ = (rxHead_ + 1) & 7;
        --rxCount_;
        return value;
    }

    void writeCtrlByte(bool high, uint8_t value) {
        const uint16_t oldCtrl = ctrl_;

        if (high) {
            ctrl_ = static_cast<uint16_t>(
                (ctrl_ & 0x00FF) |
                (static_cast<uint16_t>(value) << 8));
        } else {
            ctrl_ = static_cast<uint16_t>((ctrl_ & 0xFF00) | value);
        }

        if (!high && (value & 0x40) != 0) { // reset del SIO
            reset();
            return;
        }

        if (!high && (value & 0x10) != 0) { // confirmar ACK/IRQ
            ackLevel_ = false;
            irq_ = false;
        }

        // Los bits de reset y confirmacion son pulsos, no quedan.
        ctrl_ = static_cast<uint16_t>(ctrl_ & ~0x0050u);

        // Si cambia select o slot, la conversacion arranca de cero.
        if (((oldCtrl ^ ctrl_) & 0x2002) != 0) {
            resetTransfer();
        }
    }

    void writeData(uint8_t value) {
        ackLevel_ = false;

        // Sin TX enable y sin select no hay transferencia.
        if ((ctrl_ & 0x0003) != 0x0003) {
            return;
        }

        uint8_t response = 0xFF;
        bool ack = false;
        const bool slot2 = (ctrl_ & 0x2000) != 0;

        if (transferIndex_ == 0) {
            // 01h es el mando del slot 1.
            // 81h seria memory card: todavia no hay tarjeta.
            if (!slot2 && value == 0x01) {
                device_ = Device::Pad;
                ack = true;
            } else {
                device_ = Device::Ignore;
            }
        } else if (device_ == Device::Pad) {
            if (transferIndex_ == 1) {
                if (value == 0x42) { // comando: leer botones
                    response = 0x41; // ID de mando digital
                    ack = true;
                    snapshotButtons_ = buttons_;
                } else {
                    device_ = Device::Ignore;
                }
            } else if (transferIndex_ == 2) {
                response = 0x5A;
                ack = true;
            } else if (transferIndex_ == 3) {
                response = static_cast<uint8_t>(~snapshotButtons_);
                ack = true;
            } else if (transferIndex_ == 4) {
                response = static_cast<uint8_t>(
                    ~(snapshotButtons_ >> 8));
                ack = false; // ultimo byte, sin ACK
            }
        }

        pushRx(response);
        ++transferIndex_;

        if (ack) {
            ackLevel_ = true;
            if ((ctrl_ & 0x1800) != 0) {
                irq_ = true;
                irqEvent_ = true;
            }
        } else if (device_ == Device::Pad &&
                   (ctrl_ & 0x0800) != 0) {
            irq_ = true;
            irqEvent_ = true;
        }
    }

    Device device_ = Device::None;
    std::array<uint8_t, 8> rx_{};
    uint32_t rxHead_ = 0;
    uint32_t rxCount_ = 0;
    uint32_t transferIndex_ = 0;
    uint16_t buttons_ = 0;
    uint16_t snapshotButtons_ = 0;
    uint16_t mode_ = 0;
    uint16_t ctrl_ = 0;
    uint16_t baud_ = 0;
    bool ackLevel_ = false;
    bool irq_ = false;
    bool irqEvent_ = false;
};