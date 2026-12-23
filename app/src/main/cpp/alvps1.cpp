#include <jni.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>
#include "timers.hpp"
#include "dma.hpp"
#include "psxexe.hpp"
#include "sio.hpp"

namespace {

constexpr uint32_t RAM_SIZE = 2 * 1024 * 1024;       // 2 MB
constexpr uint32_t BIOS_SIZE = 512 * 1024;           // 512 KB
constexpr uint32_t SCRATCHPAD_SIZE = 1 * 1024;       // 1 KB

class Gpu {
public:
    static constexpr uint32_t VRAM_WIDTH = 1024;
    static constexpr uint32_t VRAM_HEIGHT = 512;

    Gpu() : vram_(VRAM_WIDTH * VRAM_HEIGHT, 0) {
        reset();
    }

    void reset() {
        clearCommandState();
        gpuRead_ = 0;
        irq_ = false;
        displayDisabled_ = true;
        dmaDirection_ = 0;
        displayX_ = 0;
        displayY_ = 0;
        displayRangeX1_ = 0x200;
        displayRangeX2_ = 0x200 + 256 * 10;
        displayRangeY1_ = 0x10;
        displayRangeY2_ = 0x10 + 240;
        displayMode_ = 0;
        drawMode_ = 0;
        textureWindow_ = 0;
        drawAreaTopLeft_ = 0;
        drawAreaBottomRight_ = 0;
        drawOffset_ = 0;
        maskSetting_ = 0;
        // La VRAM no se borra con el reset.
    }

    uint32_t readGp0() const {
        if (gpuReadIndex_ < gpuReadQueue_.size()) {
            const uint32_t value = gpuReadQueue_[gpuReadIndex_++];
            if (gpuReadIndex_ >= gpuReadQueue_.size()) {
                gpuReadQueue_.clear();
                gpuReadIndex_ = 0;
            }
            return value;
        }
        return gpuRead_;
    }

    uint32_t peekGp0() const {
        if (gpuReadIndex_ < gpuReadQueue_.size()) {
            return gpuReadQueue_[gpuReadIndex_];
        }
        return gpuRead_;
    }

    uint32_t readStatus() const {
        uint32_t status = 0;

        // GP0(E1h): pagina de textura, transparencia,
        // colores, dither y dibujar en pantalla.
        status |= drawMode_ & 0x7FF;
        if ((drawMode_ & 0x800) != 0) {
            status |= 1u << 15; // pagina Y alta de textura
        }

        // GP0(E6h): bits de mascara.
        if ((maskSetting_ & 1) != 0) {
            status |= 1u << 11;
        }
        if ((maskSetting_ & 2) != 0) {
            status |= 1u << 12;
        }

        status |= 1u << 13;

        // GP1(08h): modo de pantalla.
        if ((displayMode_ & 0x40) != 0) {
            status |= 1u << 16; // resolucion horizontal 2
        }
        status |= (displayMode_ & 0x03) << 17;
        if ((displayMode_ & 0x04) != 0) {
            status |= 1u << 19; // resolucion vertical
        }
        if ((displayMode_ & 0x08) != 0) {
            status |= 1u << 20; // PAL
        }
        if ((displayMode_ & 0x10) != 0) {
            status |= 1u << 21; // 24 bits
        }
        if ((displayMode_ & 0x20) != 0) {
            status |= 1u << 22; // entrelazado
        }
        if ((displayMode_ & 0x80) != 0) {
            status |= 1u << 14; // flip horizontal
        }

        if (displayDisabled_) {
            status |= 1u << 23;
        }
        if (irq_) {
            status |= 1u << 24;
        }
        if (dmaRequest()) {
            status |= 1u << 25;
        }

        // Por ahora los comandos se ejecutan al instante.
        status |= 1u << 26; // lista para recibir comando
        if (gpuReadIndex_ < gpuReadQueue_.size()) {
            status |= 1u << 27; // lista para enviar VRAM -> CPU
        }
        status |= 1u << 28; // lista para recibir DMA
        status |= dmaDirection_ << 29;

        return status;
    }

    void writeGp0(uint32_t word) {
        // Datos de una transferencia CPU -> VRAM en curso.
        if (transferWordsRemaining_ != 0) {
            writeCpuToVramWord(word);
            return;
        }

        if (polyline_) {
            handlePolylineWord(word);
            return;
        }

        // Comando de varias palabras en curso.
        if (gp0WordsNeeded_ != 0) {
            gp0Buffer_.push_back(word);
            if (gp0Buffer_.size() >= gp0WordsNeeded_) {
                executeBufferedGp0();
                gp0Buffer_.clear();
                gp0WordsNeeded_ = 0;
            }
            return;
        }

        const uint32_t command = word >> 24;

        if (command == 0x02) { // rellenar rectangulo
            startBuffered(word, 3);
            return;
        }

        if (command == 0x1F) { // pedir interrupcion IRQ1
            irq_ = true;
            return;
        }

        if (command >= 0x20 && command < 0x40) { // poligonos
            const bool textured = (word & (1u << 26)) != 0;
            const bool quad = (word & (1u << 27)) != 0;
            const bool gouraud = (word & (1u << 28)) != 0;
            const uint32_t vertices = quad ? 4 : 3;
            const uint32_t words =
                1 + vertices +
                (gouraud ? vertices - 1 : 0) +
                (textured ? vertices : 0);
            startBuffered(word, words);
            return;
        }

        if (command >= 0x40 && command < 0x60) { // lineas
            const bool polyline = (word & (1u << 27)) != 0;
            const bool gouraud = (word & (1u << 28)) != 0;

            if (polyline) {
                polyline_ = true;
                polylineGouraud_ = gouraud;
                polylineSemi_ = (word & (1u << 25)) != 0;
                polylineExpectColor_ = false;
                polylineHavePrev_ = false;
                polylineNextColor_ = decodeColor(word);
            } else {
                startBuffered(word, gouraud ? 4 : 3);
            }
            return;
        }

        if (command >= 0x60 && command < 0x80) { // rectangulos
            const bool textured = (word & (1u << 26)) != 0;
            const uint32_t size = (word >> 27) & 3;
            const uint32_t words =
                2 + (textured ? 1 : 0) + (size == 0 ? 1 : 0);
            startBuffered(word, words);
            return;
        }

        if (command >= 0x80 && command < 0xA0) {
            // Copia VRAM -> VRAM.
            startBuffered(word, 4);
            return;
        }

        if (command >= 0xA0 && command < 0xE0) {
            // CPU -> VRAM y VRAM -> CPU.
            startBuffered(word, 3);
            return;
        }

        switch (command) {
            case 0xE1: // modo de dibujo
                drawMode_ = word & 0x3FFF;
                break;

            case 0xE2: // ventana de textura
                textureWindow_ = word & 0xFFFFF;
                break;

            case 0xE3: // area de dibujo, arriba izquierda
                drawAreaTopLeft_ = word & 0x7FFFF;
                break;

            case 0xE4: // area de dibujo, abajo derecha
                drawAreaBottomRight_ = word & 0x7FFFF;
                break;

            case 0xE5: // desplazamiento de dibujo
                drawOffset_ = word & 0x3FFFFF;
                break;

            case 0xE6: // bits de mascara
                maskSetting_ = word & 3;
                break;

            default:
                // NOP y sus mirrors: 00h-1Eh, E0h, E7h-FFh.
                break;
        }
    }

    void writeGp1(uint32_t word) {
        const uint32_t command = word >> 24;
        const uint32_t param = word & 0xFFFFFF;

        switch (command) {
            case 0x00: // reset
                reset();
                break;

            case 0x01: // limpiar buffer de comandos
                clearCommandState();
                break;

            case 0x02: // confirmar IRQ1
                irq_ = false;
                break;

            case 0x03: // pantalla on/off
                displayDisabled_ = (param & 1) != 0;
                break;

            case 0x04: // direccion DMA
                dmaDirection_ = param & 3;
                break;

            case 0x05: // inicio del area visible en VRAM
                displayX_ = param & 0x3FF;
                displayY_ = (param >> 10) & 0x1FF;
                break;

            case 0x06: // rango horizontal en pantalla
                displayRangeX1_ = param & 0xFFF;
                displayRangeX2_ = (param >> 12) & 0xFFF;
                break;

            case 0x07: // rango vertical en pantalla
                displayRangeY1_ = param & 0x3FF;
                displayRangeY2_ = (param >> 10) & 0x3FF;
                break;

            case 0x08: // modo de pantalla
                displayMode_ = param & 0xFF;
                break;

            default:
                ++unknownGp1Count_;
                unknownGp1Command_ = command;
                break;
        }
    }

    uint16_t vramPixel(uint32_t x, uint32_t y) const {
        return vram_[(y & 0x1FF) * VRAM_WIDTH + (x & 0x3FF)];
    }

    bool displayDisabled() const {
        return displayDisabled_;
    }

    uint32_t dmaDirection() const {
        return dmaDirection_;
    }

    uint32_t drawMode() const {
        return drawMode_;
    }

    uint32_t maskSetting() const {
        return maskSetting_;
    }

    bool irq() const {
        return irq_;
    }

    uint32_t displayMode() const {
        return displayMode_;
    }

    uint32_t unknownCount() const {
        return unknownGp0Count_ + unknownGp1Count_;
    }
    uint32_t displayWidth() const {
        if ((displayMode_ & 0x40) != 0) {
            return 368;
        }
        switch (displayMode_ & 0x03) {
            case 0: return 256;
            case 1: return 320;
            case 2: return 512;
            default: return 640;
        }
    }

    uint32_t displayHeight() const {
        return (displayMode_ & 0x04) != 0 ? 480 : 240;
    }

    uint32_t displayPixel(uint32_t x, uint32_t y) const {
        if (displayDisabled_) {
            return 0xFF000000;
        }

        const uint16_t pixel =
            vramPixel(displayX_ + x, displayY_ + y);

        const uint32_t r5 = pixel & 0x1F;
        const uint32_t g5 = (pixel >> 5) & 0x1F;
        const uint32_t b5 = (pixel >> 10) & 0x1F;

        const uint32_t r = (r5 << 3) | (r5 >> 2);
        const uint32_t g = (g5 << 3) | (g5 >> 2);
        const uint32_t b = (b5 << 3) | (b5 >> 2);

        return 0xFF000000u | (r << 16) | (g << 8) | b;
    }
	
private:
    struct Color {
        int r = 0;
        int g = 0;
        int b = 0;
    };

    struct Vertex {
        int x = 0;
        int y = 0;
        Color color;
        int u = 0;
        int v = 0;
    };

    struct Texel {
        bool transparent = true;
        Color color;
        bool stp = false;
    };

    void clearCommandState() {
        gp0Buffer_.clear();
        gp0WordsNeeded_ = 0;
        polyline_ = false;
        polylineExpectColor_ = false;
        polylineHavePrev_ = false;
        transferWordsRemaining_ = 0;
        transferPixelIndex_ = 0;
        gpuReadQueue_.clear();
        gpuReadIndex_ = 0;
    }

    void startBuffered(uint32_t word, uint32_t words) {
        gp0Buffer_.clear();
        gp0Buffer_.push_back(word);
        gp0WordsNeeded_ = words;
    }

    bool dmaRequest() const {
        switch (dmaDirection_) {
            case 1: // FIFO no llena
                return true;
            case 2: // FIFO vacia
                return gp0Buffer_.empty() && !polyline_ &&
                       transferWordsRemaining_ == 0;
            case 3: // datos listos en GPUREAD
                return gpuReadIndex_ < gpuReadQueue_.size();
            default:
                return false;
        }
    }

    static int sign11(uint32_t value) {
        value &= 0x7FF;
        return (value & 0x400) != 0
            ? static_cast<int>(value) - 0x800
            : static_cast<int>(value);
    }

    static Color decodeColor(uint32_t word) {
        return {
            static_cast<int>(word & 0xFF),
            static_cast<int>((word >> 8) & 0xFF),
            static_cast<int>((word >> 16) & 0xFF)
        };
    }

    static Vertex decodeVertex(uint32_t word, const Color& color) {
        return {sign11(word), sign11(word >> 16), color};
    }

    int drawOffsetX() const {
        return sign11(drawOffset_);
    }

    int drawOffsetY() const {
        return sign11(drawOffset_ >> 11);
    }

    int drawAreaX1() const {
        return static_cast<int>(drawAreaTopLeft_ & 0x3FF);
    }

    int drawAreaY1() const {
        return static_cast<int>((drawAreaTopLeft_ >> 10) & 0x1FF);
    }

    int drawAreaX2() const {
        return static_cast<int>(drawAreaBottomRight_ & 0x3FF);
    }

    int drawAreaY2() const {
        return static_cast<int>((drawAreaBottomRight_ >> 10) & 0x1FF);
    }

    uint32_t texturePageX() const {
        return (drawMode_ & 0x0F) * 64;
    }

    uint32_t texturePageY() const {
        return ((drawMode_ >> 4) & 1) * 256;
    }

    uint32_t textureDepth() const {
        return (drawMode_ >> 7) & 3;
    }

    static int clampColor(int value) {
        return std::max(0, std::min(255, value));
    }

    int applyDither(int value, int x, int y, bool eligible) const {
        if (!eligible || (drawMode_ & 0x200) == 0) {
            return clampColor(value);
        }

        static const int table[4][4] = {
            {-4, 0, -3, 1},
            {2, -2, 3, -1},
            {-3, 1, -4, 0},
            {3, -1, 2, -2}
        };
        return clampColor(value + table[y & 3][x & 3]);
    }

    int blendComponent(int back5, int front8) const {
        const int back8 = back5 << 3;
        int result = 0;

        switch ((drawMode_ >> 5) & 3) {
            case 0: result = (back8 + front8) / 2; break;
            case 1: result = back8 + front8; break;
            case 2: result = back8 - front8; break;
            default: result = back8 + front8 / 4; break;
        }
        return clampColor(result) >> 3;
    }

    void plotPixel(int x, int y, const Color& color,
                   bool semi, bool ditherEligible,
                   bool maskBit = false) {
        const int px = x + drawOffsetX();
        const int py = y + drawOffsetY();

        if (px < drawAreaX1() || px > drawAreaX2() ||
            py < drawAreaY1() || py > drawAreaY2() ||
            px < 0 || px >= static_cast<int>(VRAM_WIDTH) ||
            py < 0 || py >= static_cast<int>(VRAM_HEIGHT)) {
            return;
        }

        const uint32_t index =
            static_cast<uint32_t>(py) * VRAM_WIDTH +
            static_cast<uint32_t>(px);
        const uint16_t old = vram_[index];

        if ((maskSetting_ & 2) != 0 && (old & 0x8000) != 0) {
            return;
        }

        const int frontR = applyDither(color.r, px, py, ditherEligible);
        const int frontG = applyDither(color.g, px, py, ditherEligible);
        const int frontB = applyDither(color.b, px, py, ditherEligible);

        const int r = semi
            ? blendComponent(old & 0x1F, frontR)
            : frontR >> 3;
        const int g = semi
            ? blendComponent((old >> 5) & 0x1F, frontG)
            : frontG >> 3;
        const int b = semi
            ? blendComponent((old >> 10) & 0x1F, frontB)
            : frontB >> 3;

        vram_[index] = static_cast<uint16_t>(
            r | (g << 5) | (b << 10) |
            (((maskSetting_ & 1) != 0 || maskBit) ? 0x8000 : 0));
    }

    void applyTextureWindow(int& u, int& v) const {
        const int maskX = static_cast<int>(textureWindow_ & 0x1F);
        const int maskY = static_cast<int>((textureWindow_ >> 5) & 0x1F);
        const int offsetX = static_cast<int>((textureWindow_ >> 10) & 0x1F);
        const int offsetY = static_cast<int>((textureWindow_ >> 15) & 0x1F);

        u &= 0xFF;
        v &= 0xFF;
        u = (u & ~(maskX << 3)) | ((offsetX & maskX) << 3);
        v = (v & ~(maskY << 3)) | ((offsetY & maskY) << 3);
        u &= 0xFF;
        v &= 0xFF;
    }

    Texel sampleTexture(int u, int v,
                        uint32_t clutX, uint32_t clutY,
                        uint32_t pageX, uint32_t pageY,
                        uint32_t depth) const {
        applyTextureWindow(u, v);

        uint16_t pixel = 0;

        if (depth == 0) { // 4 bits, 16 colores
            const uint16_t packed = vramPixel(
                pageX + (static_cast<uint32_t>(u) >> 2),
                pageY + static_cast<uint32_t>(v));
            const uint32_t index =
                (packed >> ((u & 3) * 4)) & 0x0F;
            pixel = vramPixel(clutX + index, clutY);
        } else if (depth == 1) { // 8 bits, 256 colores
            const uint16_t packed = vramPixel(
                pageX + (static_cast<uint32_t>(u) >> 1),
                pageY + static_cast<uint32_t>(v));
            const uint32_t index =
                (packed >> ((u & 1) * 8)) & 0xFF;
            pixel = vramPixel(clutX + index, clutY);
        } else { // 15 bits, color directo
            pixel = vramPixel(
                pageX + static_cast<uint32_t>(u),
                pageY + static_cast<uint32_t>(v));
        }

        if (pixel == 0x0000) {
            return Texel{};
        }

        Texel texel;
        texel.transparent = false;
        texel.color = {
            static_cast<int>((pixel & 0x1F) << 3),
            static_cast<int>(((pixel >> 5) & 0x1F) << 3),
            static_cast<int>(((pixel >> 10) & 0x1F) << 3)
        };
        texel.stp = (pixel & 0x8000) != 0;
        return texel;
    }

    static Color modulateColor(const Color& texel,
                               const Color& color) {
        return {
            std::min(255, (texel.r * color.r) >> 7),
            std::min(255, (texel.g * color.g) >> 7),
            std::min(255, (texel.b * color.b) >> 7)
        };
    }

    static bool edgeTooLong(const Vertex& a, const Vertex& b) {
        return std::abs(b.x - a.x) > 1023 ||
               std::abs(b.y - a.y) > 511;
    }

    static int divideRounded(int numerator, int denominator) {
        if (numerator >= 0) {
            return (numerator + denominator / 2) / denominator;
        }
        return -((-numerator + denominator / 2) / denominator);
    }

    void drawLine(const Vertex& a, const Vertex& b, bool semi) {
        if (edgeTooLong(a, b)) {
            return;
        }

        const int dx = b.x - a.x;
        const int dy = b.y - a.y;
        const int steps = std::max(std::abs(dx), std::abs(dy));

        if (steps == 0) {
            plotPixel(a.x, a.y, a.color, semi, true);
            return;
        }

        for (int i = 0; i <= steps; ++i) {
            const int x = a.x + divideRounded(dx * i, steps);
            const int y = a.y + divideRounded(dy * i, steps);
            const Color color{
                (a.color.r * (steps - i) + b.color.r * i) / steps,
                (a.color.g * (steps - i) + b.color.g * i) / steps,
                (a.color.b * (steps - i) + b.color.b * i) / steps
            };
            plotPixel(x, y, color, semi, true);
        }
    }

    static int64_t edgeFunction(const Vertex& a, const Vertex& b,
                                int x, int y) {
        return static_cast<int64_t>(b.x - a.x) * (y - a.y) -
               static_cast<int64_t>(b.y - a.y) * (x - a.x);
    }

    static bool insideEdge(int64_t weight,
                           const Vertex& a, const Vertex& b) {
        if (weight > 0) {
            return true;
        }
        if (weight < 0) {
            return false;
        }
        // Bordes superiores e izquierdos entran;
        // inferiores y derechos quedan afuera.
        const int dx = b.x - a.x;
        const int dy = b.y - a.y;
        return dy < 0 || (dy == 0 && dx > 0);
    }

    void drawTriangle(Vertex a, Vertex b, Vertex c,
                      bool semi, bool gouraud,
                      bool textured, bool raw,
                      uint32_t clutX, uint32_t clutY,
                      uint32_t pageX, uint32_t pageY,
                      uint32_t depth) {
        if (edgeTooLong(a, b) || edgeTooLong(b, c) ||
            edgeTooLong(c, a)) {
            return;
        }

        int64_t area2 =
            static_cast<int64_t>(b.x - a.x) * (c.y - a.y) -
            static_cast<int64_t>(b.y - a.y) * (c.x - a.x);
        if (area2 == 0) {
            return;
        }
        if (area2 < 0) {
            std::swap(b, c);
            area2 = -area2;
        }

        const int minX = std::min(a.x, std::min(b.x, c.x));
        const int maxX = std::max(a.x, std::max(b.x, c.x));
        const int minY = std::min(a.y, std::min(b.y, c.y));
        const int maxY = std::max(a.y, std::max(b.y, c.y));
        const bool ditherEligible = textured ? !raw : gouraud;

        for (int y = minY; y <= maxY; ++y) {
            for (int x = minX; x <= maxX; ++x) {
                const int64_t w0 = edgeFunction(b, c, x, y);
                const int64_t w1 = edgeFunction(c, a, x, y);
                const int64_t w2 = edgeFunction(a, b, x, y);

                if (!insideEdge(w0, b, c) ||
                    !insideEdge(w1, c, a) ||
                    !insideEdge(w2, a, b)) {
                    continue;
                }

                const Color color{
                    static_cast<int>(
                        (w0 * a.color.r + w1 * b.color.r +
                         w2 * c.color.r) / area2),
                    static_cast<int>(
                        (w0 * a.color.g + w1 * b.color.g +
                         w2 * c.color.g) / area2),
                    static_cast<int>(
                        (w0 * a.color.b + w1 * b.color.b +
                         w2 * c.color.b) / area2)
                };

                if (!textured) {
                    plotPixel(x, y, color, semi, ditherEligible);
                    continue;
                }

                const int u = static_cast<int>(
                    (w0 * a.u + w1 * b.u + w2 * c.u) / area2);
                const int v = static_cast<int>(
                    (w0 * a.v + w1 * b.v + w2 * c.v) / area2);

                const Texel texel = sampleTexture(
                    u, v, clutX, clutY, pageX, pageY, depth);
                if (texel.transparent) {
                    continue;
                }

                const Color finalColor = raw
                    ? texel.color
                    : modulateColor(texel.color, color);
                plotPixel(x, y, finalColor,
                          semi && texel.stp,
                          ditherEligible, texel.stp);
            }
        }
    }

    void drawPolygon() {
        const uint32_t word = gp0Buffer_[0];
        const bool raw = (word & (1u << 24)) != 0;
        const bool semi = (word & (1u << 25)) != 0;
        const bool textured = (word & (1u << 26)) != 0;
        const bool quad = (word & (1u << 27)) != 0;
        const bool gouraud = (word & (1u << 28)) != 0;

        const Color firstColor = decodeColor(word);
        const uint32_t count = quad ? 4 : 3;
        Vertex vertices[4];
        uint32_t index = 1;

        uint32_t clutX = 0;
        uint32_t clutY = 0;
        uint32_t pageX = texturePageX();
        uint32_t pageY = texturePageY();
        uint32_t depth = textureDepth();

        for (uint32_t i = 0; i < count; ++i) {
            Color color = firstColor;
            if (gouraud && i != 0) {
                color = decodeColor(gp0Buffer_[index++]);
            }
            vertices[i] = decodeVertex(gp0Buffer_[index++], color);

            if (textured) {
                const uint32_t uvWord = gp0Buffer_[index++];
                vertices[i].u = static_cast<int>(uvWord & 0xFF);
                vertices[i].v = static_cast<int>((uvWord >> 8) & 0xFF);

                if (i == 0) {
                    // La primera UV trae la posicion del CLUT.
                    clutX = ((uvWord >> 16) & 0x3F) * 16;
                    clutY = (uvWord >> 22) & 0x1FF;
                } else if (i == 1) {
                    // La segunda UV trae la pagina de textura.
                    const uint32_t pageWord = uvWord >> 16;
                    pageX = (pageWord & 0x0F) * 64;
                    pageY = ((pageWord >> 4) & 1) * 256;
                    depth = (pageWord >> 7) & 3;
                    drawMode_ =
                        (drawMode_ & ~0x1FFu) | (pageWord & 0x1FFu);
                }
            }
        }

        drawTriangle(vertices[0], vertices[1], vertices[2],
                     semi, gouraud, textured, raw,
                     clutX, clutY, pageX, pageY, depth);
        if (quad) {
            drawTriangle(vertices[1], vertices[2], vertices[3],
                         semi, gouraud, textured, raw,
                         clutX, clutY, pageX, pageY, depth);
        }
    }

    void drawLineCommand() {
        const uint32_t word = gp0Buffer_[0];
        const bool semi = (word & (1u << 25)) != 0;
        const bool gouraud = (word & (1u << 28)) != 0;
        const Color firstColor = decodeColor(word);
        const Vertex a = decodeVertex(gp0Buffer_[1], firstColor);
        const Color secondColor = gouraud
            ? decodeColor(gp0Buffer_[2])
            : firstColor;
        const Vertex b = decodeVertex(
            gp0Buffer_[gouraud ? 3 : 2], secondColor);
        drawLine(a, b, semi);
    }

    static bool isPolylineTerminator(uint32_t word) {
        return (word & 0xF000F000u) == 0x50005000u;
    }

    void handlePolylineWord(uint32_t word) {
        if (polylineExpectColor_) {
            if (isPolylineTerminator(word)) {
                polyline_ = false;
                return;
            }
            polylineNextColor_ = decodeColor(word);
            polylineExpectColor_ = false;
            return;
        }

        if (!polylineGouraud_ && isPolylineTerminator(word)) {
            polyline_ = false;
            return;
        }

        const Vertex vertex = decodeVertex(word, polylineNextColor_);
        if (polylineHavePrev_) {
            drawLine(polylinePrev_, vertex, polylineSemi_);
        }
        polylinePrev_ = vertex;
        polylineHavePrev_ = true;

        if (polylineGouraud_) {
            polylineExpectColor_ = true;
        }
    }

    void drawRectangle() {
        const uint32_t word = gp0Buffer_[0];
        const bool raw = (word & (1u << 24)) != 0;
        const bool semi = (word & (1u << 25)) != 0;
        const bool textured = (word & (1u << 26)) != 0;
        const uint32_t size = (word >> 27) & 3;

        const Vertex vertex =
            decodeVertex(gp0Buffer_[1], decodeColor(word));

        uint32_t index = 2;
        int u0 = 0;
        int v0 = 0;
        uint32_t clutX = 0;
        uint32_t clutY = 0;

        if (textured) {
            const uint32_t uvWord = gp0Buffer_[index++];
            u0 = static_cast<int>(uvWord & 0xFF);
            v0 = static_cast<int>((uvWord >> 8) & 0xFF);
            clutX = ((uvWord >> 16) & 0x3F) * 16;
            clutY = (uvWord >> 22) & 0x1FF;
        }

        int width = 0;
        int height = 0;

        if (size == 0) {
            width = static_cast<int>(gp0Buffer_[index] & 0x3FF);
            height = static_cast<int>((gp0Buffer_[index] >> 16) & 0x1FF);
        } else if (size == 1) {
            width = 1;
            height = 1;
        } else if (size == 2) {
            width = 8;
            height = 8;
        } else {
            width = 16;
            height = 16;
        }

        const bool flipX = (drawMode_ & 0x1000) != 0;
        const bool flipY = (drawMode_ & 0x2000) != 0;

        for (int row = 0; row < height; ++row) {
            for (int col = 0; col < width; ++col) {
                if (!textured) {
                    plotPixel(vertex.x + col, vertex.y + row,
                              vertex.color, semi, false);
                    continue;
                }

                const int u = flipX
                    ? u0 + width - 1 - col
                    : u0 + col;
                const int v = flipY
                    ? v0 + height - 1 - row
                    : v0 + row;

                const Texel texel = sampleTexture(
                    u, v, clutX, clutY,
                    texturePageX(), texturePageY(),
                    textureDepth());
                if (texel.transparent) {
                    continue;
                }

                const Color color = raw
                    ? texel.color
                    : modulateColor(texel.color, vertex.color);
                plotPixel(vertex.x + col, vertex.y + row,
                          color, semi && texel.stp,
                          !raw, texel.stp);
            }
        }
    }

    static uint32_t transferWidth(uint32_t sizeWord) {
        const uint32_t width = sizeWord & 0x3FF;
        return width == 0 ? VRAM_WIDTH : width;
    }

    static uint32_t transferHeight(uint32_t sizeWord) {
        const uint32_t height = (sizeWord >> 16) & 0x1FF;
        return height == 0 ? VRAM_HEIGHT : height;
    }

    void startCpuToVram(uint32_t posWord, uint32_t sizeWord) {
        transferDstX_ = posWord & 0x3FF;
        transferDstY_ = (posWord >> 16) & 0x1FF;
        transferWidth_ = transferWidth(sizeWord);
        transferHeight_ = transferHeight(sizeWord);
        transferPixelIndex_ = 0;
        transferWordsRemaining_ =
            (transferWidth_ * transferHeight_ + 1) / 2;
    }

    void writeCpuToVramWord(uint32_t word) {
        const uint32_t total = transferWidth_ * transferHeight_;

        for (uint32_t half = 0; half < 2; ++half) {
            if (transferPixelIndex_ >= total) {
                break;
            }

            const uint32_t px =
                (transferDstX_ +
                 (transferPixelIndex_ % transferWidth_)) & 0x3FF;
            const uint32_t py =
                (transferDstY_ +
                 (transferPixelIndex_ / transferWidth_)) & 0x1FF;
            const uint16_t pixel = static_cast<uint16_t>(
                half == 0 ? word : (word >> 16));

            const uint32_t index = py * VRAM_WIDTH + px;
            const uint16_t old = vram_[index];

            // Mega GPU 3: GP0(E6h) tambien manda en la subida.
            // Bit 1 protege el destino si ya tiene mascara.
            // Bit 0 fuerza la mascara en el pixel escrito.
            if ((maskSetting_ & 2) == 0 || (old & 0x8000) == 0) {
                vram_[index] = static_cast<uint16_t>(
                    pixel |
                    ((maskSetting_ & 1) != 0 ? 0x8000 : 0));
            }
            ++transferPixelIndex_;
        }

        if (transferWordsRemaining_ != 0) {
            --transferWordsRemaining_;
        }
    }

    void startVramToCpu(uint32_t posWord, uint32_t sizeWord) {
        const uint32_t srcX = posWord & 0x3FF;
        const uint32_t srcY = (posWord >> 16) & 0x1FF;
        const uint32_t width = transferWidth(sizeWord);
        const uint32_t height = transferHeight(sizeWord);
        const uint32_t total = width * height;

        gpuReadQueue_.clear();
        gpuReadIndex_ = 0;
        gpuReadQueue_.reserve((total + 1) / 2);

        for (uint32_t i = 0; i < total; i += 2) {
            const uint32_t low = vramPixel(
                srcX + (i % width), srcY + (i / width));
            uint32_t high = 0;
            if (i + 1 < total) {
                high = vramPixel(
                    srcX + ((i + 1) % width),
                    srcY + ((i + 1) / width));
            }
            gpuReadQueue_.push_back(low | (high << 16));
        }
    }

    void copyVramToVram(uint32_t srcWord, uint32_t dstWord,
                        uint32_t sizeWord) {
        const uint32_t srcX = srcWord & 0x3FF;
        const uint32_t srcY = (srcWord >> 16) & 0x1FF;
        const uint32_t dstX = dstWord & 0x3FF;
        const uint32_t dstY = (dstWord >> 16) & 0x1FF;
        const uint32_t width = transferWidth(sizeWord);
        const uint32_t height = transferHeight(sizeWord);

        // Foto previa: si origen y destino se pisan,
        // la copia no se embarra.
        std::vector<uint16_t> pixels;
        pixels.reserve(width * height);

        for (uint32_t row = 0; row < height; ++row) {
            for (uint32_t col = 0; col < width; ++col) {
                pixels.push_back(vramPixel(srcX + col, srcY + row));
            }
        }

        uint32_t index = 0;
        for (uint32_t row = 0; row < height; ++row) {
            for (uint32_t col = 0; col < width; ++col) {
                const uint32_t px = (dstX + col) & 0x3FF;
                const uint32_t py = (dstY + row) & 0x1FF;
                const uint16_t pixel = pixels[index++];

                const uint32_t dstIndex = py * VRAM_WIDTH + px;
                const uint16_t old = vram_[dstIndex];

                // Mega GPU 3: GP0(E6h) tambien manda en la copia.
                if ((maskSetting_ & 2) == 0 ||
                    (old & 0x8000) == 0) {
                    vram_[dstIndex] = static_cast<uint16_t>(
                        pixel |
                        ((maskSetting_ & 1) != 0 ? 0x8000 : 0));
                }
            }
        }
    }

    void executeBufferedGp0() {
        const uint32_t command = gp0Buffer_[0] >> 24;

        if (command == 0x02) {
            fillRectangle(gp0Buffer_[0], gp0Buffer_[1], gp0Buffer_[2]);
        } else if (command >= 0x20 && command < 0x40) {
            drawPolygon();
        } else if (command >= 0x40 && command < 0x60) {
            drawLineCommand();
        } else if (command >= 0x60 && command < 0x80) {
            drawRectangle();
        } else if (command >= 0x80 && command < 0xA0) {
            copyVramToVram(gp0Buffer_[1], gp0Buffer_[2],
                           gp0Buffer_[3]);
        } else if (command >= 0xA0 && command < 0xC0) {
            startCpuToVram(gp0Buffer_[1], gp0Buffer_[2]);
        } else if (command >= 0xC0 && command < 0xE0) {
            startVramToCpu(gp0Buffer_[1], gp0Buffer_[2]);
        }
    }

    void fillRectangle(uint32_t colorWord, uint32_t posWord,
                       uint32_t sizeWord) {
        const uint32_t r = colorWord & 0xFF;
        const uint32_t g = (colorWord >> 8) & 0xFF;
        const uint32_t b = (colorWord >> 16) & 0xFF;
        const uint16_t pixel = static_cast<uint16_t>(
            ((b >> 3) << 10) | ((g >> 3) << 5) | (r >> 3));

        // X y el ancho se alinean a multiplos de 16.
        // Ignora area de dibujo, offset y mascara.
        const uint32_t x = (posWord & 0x3FF) & 0x3F0;
        const uint32_t y = (posWord >> 16) & 0x1FF;
        const uint32_t width = ((sizeWord & 0x3FF) + 15) & ~15u;
        const uint32_t height = (sizeWord >> 16) & 0x1FF;

        for (uint32_t row = 0; row < height; ++row) {
            for (uint32_t col = 0; col < width; ++col) {
                const uint32_t px = (x + col) & 0x3FF;
                const uint32_t py = (y + row) & 0x1FF;
                vram_[py * VRAM_WIDTH + px] = pixel;
            }
        }
    }

    std::vector<uint16_t> vram_;
    std::vector<uint32_t> gp0Buffer_;
    uint32_t gp0WordsNeeded_ = 0;
    uint32_t transferWordsRemaining_ = 0;
    uint32_t transferDstX_ = 0;
    uint32_t transferDstY_ = 0;
    uint32_t transferWidth_ = 0;
    uint32_t transferHeight_ = 0;
    uint32_t transferPixelIndex_ = 0;
    mutable std::vector<uint32_t> gpuReadQueue_;
    mutable uint32_t gpuReadIndex_ = 0;
    bool polyline_ = false;
    bool polylineGouraud_ = false;
    bool polylineSemi_ = false;
    bool polylineExpectColor_ = false;
    bool polylineHavePrev_ = false;
    Color polylineNextColor_;
    Vertex polylinePrev_;
    uint32_t gpuRead_ = 0;
    bool irq_ = false;
    bool displayDisabled_ = true;
    uint32_t dmaDirection_ = 0;
    uint32_t displayX_ = 0;
    uint32_t displayY_ = 0;
    uint32_t displayRangeX1_ = 0;
    uint32_t displayRangeX2_ = 0;
    uint32_t displayRangeY1_ = 0;
    uint32_t displayRangeY2_ = 0;
    uint32_t displayMode_ = 0;
    uint32_t drawMode_ = 0;
    uint32_t textureWindow_ = 0;
    uint32_t drawAreaTopLeft_ = 0;
    uint32_t drawAreaBottomRight_ = 0;
    uint32_t drawOffset_ = 0;
    uint32_t maskSetting_ = 0;
    uint32_t unknownGp0Count_ = 0;
    uint32_t unknownGp0Command_ = 0;
    uint32_t unknownGp1Count_ = 0;
    uint32_t unknownGp1Command_ = 0;
};

class Bus {
public:
    // Mega sistema 1: ciclos de CPU por fotograma, aproximados.
    // NTSC 33.8688 MHz / 60, PAL 33.8688 MHz / 50.
    static constexpr uint32_t NTSC_FRAME_CYCLES = 564480;
    static constexpr uint32_t PAL_FRAME_CYCLES = 677376;

    Bus()
        : ram_(RAM_SIZE, 0),
          bios_(BIOS_SIZE, 0),
          scratchpad_(SCRATCHPAD_SIZE, 0) {
    }

    Gpu& gpu() {
        return gpu_;
    }

    const Gpu& gpu() const {
        return gpu_;
    }

    // Mega Pad 1: Kotlin manda los botones por aca.
    void setPadButtons(uint16_t mask) {
        sio_.setButtons(mask);
    }

    void resetSio() {
        sio_.reset();
    }

    // Mega sistema 1: el buzon de interrupciones.
    // Bit 0 VBlank, 1 GPU, 2 CD-ROM, 3 DMA, 4/5/6 timers,
    // 7 pad/memcard, 8 SIO, 9 SPU, 10 lightpen.
    void raiseInterrupt(uint32_t bit) {
        if (bit < 11) {
            interruptStatus_ |= 1u << bit;
            interruptStatus_ &= 0x7FF;
        }
    }

    uint32_t interruptStatus() const {
        return interruptStatus_;
    }

    uint32_t interruptMask() const {
        return interruptMask_;
    }

    bool irqPending() const {
        return (interruptStatus_ & interruptMask_) != 0;
    }

    uint32_t frameCount() const {
        return frameCount_;
    }

    // El reloj: cada ciclo de CPU acerca el VBlank.
    void tickCpuCycles(uint32_t cycles) {
        frameCycleCounter_ += cycles;
		timers_.tick(cycles, interruptStatus_);
        const uint32_t frameCycles =
            (gpu_.displayMode() & 0x08) != 0
                ? PAL_FRAME_CYCLES
                : NTSC_FRAME_CYCLES;
        while (frameCycleCounter_ >= frameCycles) {
            frameCycleCounter_ -= frameCycles;
            ++frameCount_;
            raiseInterrupt(0); // VBlank
        }
    }

    uint8_t read8(uint32_t address) const {
        const uint32_t physical = address & 0x1FFFFFFF;

        // RAM principal y sus espejos en los primeros 8 MB.
        if (physical < 0x00800000) {
            return ram_[physical & 0x001FFFFF];
        }

        // Scratchpad: existe en KUSEG y KSEG0, no en KSEG1.
        if (address < 0xA0000000 &&
            physical >= 0x1F800000 &&
            physical < 0x1F800000 + SCRATCHPAD_SIZE) {
            return scratchpad_[physical - 0x1F800000];
        }

        // Mega sistema 1: I_STAT en 1F801070h, I_MASK en 1F801074h.
        // Son registros de 16 bits; los bytes altos leen 0.
        if (physical >= 0x1F801070 && physical < 0x1F801078) {
            const uint32_t offset = physical - 0x1F801070;
            if (offset < 2) {
                return static_cast<uint8_t>(
                    interruptStatus_ >> (offset * 8));
            }
            if (offset >= 4 && offset < 6) {
                return static_cast<uint8_t>(
                    interruptMask_ >> ((offset - 4) * 8));
            }
            return 0;
        }
  
          // Mega Pad 1: SIO0, mando y memory card.
        if (physical >= 0x1F801040 && physical < 0x1F801050) {
            return sio_.read8(physical);
        }

        
		if (physical >= 0x1F801080 && physical < 0x1F801100) {
            return dma_.read8(physical);
        }

        if (physical >= 0x1F801100 && physical < 0x1F801130) {
            return timers_.read8(physical);
        }

        // GPU: GP0/GPUREAD y GP1/GPUSTAT.
        if (physical >= 0x1F801810 && physical < 0x1F801818) {
            const uint32_t value = physical < 0x1F801814
                ? gpu_.peekGp0()
                : gpu_.readStatus();
            return static_cast<uint8_t>(
                value >> ((physical & 3) * 8));
        }

        // BIOS ROM.
        if (physical >= 0x1FC00000 &&
            physical < 0x1FC00000 + BIOS_SIZE) {
            return bios_[physical - 0x1FC00000];
        }

        // Hardware todavia no emulado: por ahora devuelve 0.
        return 0;
    }

    void write8(uint32_t address, uint8_t value) {
        const uint32_t physical = address & 0x1FFFFFFF;

        if (physical < 0x00800000) {
            ram_[physical & 0x001FFFFF] = value;
            return;
        }

        if (address < 0xA0000000 &&
            physical >= 0x1F800000 &&
            physical < 0x1F800000 + SCRATCHPAD_SIZE) {
            scratchpad_[physical - 0x1F800000] = value;
            return;
        }

        // Mega sistema 1: escribir I_STAT confirma avisos.
        // Un 0 borra ese bit, un 1 lo deja como esta.
        // I_MASK se escribe normal: 1 deja pasar el aviso.
        if (physical >= 0x1F801070 && physical < 0x1F801078) {
            const uint32_t offset = physical - 0x1F801070;
            if (offset < 2) {
                const uint32_t shift = offset * 8;
                const uint32_t lane = 0xFFu << shift;
                interruptStatus_ &=
                    (static_cast<uint32_t>(value) << shift) | ~lane;
                interruptStatus_ &= 0x7FF;
            } else if (offset >= 4 && offset < 6) {
                const uint32_t shift = (offset - 4) * 8;
                const uint32_t lane = 0xFFu << shift;
                interruptMask_ &= ~lane;
                interruptMask_ |=
                    static_cast<uint32_t>(value) << shift;
                interruptMask_ &= 0x7FF;
            }
            return;
        }
   
           // Mega Pad 1: SIO0, mando y memory card.
        if (physical >= 0x1F801040 && physical < 0x1F801050) {
            sio_.write8(physical, value);
                     if (sio_.takeIrq()) {
                raiseInterrupt(7); // pad / memory card
            }
		    return;
        }

       
	           if (physical >= 0x1F801080 && physical < 0x1F801100) {
            dma_.write8(
                physical, value,
                [this](uint32_t address) {
                    address &= 0x1FFFFC;
                    return static_cast<uint32_t>(ram_[address]) |
                           (static_cast<uint32_t>(ram_[address + 1]) << 8) |
                           (static_cast<uint32_t>(ram_[address + 2]) << 16) |
                           (static_cast<uint32_t>(ram_[address + 3]) << 24);
                },
                [this](uint32_t address, uint32_t word) {
                    address &= 0x1FFFFC;
                    ram_[address] = static_cast<uint8_t>(word);
                    ram_[address + 1] = static_cast<uint8_t>(word >> 8);
                    ram_[address + 2] = static_cast<uint8_t>(word >> 16);
                    ram_[address + 3] = static_cast<uint8_t>(word >> 24);
                },
                [this](uint32_t word) {
                    gpu_.writeGp0(word);
                    updateGpuInterrupt();
                },
                [this]() { return gpu_.readGp0(); },
                [this]() { raiseInterrupt(3); });
            return;
        }
 
		
		if (physical >= 0x1F801100 && physical < 0x1F801130) {
            timers_.write8(physical, value);
            return;
        }

        // La BIOS es ROM: escribir ahi no hace nada.
        // La GPU se escribe de a 32 bits en write32.
        // El hardware todavia no emulado tambien ignora escrituras.
    }

    uint16_t read16(uint32_t address) const {
        return static_cast<uint16_t>(read8(address)) |
               (static_cast<uint16_t>(read8(address + 1)) << 8);
    }

    void write16(uint32_t address, uint16_t value) {
        write8(address, static_cast<uint8_t>(value));
        write8(address + 1, static_cast<uint8_t>(value >> 8));
    }

    uint32_t read32(uint32_t address) const {
        const uint32_t physical = address & 0x1FFFFFFF;

        // La GPU se lee de a 32 bits enteros.
        if (physical == 0x1F801810) {
            return gpu_.readGp0();
        }
        if (physical == 0x1F801814) {
            return gpu_.readStatus();
        }

        return static_cast<uint32_t>(read8(address)) |
               (static_cast<uint32_t>(read8(address + 1)) << 8) |
               (static_cast<uint32_t>(read8(address + 2)) << 16) |
               (static_cast<uint32_t>(read8(address + 3)) << 24);
    }

    void write32(uint32_t address, uint32_t value) {
        const uint32_t physical = address & 0x1FFFFFFF;

        // La GPU se escribe de a 32 bits enteros.
        if (physical == 0x1F801810) {
            gpu_.writeGp0(value);
            updateGpuInterrupt();
            return;
        }
        if (physical == 0x1F801814) {
            gpu_.writeGp1(value);
            updateGpuInterrupt();
            return;
        }

        write8(address, static_cast<uint8_t>(value));
        write8(address + 1, static_cast<uint8_t>(value >> 8));
        write8(address + 2, static_cast<uint8_t>(value >> 16));
        write8(address + 3, static_cast<uint8_t>(value >> 24));
    }

private:
    // Mega sistema 1: la IRQ1 de la GPU deja aviso en el buzon
    // solo cuando sube. Si confirman I_STAT pero no la GPU,
    // no vuelve a avisar hasta que la GPU se confirme y repita.
    void updateGpuInterrupt() {
        const bool current = gpu_.irq();
        if (current && !gpuIrqPrevious_) {
            raiseInterrupt(1); // GPU
        }
        gpuIrqPrevious_ = current;
    }
    mutable PsxTimers timers_;
    mutable PsxSio sio_;
    PsxDma dma_;
    std::vector<uint8_t> ram_;
    std::vector<uint8_t> bios_;
    std::vector<uint8_t> scratchpad_;
    Gpu gpu_;
    uint32_t interruptStatus_ = 0;
    uint32_t interruptMask_ = 0;
    bool gpuIrqPrevious_ = false;
    uint32_t frameCycleCounter_ = 0;
    uint32_t frameCount_ = 0;
};

class Cpu {
public:
    explicit Cpu(Bus& bus) : bus_(bus) {
        regs_.fill(0);
        cop0_.fill(0);
        gteData_.fill(0);
        gteControl_.fill(0);
        cop0_[12] = 0x10900000; // SR al reset
        cop0_[15] = 2;          // PRID
    }

    void step() {
        if (halted_) {
            return;
        }

        // Mega sistema 1: antes de ejecutar, la CPU mira el buzon.
        // Si hay aviso permitido, salta al handler y la instruccion
        // que seguia queda guardada en EPC para despues.
        if (interruptReady()) {
            // La carga anterior ya termino de llegar.
            if (loadDelayReg_ != 0) {
                regs_[loadDelayReg_] = loadDelayValue_;
                loadDelayReg_ = 0;
            }
            exception(0, pc_, delaySlot_);
            ++steps_;
            bus_.tickCpuCycles(1);
            refreshInterruptCause();
            regs_[0] = 0;
            return;
        }

        const uint32_t currentPc = pc_;
        const uint32_t instruction = bus_.read32(currentPc);
        const bool inDelaySlot = delaySlot_;
        delaySlot_ = false;

        pc_ = nextPc_;
        nextPc_ = pc_ + 4;
        ++steps_;

        // Load delay: la carga anterior recien se aplica
        // despues de ejecutar esta instruccion.
        const uint32_t delayedReg = loadDelayReg_;
        const uint32_t delayedValue = loadDelayValue_;
        loadDelayReg_ = 0;
        writtenReg_ = 0;

        const uint32_t opcode = instruction >> 26;
        const uint32_t rs = (instruction >> 21) & 0x1F;
        const uint32_t rt = (instruction >> 16) & 0x1F;
        const uint32_t rd = (instruction >> 11) & 0x1F;
        const uint32_t shamt = (instruction >> 6) & 0x1F;
        const uint32_t funct = instruction & 0x3F;
        const int32_t imm = static_cast<int16_t>(instruction & 0xFFFF);
        const uint32_t immUnsigned = instruction & 0xFFFF;

        switch (opcode) {
            case 0x00: // R-type
                switch (funct) {
                    case 0x00: // SLL, tambien NOP
                        setReg(rd, regs_[rt] << shamt);
                        break;

                    case 0x02: // SRL
                        setReg(rd, regs_[rt] >> shamt);
                        break;

                    case 0x03: // SRA
                        setReg(rd, shiftRightArithmetic(regs_[rt], shamt));
                        break;

                    case 0x04: // SLLV
                        setReg(rd, regs_[rt] << (regs_[rs] & 0x1F));
                        break;

                    case 0x06: // SRLV
                        setReg(rd, regs_[rt] >> (regs_[rs] & 0x1F));
                        break;

                    case 0x07: // SRAV
                        setReg(rd, shiftRightArithmetic(
                            regs_[rt], regs_[rs] & 0x1F));
                        break;

                    case 0x08: // JR
                        nextPc_ = regs_[rs];
                        break;

                    case 0x09: { // JALR
                        const uint32_t target = regs_[rs];
                        setReg(rd, pc_ + 4);
                        nextPc_ = target;
                        break;
                    }

                    case 0x0C: // SYSCALL
                        exception(8, currentPc, inDelaySlot);
                        break;

                    case 0x0D: // BREAK
                        exception(9, currentPc, inDelaySlot);
                        break;

                    case 0x10: // MFHI
                        setReg(rd, hi_);
                        break;

                    case 0x11: // MTHI
                        hi_ = regs_[rs];
                        break;

                    case 0x12: // MFLO
                        setReg(rd, lo_);
                        break;

                    case 0x13: // MTLO
                        lo_ = regs_[rs];
                        break;

                    case 0x18: { // MULT
                        const int64_t result =
                            static_cast<int64_t>(
                                static_cast<int32_t>(regs_[rs])) *
                            static_cast<int64_t>(
                                static_cast<int32_t>(regs_[rt]));
                        lo_ = static_cast<uint32_t>(result);
                        hi_ = static_cast<uint32_t>(result >> 32);
                        break;
                    }

                    case 0x19: { // MULTU
                        const uint64_t result =
                            static_cast<uint64_t>(regs_[rs]) *
                            static_cast<uint64_t>(regs_[rt]);
                        lo_ = static_cast<uint32_t>(result);
                        hi_ = static_cast<uint32_t>(result >> 32);
                        break;
                    }

                    case 0x1A: { // DIV
                        const int32_t dividend =
                            static_cast<int32_t>(regs_[rs]);
                        const int32_t divisor =
                            static_cast<int32_t>(regs_[rt]);

                        if (divisor == 0) {
                            lo_ = dividend < 0 ? 1 : 0xFFFFFFFFu;
                            hi_ = regs_[rs];
                        } else if (regs_[rs] == 0x80000000u &&
                                   regs_[rt] == 0xFFFFFFFFu) {
                            lo_ = 0x80000000u;
                            hi_ = 0;
                        } else {
                            lo_ = static_cast<uint32_t>(
                                dividend / divisor);
                            hi_ = static_cast<uint32_t>(
                                dividend % divisor);
                        }
                        break;
                    }

                    case 0x1B: // DIVU
                        if (regs_[rt] == 0) {
                            lo_ = 0xFFFFFFFFu;
                            hi_ = regs_[rs];
                        } else {
                            lo_ = regs_[rs] / regs_[rt];
                            hi_ = regs_[rs] % regs_[rt];
                        }
                        break;

                    case 0x20: { // ADD
                        const uint32_t result = regs_[rs] + regs_[rt];
                        if (addOverflow(regs_[rs], regs_[rt], result)) {
                            exception(12, currentPc, inDelaySlot);
                        } else {
                            setReg(rd, result);
                        }
                        break;
                    }

                    case 0x21: // ADDU
                        setReg(rd, regs_[rs] + regs_[rt]);
                        break;

                    case 0x22: { // SUB
                        const uint32_t result = regs_[rs] - regs_[rt];
                        if (subOverflow(regs_[rs], regs_[rt], result)) {
                            exception(12, currentPc, inDelaySlot);
                        } else {
                            setReg(rd, result);
                        }
                        break;
                    }
                    case 0x23: setReg(rd, regs_[rs] - regs_[rt]); break; // SUBU
                    case 0x24: setReg(rd, regs_[rs] & regs_[rt]); break; // AND
                    case 0x25: setReg(rd, regs_[rs] | regs_[rt]); break; // OR
                    case 0x26: setReg(rd, regs_[rs] ^ regs_[rt]); break; // XOR
                    case 0x27: setReg(rd, ~(regs_[rs] | regs_[rt])); break; // NOR
                    case 0x2A: // SLT
                        setReg(rd, static_cast<int32_t>(regs_[rs]) <
                                   static_cast<int32_t>(regs_[rt]) ? 1 : 0);
                        break;
                    case 0x2B: setReg(rd, regs_[rs] < regs_[rt] ? 1 : 0); break; // SLTU
                    default: unknown(currentPc, instruction); break;
                }
                break;

            case 0x01: // REGIMM
                switch (rt) {
                    case 0x00: if (static_cast<int32_t>(regs_[rs]) < 0) branch(imm); break;
                    case 0x01: if (static_cast<int32_t>(regs_[rs]) >= 0) branch(imm); break;
                    case 0x10:
                        setReg(31, pc_ + 4);
                        if (static_cast<int32_t>(regs_[rs]) < 0) branch(imm);
                        break;
                    case 0x11:
                        setReg(31, pc_ + 4);
                        if (static_cast<int32_t>(regs_[rs]) >= 0) branch(imm);
                        break;
                    default: unknown(currentPc, instruction); break;
                }
                break;

            case 0x02: nextPc_ = jumpTarget(instruction); break; // J
            case 0x03: setReg(31, pc_ + 4); nextPc_ = jumpTarget(instruction); break; // JAL
            case 0x04: if (regs_[rs] == regs_[rt]) branch(imm); break; // BEQ
            case 0x05: if (regs_[rs] != regs_[rt]) branch(imm); break; // BNE
            case 0x06: if (static_cast<int32_t>(regs_[rs]) <= 0) branch(imm); break; // BLEZ
            case 0x07: if (static_cast<int32_t>(regs_[rs]) > 0) branch(imm); break; // BGTZ
            case 0x08: { // ADDI
                const uint32_t value = static_cast<uint32_t>(imm);
                const uint32_t result = regs_[rs] + value;
                if (addOverflow(regs_[rs], value, result)) exception(12, currentPc, inDelaySlot);
                else setReg(rt, result);
                break;
            }
            case 0x09: setReg(rt, regs_[rs] + static_cast<uint32_t>(imm)); break; // ADDIU
            case 0x0A: setReg(rt, static_cast<int32_t>(regs_[rs]) < imm ? 1 : 0); break; // SLTI
            case 0x0B: setReg(rt, regs_[rs] < static_cast<uint32_t>(imm) ? 1 : 0); break; // SLTIU
            case 0x0C: setReg(rt, regs_[rs] & immUnsigned); break; // ANDI
            case 0x0D: setReg(rt, regs_[rs] | immUnsigned); break; // ORI
            case 0x0E: setReg(rt, regs_[rs] ^ immUnsigned); break; // XORI
            case 0x0F: setReg(rt, immUnsigned << 16); break; // LUI

            case 0x10: // COP0
                if (rs == 0x00) loadReg(rt, cop0_[rd]); // MFC0
                else if (rs == 0x04) writeCop0(rd, regs_[rt]); // MTC0
                else if (rs == 0x10 && funct == 0x10) // RFE
                    cop0_[12] = (cop0_[12] & ~0x0Fu) | ((cop0_[12] >> 2) & 0x0Fu);
                else unknown(currentPc, instruction);
                break;

            case 0x12: // COP2 / GTE
                if ((instruction & 0x02000000u) != 0) executeGteCommand(instruction, currentPc);
                else if (rs == 0x00) loadReg(rt, readGteData(rd)); // MFC2
                else if (rs == 0x02) loadReg(rt, readGteControl(rd)); // CFC2
                else if (rs == 0x04) writeGteData(rd, regs_[rt]); // MTC2
                else if (rs == 0x06) writeGteControl(rd, regs_[rt]); // CTC2
                else unknown(currentPc, instruction);
                break;

            case 0x20: { // LB
                const uint32_t a = regs_[rs] + static_cast<uint32_t>(imm);
                loadReg(rt, static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(bus_.read8(a)))));
                break;
            }
            case 0x21: { // LH
                const uint32_t a = regs_[rs] + static_cast<uint32_t>(imm);
                loadReg(rt, static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(bus_.read16(a)))));
                break;
            }
            case 0x22: { // LWL
                const uint32_t a = regs_[rs] + static_cast<uint32_t>(imm);
                const uint32_t word = bus_.read32(a & ~3u);
                const uint32_t shift = 24 - (a & 3) * 8;
                const uint32_t mask = (1u << shift) - 1;
                const uint32_t base = delayedReg == rt ? delayedValue : regs_[rt];
                loadReg(rt, (base & mask) | (word << shift));
                writtenReg_ = rt;
                break;
            }
            case 0x23: loadReg(rt, bus_.read32(regs_[rs] + static_cast<uint32_t>(imm))); break; // LW
            case 0x24: loadReg(rt, bus_.read8(regs_[rs] + static_cast<uint32_t>(imm))); break; // LBU
            case 0x25: loadReg(rt, bus_.read16(regs_[rs] + static_cast<uint32_t>(imm))); break; // LHU
            case 0x26: { // LWR
                const uint32_t a = regs_[rs] + static_cast<uint32_t>(imm);
                const uint32_t word = bus_.read32(a & ~3u);
                const uint32_t shift = (a & 3) * 8;
                const uint32_t mask = shift == 0 ? 0 : (0xFFFFFFFFu << (32 - shift));
                const uint32_t base = delayedReg == rt ? delayedValue : regs_[rt];
                loadReg(rt, (base & mask) | (word >> shift));
                writtenReg_ = rt;
                break;
            }
            case 0x28: bus_.write8(regs_[rs] + static_cast<uint32_t>(imm), static_cast<uint8_t>(regs_[rt])); break; // SB
            case 0x29: bus_.write16(regs_[rs] + static_cast<uint32_t>(imm), static_cast<uint16_t>(regs_[rt])); break; // SH
            case 0x2A: { // SWL
                const uint32_t a = regs_[rs] + static_cast<uint32_t>(imm);
                const uint32_t aligned = a & ~3u;
                const uint32_t offset = a & 3;
                const uint32_t mask = offset == 3 ? 0 : (0xFFFFFFFFu << ((offset + 1) * 8));
                bus_.write32(aligned, (bus_.read32(aligned) & mask) | (regs_[rt] >> (24 - offset * 8)));
                break;
            }
            case 0x2B: bus_.write32(regs_[rs] + static_cast<uint32_t>(imm), regs_[rt]); break; // SW
            case 0x2E: { // SWR
                const uint32_t a = regs_[rs] + static_cast<uint32_t>(imm);
                const uint32_t aligned = a & ~3u;
                const uint32_t shift = (a & 3) * 8;
                const uint32_t mask = shift == 0 ? 0 : ((1u << shift) - 1);
                bus_.write32(aligned, (bus_.read32(aligned) & mask) | (regs_[rt] << shift));
                break;
            }
            case 0x32: writeGteData(rt, bus_.read32(regs_[rs] + static_cast<uint32_t>(imm))); break; // LWC2
            case 0x3A: bus_.write32(regs_[rs] + static_cast<uint32_t>(imm), readGteData(rt)); break; // SWC2
            default: unknown(currentPc, instruction); break;
        }

        if ((opcode >= 0x01 && opcode <= 0x07) ||
            (opcode == 0x00 && (funct == 0x08 || funct == 0x09))) {
            delaySlot_ = true;
        }
        if (delayedReg != 0 && delayedReg != writtenReg_) regs_[delayedReg] = delayedValue;

        // Mega sistema 1: una instruccion, un ciclo por ahora.
        // Asi el VBlank llega solo mientras la CPU trabaja.
        bus_.tickCpuCycles(1);
        refreshInterruptCause();
        regs_[0] = 0;
    }

    uint32_t reg(uint32_t i) const { return regs_[i]; }
    uint32_t cop0(uint32_t i) const { return cop0_[i]; }
    uint32_t gteData(uint32_t i) const { return readGteData(i); }
    uint32_t gteControl(uint32_t i) const { return readGteControl(i); }
    uint32_t pc() const { return pc_; }
    int steps() const { return steps_; }
    bool halted() const { return halted_; }
    uint32_t unknownPc() const { return unknownPc_; }
    uint32_t unknownInstruction() const { return unknownInstruction_; }

    // Para arrancar codigo en RAM y para los tests.
    void setPc(uint32_t pc) {
        pc_ = pc;
        nextPc_ = pc + 4;
        delaySlot_ = false;
    }
    void setRegister(uint32_t i, uint32_t v) {
        if (i != 0) regs_[i] = v;
        regs_[0] = 0;
    }
    void setCop0Register(uint32_t i, uint32_t v) {
        cop0_[i] = v;
    }

private:
    void setReg(uint32_t i, uint32_t v) { if (i != 0) { regs_[i] = v; writtenReg_ = i; } }
    void loadReg(uint32_t i, uint32_t v) { if (i != 0) { loadDelayReg_ = i; loadDelayValue_ = v; } }

    // Mega sistema 1: Cause bit 10 (IP2) es el cable que une
    // el buzon I_STAT/I_MASK con la CPU.
    void refreshInterruptCause() {
        if (bus_.irqPending()) cop0_[13] |= 0x400;
        else cop0_[13] &= ~0x400u;
    }

    bool interruptReady() {
        refreshInterruptCause();
        const uint32_t pending = (cop0_[13] >> 8) & 0xFF;
        const uint32_t allowed = (cop0_[12] >> 8) & 0xFF;
        return (cop0_[12] & 1) != 0 && (pending & allowed) != 0;
    }

    void writeCop0(uint32_t i, uint32_t v) {
        if (i == 2 || i == 4 || i == 15) return;
        if (i == 13) { cop0_[13] = (cop0_[13] & ~0x300u) | (v & 0x300u); return; }
        cop0_[i] = v;
    }

    static uint32_t signExtend16(uint32_t v) {
        return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFF)));
    }
    static int32_t gteSign16(uint32_t v) { return static_cast<int16_t>(v & 0xFFFF); }
    static uint32_t clampIr(uint32_t v) {
        const int32_t ir = static_cast<int16_t>(v & 0xFFFF) >> 7;
        return ir < 0 ? 0 : (ir > 31 ? 31 : static_cast<uint32_t>(ir));
    }

    uint32_t readGteData(uint32_t i) const {
        switch (i) {
            case 1: case 3: case 5: case 8: case 9: case 10: case 11:
                return signExtend16(gteData_[i]);
            case 7: case 16: case 17: case 18: case 19:
                return gteData_[i] & 0xFFFF;
            case 15: return gteData_[14];
            case 28:
                return ((gteData_[9] >> 7) & 0x1F) |
                       (((gteData_[10] >> 7) & 0x1F) << 5) |
                       (((gteData_[11] >> 7) & 0x1F) << 10);
            case 29:
                return clampIr(gteData_[9]) | (clampIr(gteData_[10]) << 5) |
                       (clampIr(gteData_[11]) << 10);
            case 31: {
                const uint32_t value = gteData_[30];
                const uint32_t sign = value & 0x80000000u;
                uint32_t count = 0, mask = 0x80000000u;
                while (mask != 0 && (value & mask) == sign) { ++count; mask >>= 1; }
                return count;
            }
            default: return gteData_[i];
        }
    }

    void writeGteData(uint32_t i, uint32_t v) {
        switch (i) {
            case 1: case 3: case 5: case 7: case 8: case 9: case 10:
            case 11: case 16: case 17: case 18: case 19:
                gteData_[i] = v & 0xFFFF; break;
            case 15:
                gteData_[12] = gteData_[13]; gteData_[13] = gteData_[14]; gteData_[14] = v; break;
            case 28:
                gteData_[9] = (v & 0x1F) << 7;
                gteData_[10] = ((v >> 5) & 0x1F) << 7;
                gteData_[11] = ((v >> 10) & 0x1F) << 7;
                gteData_[28] = v; break;
            case 29: case 31: break;
            default: gteData_[i] = v; break;
        }
    }

    uint32_t readGteControl(uint32_t i) const {
        switch (i) {
            case 4: case 12: case 20: case 27: case 29: case 30:
                return signExtend16(gteControl_[i]);
            case 26: return gteControl_[i] & 0xFFFF;
            default: return gteControl_[i];
        }
    }

    void writeGteControl(uint32_t i, uint32_t v) {
        switch (i) {
            case 4: case 12: case 20: case 26: case 27: case 29: case 30:
                gteControl_[i] = v & 0xFFFF; break;
            default: gteControl_[i] = v; break;
        }
    }

    int32_t matrixElement(uint32_t matrix, uint32_t i) const {
        if (matrix > 2) return 0;
        const uint32_t base = matrix * 8;
        switch (i) {
            case 0: return gteSign16(gteControl_[base]);
            case 1: return gteSign16(gteControl_[base] >> 16);
            case 2: return gteSign16(gteControl_[base + 1]);
            case 3: return gteSign16(gteControl_[base + 1] >> 16);
            case 4: return gteSign16(gteControl_[base + 2]);
            case 5: return gteSign16(gteControl_[base + 2] >> 16);
            case 6: return gteSign16(gteControl_[base + 3]);
            case 7: return gteSign16(gteControl_[base + 3] >> 16);
            case 8: return gteSign16(gteControl_[base + 4]);
            default: return 0;
        }
    }
    int32_t rotationElement(uint32_t i) const { return matrixElement(0, i); }

    int32_t vectorElement(uint32_t vector, uint32_t i) const {
        if (vector < 3) {
            if (i == 0) return gteSign16(gteData_[vector * 2]);
            if (i == 1) return gteSign16(gteData_[vector * 2] >> 16);
            return gteSign16(gteData_[vector * 2 + 1]);
        }
        return gteSign16(gteData_[9 + i]);
    }

    int32_t translationElement(uint32_t which, uint32_t i) const {
        if (which > 2) return 0;
        const uint32_t base = which == 0 ? 5 : (which == 1 ? 13 : 21);
        return static_cast<int32_t>(gteControl_[base + i]);
    }

    void setGteFlag(uint32_t bit) { gteControl_[31] |= (1u << bit); }
    void finishGteFlag() {
        if ((gteControl_[31] & 0x7FFFF000u) != 0) gteControl_[31] |= 0x80000000u;
    }
    int32_t clampGte(int64_t v, int32_t lo, int32_t hi, uint32_t flag) {
        if (v < lo) { setGteFlag(flag); return lo; }
        if (v > hi) { setGteFlag(flag); return hi; }
        return static_cast<int32_t>(v);
    }
    int32_t clampIrGte(int64_t v, bool lm, uint32_t flag) {
        return clampGte(v, lm ? 0 : -32768, 32767, flag);
    }
    void storeMacGte(uint32_t i, int64_t v, uint32_t posFlag, uint32_t negFlag) {
        if (v > 0x7FFFFFFF) setGteFlag(posFlag);
        else if (v < -0x80000000LL) setGteFlag(negFlag);
        gteData_[i] = static_cast<uint32_t>(v);
    }

    void pushColorGte(int64_t m1, int64_t m2, int64_t m3, uint32_t code) {
        const int32_t r = clampGte(m1 >> 4, 0, 255, 15);
        const int32_t g = clampGte(m2 >> 4, 0, 255, 14);
        const int32_t b = clampGte(m3 >> 4, 0, 255, 13);
        gteData_[20] = gteData_[21];
        gteData_[21] = gteData_[22];
        gteData_[22] = static_cast<uint32_t>(r) |
                       (static_cast<uint32_t>(g) << 8) |
                       (static_cast<uint32_t>(b) << 16) |
                       ((code & 0xFF) << 24);
    }

    void storeColorResult(int64_t m1, int64_t m2, int64_t m3, bool lm, uint32_t code) {
        storeMacGte(25, m1, 30, 21);
        storeMacGte(26, m2, 29, 20);
        storeMacGte(27, m3, 28, 19);
        writeGteData(9, static_cast<uint32_t>(clampIrGte(m1, lm, 18)));
        writeGteData(10, static_cast<uint32_t>(clampIrGte(m2, lm, 17)));
        writeGteData(11, static_cast<uint32_t>(clampIrGte(m3, lm, 16)));
        pushColorGte(m1, m2, m3, code);
    }
    void storeColorArray(const std::array<int64_t, 3>& m, bool lm, uint32_t code) {
        storeColorResult(m[0], m[1], m[2], lm, code);
    }

    int64_t depthCueComponent(int32_t color, int32_t far) const {
        const int32_t ir0 = gteSign16(gteData_[8]);
        return ((static_cast<int64_t>(far) << 12) +
                static_cast<int64_t>(color - far) * ir0) >> 12;
    }
    int32_t farColorComponent(uint32_t i) const {
        return static_cast<int32_t>(gteControl_[21 + i]);
    }
    std::array<int64_t, 3> depthCueMac(const std::array<int64_t, 3>& m) const {
        return {depthCueComponent(static_cast<int32_t>(m[0]), farColorComponent(0)),
                depthCueComponent(static_cast<int32_t>(m[1]), farColorComponent(1)),
                depthCueComponent(static_cast<int32_t>(m[2]), farColorComponent(2))};
    }

    std::array<int64_t, 3> matrixVectorGte(uint32_t matrix, int32_t x, int32_t y,
                                           int32_t z, int shift) const {
        return {(static_cast<int64_t>(matrixElement(matrix, 0)) * x +
                 static_cast<int64_t>(matrixElement(matrix, 1)) * y +
                 static_cast<int64_t>(matrixElement(matrix, 2)) * z) >> shift,
                (static_cast<int64_t>(matrixElement(matrix, 3)) * x +
                 static_cast<int64_t>(matrixElement(matrix, 4)) * y +
                 static_cast<int64_t>(matrixElement(matrix, 5)) * z) >> shift,
                (static_cast<int64_t>(matrixElement(matrix, 6)) * x +
                 static_cast<int64_t>(matrixElement(matrix, 7)) * y +
                 static_cast<int64_t>(matrixElement(matrix, 8)) * z) >> shift};
    }

    std::array<int32_t, 3> clampMacToIr(const std::array<int64_t, 3>& m, bool lm) {
        return {clampIrGte(m[0], lm, 18), clampIrGte(m[1], lm, 17),
                clampIrGte(m[2], lm, 16)};
    }

    std::array<int64_t, 3> colorMatrixStage(const std::array<int32_t, 3>& ir, bool sf) const {
        const int shift = sf ? 12 : 0;
        std::array<int64_t, 3> m = matrixVectorGte(2, ir[0], ir[1], ir[2], 0);
        for (int i = 0; i < 3; ++i) {
            const int64_t bg = static_cast<int64_t>(
                static_cast<int32_t>(gteControl_[13 + i])) << 12;
            m[i] = (bg + m[i]) >> shift;
        }
        return m;
    }

    std::array<int64_t, 3> normalColorStage(uint32_t vector, bool sf, bool lm) {
        const int shift = sf ? 12 : 0;
        const std::array<int64_t, 3> light = matrixVectorGte(
            1, vectorElement(vector, 0), vectorElement(vector, 1),
            vectorElement(vector, 2), shift);
        return colorMatrixStage(clampMacToIr(light, lm), sf);
    }

    std::array<int64_t, 3> multiplyRgbc(const std::array<int32_t, 3>& ir) const {
        const uint32_t rgbc = gteData_[6];
        return {(static_cast<int64_t>((rgbc & 0xFF) << 4) * ir[0]) >> 12,
                (static_cast<int64_t>(((rgbc >> 8) & 0xFF) << 4) * ir[1]) >> 12,
                (static_cast<int64_t>(((rgbc >> 16) & 0xFF) << 4) * ir[2]) >> 12};
    }

    std::array<int32_t, 3> currentIr() const {
        return {gteSign16(gteData_[9]), gteSign16(gteData_[10]), gteSign16(gteData_[11])};
    }

    void transformVertex(int32_t vx, int32_t vy, int32_t vz, bool sf) {
        const int shift = sf ? 12 : 0;
        const int64_t mac1 = ((static_cast<int64_t>(static_cast<int32_t>(gteControl_[5])) << 12) +
            static_cast<int64_t>(rotationElement(0)) * vx +
            static_cast<int64_t>(rotationElement(1)) * vy +
            static_cast<int64_t>(rotationElement(2)) * vz) >> shift;
        const int64_t mac2 = ((static_cast<int64_t>(static_cast<int32_t>(gteControl_[6])) << 12) +
            static_cast<int64_t>(rotationElement(3)) * vx +
            static_cast<int64_t>(rotationElement(4)) * vy +
            static_cast<int64_t>(rotationElement(5)) * vz) >> shift;
        const int64_t mac3 = ((static_cast<int64_t>(static_cast<int32_t>(gteControl_[7])) << 12) +
            static_cast<int64_t>(rotationElement(6)) * vx +
            static_cast<int64_t>(rotationElement(7)) * vy +
            static_cast<int64_t>(rotationElement(8)) * vz) >> shift;

        storeMacGte(25, mac1, 30, 21);
        storeMacGte(26, mac2, 29, 20);
        storeMacGte(27, mac3, 28, 19);
        const int32_t ir1 = clampIrGte(mac1, false, 18);
        const int32_t ir2 = clampIrGte(mac2, false, 17);
        const int32_t ir3 = clampGte(mac3, 0, 32767, 16);
        writeGteData(9, static_cast<uint32_t>(ir1));
        writeGteData(10, static_cast<uint32_t>(ir2));
        writeGteData(11, static_cast<uint32_t>(ir3));

        const int32_t sz3 = clampGte(mac3, 0, 65535, 23);
        gteData_[16] = gteData_[17]; gteData_[17] = gteData_[18];
        gteData_[18] = gteData_[19]; gteData_[19] = static_cast<uint32_t>(sz3);

        const uint32_t h = gteControl_[26] & 0xFFFF;
        uint32_t quotient = 0;
        if (sz3 == 0 || h >= static_cast<uint32_t>(sz3) * 2) {
            quotient = 0x1FFFF; setGteFlag(24);
        } else {
            quotient = (h << 16) / static_cast<uint32_t>(sz3);
        }

        const int64_t screenX = (static_cast<int64_t>(static_cast<int32_t>(gteControl_[24])) +
            static_cast<int64_t>(ir1) * quotient) >> 16;
        const int64_t screenY = (static_cast<int64_t>(static_cast<int32_t>(gteControl_[25])) +
            static_cast<int64_t>(ir2) * quotient) >> 16;
        const int32_t sx = clampGte(screenX, -1024, 1023, 26);
        const int32_t sy = clampGte(screenY, -1024, 1023, 25);

        gteData_[12] = gteData_[13]; gteData_[13] = gteData_[14];
        gteData_[14] = (static_cast<uint32_t>(sy & 0xFFFF) << 16) |
                       static_cast<uint32_t>(sx & 0xFFFF);

        const int64_t mac0 = static_cast<int64_t>(static_cast<int32_t>(gteControl_[28])) +
            static_cast<int64_t>(gteSign16(gteControl_[27])) * quotient;
        storeMacGte(24, mac0, 27, 22);
        writeGteData(8, static_cast<uint32_t>(clampGte(mac0 >> 12, 0, 4096, 12)));
    }

    void executeGteCommand(uint32_t instruction, uint32_t pc) {
        const uint32_t command = instruction & 0x3F;
        const bool sf = ((instruction >> 19) & 1) != 0;
        const bool lm = ((instruction >> 10) & 1) != 0;
        gteControl_[31] = 0;

        switch (command) {
            case 0x01: // RTPS
                transformVertex(vectorElement(0, 0), vectorElement(0, 1), vectorElement(0, 2), sf);
                break;
            case 0x06: { // NCLIP
                const int32_t sx0 = gteSign16(gteData_[12]), sy0 = gteSign16(gteData_[12] >> 16);
                const int32_t sx1 = gteSign16(gteData_[13]), sy1 = gteSign16(gteData_[13] >> 16);
                const int32_t sx2 = gteSign16(gteData_[14]), sy2 = gteSign16(gteData_[14] >> 16);
                storeMacGte(24, static_cast<int64_t>(sx0) * (sy1 - sy2) +
                                static_cast<int64_t>(sx1) * (sy2 - sy0) +
                                static_cast<int64_t>(sx2) * (sy0 - sy1), 27, 22);
                break;
            }
            case 0x0C: { // OP
                const int32_t ir1 = gteSign16(gteData_[9]);
                const int32_t ir2 = gteSign16(gteData_[10]);
                const int32_t ir3 = gteSign16(gteData_[11]);
                const int shift = sf ? 12 : 0;
                const int64_t m1 = (static_cast<int64_t>(ir3) * rotationElement(4) -
                                    static_cast<int64_t>(ir2) * rotationElement(8)) >> shift;
                const int64_t m2 = (static_cast<int64_t>(ir1) * rotationElement(8) -
                                    static_cast<int64_t>(ir3) * rotationElement(0)) >> shift;
                const int64_t m3 = (static_cast<int64_t>(ir2) * rotationElement(0) -
                                    static_cast<int64_t>(ir1) * rotationElement(4)) >> shift;
                storeMacGte(25, m1, 30, 21); storeMacGte(26, m2, 29, 20); storeMacGte(27, m3, 28, 19);
                writeGteData(9, static_cast<uint32_t>(clampIrGte(m1, lm, 18)));
                writeGteData(10, static_cast<uint32_t>(clampIrGte(m2, lm, 17)));
                writeGteData(11, static_cast<uint32_t>(clampIrGte(m3, lm, 16)));
                break;
            }
            case 0x10: { // DPCS
                const uint32_t rgbc = gteData_[6];
                storeColorResult(
                    depthCueComponent(static_cast<int32_t>(rgbc & 0xFF) << 4, farColorComponent(0)),
                    depthCueComponent(static_cast<int32_t>((rgbc >> 8) & 0xFF) << 4, farColorComponent(1)),
                    depthCueComponent(static_cast<int32_t>((rgbc >> 16) & 0xFF) << 4, farColorComponent(2)),
                    lm, rgbc >> 24);
                break;
            }
            case 0x11: // INTPL
                storeColorResult(
                    depthCueComponent(gteSign16(gteData_[9]), farColorComponent(0)),
                    depthCueComponent(gteSign16(gteData_[10]), farColorComponent(1)),
                    depthCueComponent(gteSign16(gteData_[11]), farColorComponent(2)),
                    lm, gteData_[6] >> 24);
                break;
            case 0x12: { // MVMVA
                const uint32_t mx = (instruction >> 17) & 3;
                const uint32_t v = (instruction >> 15) & 3;
                const uint32_t cv = (instruction >> 13) & 3;
                const int shift = sf ? 12 : 0;
                const int32_t vx = vectorElement(v, 0), vy = vectorElement(v, 1), vz = vectorElement(v, 2);
                const int64_t m1 = ((static_cast<int64_t>(translationElement(cv, 0)) << 12) +
                    static_cast<int64_t>(matrixElement(mx, 0)) * vx +
                    static_cast<int64_t>(matrixElement(mx, 1)) * vy +
                    static_cast<int64_t>(matrixElement(mx, 2)) * vz) >> shift;
                const int64_t m2 = ((static_cast<int64_t>(translationElement(cv, 1)) << 12) +
                    static_cast<int64_t>(matrixElement(mx, 3)) * vx +
                    static_cast<int64_t>(matrixElement(mx, 4)) * vy +
                    static_cast<int64_t>(matrixElement(mx, 5)) * vz) >> shift;
                const int64_t m3 = ((static_cast<int64_t>(translationElement(cv, 2)) << 12) +
                    static_cast<int64_t>(matrixElement(mx, 6)) * vx +
                    static_cast<int64_t>(matrixElement(mx, 7)) * vy +
                    static_cast<int64_t>(matrixElement(mx, 8)) * vz) >> shift;
                storeMacGte(25, m1, 30, 21); storeMacGte(26, m2, 29, 20); storeMacGte(27, m3, 28, 19);
                writeGteData(9, static_cast<uint32_t>(clampIrGte(m1, lm, 18)));
                writeGteData(10, static_cast<uint32_t>(clampIrGte(m2, lm, 17)));
                writeGteData(11, static_cast<uint32_t>(clampIrGte(m3, lm, 16)));
                break;
            }
            case 0x13: { // NCDS
                const std::array<int64_t, 3> m = normalColorStage(0, sf, lm);
                storeColorArray(depthCueMac(multiplyRgbc(clampMacToIr(m, lm))), lm, gteData_[6] >> 24);
                break;
            }
            case 0x14: { // CDP
                const std::array<int64_t, 3> m = colorMatrixStage(currentIr(), sf);
                storeColorArray(depthCueMac(multiplyRgbc(clampMacToIr(m, lm))), lm, gteData_[6] >> 24);
                break;
            }
            case 0x16: // NCDT
                for (uint32_t v = 0; v < 3; ++v) {
                    const std::array<int64_t, 3> m = normalColorStage(v, sf, lm);
                    storeColorArray(depthCueMac(multiplyRgbc(clampMacToIr(m, lm))), lm, gteData_[6] >> 24);
                }
                break;
            case 0x1B: { // NCCS
                const std::array<int64_t, 3> m = normalColorStage(0, sf, lm);
                storeColorArray(multiplyRgbc(clampMacToIr(m, lm)), lm, gteData_[6] >> 24);
                break;
            }
            case 0x1C: { // CC
                const std::array<int64_t, 3> m = colorMatrixStage(currentIr(), sf);
                storeColorArray(multiplyRgbc(clampMacToIr(m, lm)), lm, gteData_[6] >> 24);
                break;
            }
            case 0x1E: // NCS
                storeColorArray(normalColorStage(0, sf, lm), lm, gteData_[6] >> 24);
                break;
            case 0x20: // NCT
                for (uint32_t v = 0; v < 3; ++v)
                    storeColorArray(normalColorStage(v, sf, lm), lm, gteData_[6] >> 24);
                break;
            case 0x28: { // SQR
                const int shift = sf ? 12 : 0;
                const int64_t m1 = (static_cast<int64_t>(gteSign16(gteData_[9])) * gteSign16(gteData_[9])) >> shift;
                const int64_t m2 = (static_cast<int64_t>(gteSign16(gteData_[10])) * gteSign16(gteData_[10])) >> shift;
                const int64_t m3 = (static_cast<int64_t>(gteSign16(gteData_[11])) * gteSign16(gteData_[11])) >> shift;
                storeMacGte(25, m1, 30, 21); storeMacGte(26, m2, 29, 20); storeMacGte(27, m3, 28, 19);
                writeGteData(9, static_cast<uint32_t>(clampIrGte(m1, lm, 18)));
                writeGteData(10, static_cast<uint32_t>(clampIrGte(m2, lm, 17)));
                writeGteData(11, static_cast<uint32_t>(clampIrGte(m3, lm, 16)));
                break;
            }
            case 0x29: { // DCPL
                const uint32_t rgbc = gteData_[6];
                const int32_t litR = static_cast<int32_t>((static_cast<int64_t>((rgbc & 0xFF) << 4) * gteSign16(gteData_[9])) >> 12);
                const int32_t litG = static_cast<int32_t>((static_cast<int64_t>(((rgbc >> 8) & 0xFF) << 4) * gteSign16(gteData_[10])) >> 12);
                const int32_t litB = static_cast<int32_t>((static_cast<int64_t>(((rgbc >> 16) & 0xFF) << 4) * gteSign16(gteData_[11])) >> 12);
                storeColorResult(depthCueComponent(litR, farColorComponent(0)),
                                 depthCueComponent(litG, farColorComponent(1)),
                                 depthCueComponent(litB, farColorComponent(2)), lm, rgbc >> 24);
                break;
            }
            case 0x2A: { // DPCT
                const uint32_t fifo[3] = {gteData_[20], gteData_[21], gteData_[22]};
                for (int i = 0; i < 3; ++i) {
                    const uint32_t rgb = fifo[i];
                    storeColorResult(
                        depthCueComponent(static_cast<int32_t>(rgb & 0xFF) << 4, farColorComponent(0)),
                        depthCueComponent(static_cast<int32_t>((rgb >> 8) & 0xFF) << 4, farColorComponent(1)),
                        depthCueComponent(static_cast<int32_t>((rgb >> 16) & 0xFF) << 4, farColorComponent(2)),
                        lm, rgb >> 24);
                }
                break;
            }
            case 0x2D: { // AVSZ3
                const int64_t m0 = static_cast<int64_t>(gteSign16(gteControl_[29])) *
                    (static_cast<int64_t>(gteData_[17] & 0xFFFF) +
                     static_cast<int64_t>(gteData_[18] & 0xFFFF) +
                     static_cast<int64_t>(gteData_[19] & 0xFFFF));
                storeMacGte(24, m0, 27, 22);
                writeGteData(7, static_cast<uint32_t>(clampGte(m0 >> 12, 0, 65535, 23)));
                break;
            }
            case 0x2E: { // AVSZ4
                const int64_t m0 = static_cast<int64_t>(gteSign16(gteControl_[30])) *
                    (static_cast<int64_t>(gteData_[16] & 0xFFFF) +
                     static_cast<int64_t>(gteData_[17] & 0xFFFF) +
                     static_cast<int64_t>(gteData_[18] & 0xFFFF) +
                     static_cast<int64_t>(gteData_[19] & 0xFFFF));
                storeMacGte(24, m0, 27, 22);
                writeGteData(7, static_cast<uint32_t>(clampGte(m0 >> 12, 0, 65535, 23)));
                break;
            }
            case 0x30: // RTPT
                transformVertex(vectorElement(0, 0), vectorElement(0, 1), vectorElement(0, 2), sf);
                transformVertex(vectorElement(1, 0), vectorElement(1, 1), vectorElement(1, 2), sf);
                transformVertex(vectorElement(2, 0), vectorElement(2, 1), vectorElement(2, 2), sf);
                break;
            case 0x3D: { // GPF
                const int32_t ir0 = gteSign16(gteData_[8]);
                storeColorResult((static_cast<int64_t>(ir0) * gteSign16(gteData_[9])) >> 12,
                                 (static_cast<int64_t>(ir0) * gteSign16(gteData_[10])) >> 12,
                                 (static_cast<int64_t>(ir0) * gteSign16(gteData_[11])) >> 12,
                                 lm, gteData_[6] >> 24);
                break;
            }
            case 0x3E: { // GPL
                const int32_t ir0 = gteSign16(gteData_[8]);
                storeColorResult(((static_cast<int64_t>(static_cast<int32_t>(gteData_[25])) << 12) +
                                  static_cast<int64_t>(ir0) * gteSign16(gteData_[9])) >> 12,
                                 ((static_cast<int64_t>(static_cast<int32_t>(gteData_[26])) << 12) +
                                  static_cast<int64_t>(ir0) * gteSign16(gteData_[10])) >> 12,
                                 ((static_cast<int64_t>(static_cast<int32_t>(gteData_[27])) << 12) +
                                  static_cast<int64_t>(ir0) * gteSign16(gteData_[11])) >> 12,
                                 lm, gteData_[6] >> 24);
                break;
            }
            case 0x3F: // NCCT
                for (uint32_t v = 0; v < 3; ++v) {
                    const std::array<int64_t, 3> m = normalColorStage(v, sf, lm);
                    storeColorArray(multiplyRgbc(clampMacToIr(m, lm)), lm, gteData_[6] >> 24);
                }
                break;
            default:
                unknown(pc, instruction);
                return;
        }
        finishGteFlag();
    }

    void exception(uint32_t code, uint32_t pc, bool inDelaySlot) {
        cop0_[13] = (cop0_[13] & 0x0000FF00u) | (code << 2) |
                    (inDelaySlot ? 0x80000000u : 0);
        cop0_[14] = inDelaySlot ? pc - 4 : pc;
        cop0_[12] = (cop0_[12] & ~0x3Fu) | ((cop0_[12] & 0x0Fu) << 2);
        const uint32_t vector = (cop0_[12] & 0x00400000u) != 0 ? 0xBFC00180u : 0x80000080u;
        pc_ = vector;
        nextPc_ = vector + 4;
        delaySlot_ = false;
    }

    void branch(int32_t imm) { nextPc_ = pc_ + static_cast<uint32_t>(imm << 2); }
    uint32_t jumpTarget(uint32_t instruction) const {
        return (pc_ & 0xF0000000) | ((instruction & 0x03FFFFFF) << 2);
    }
    static uint32_t shiftRightArithmetic(uint32_t value, uint32_t amount) {
        if (amount == 0) return value;
        uint32_t result = value >> amount;
        if ((value & 0x80000000) != 0) result |= 0xFFFFFFFFu << (32 - amount);
        return result;
    }
    static bool addOverflow(uint32_t a, uint32_t b, uint32_t r) {
        return ((a ^ r) & (b ^ r) & 0x80000000) != 0;
    }
    static bool subOverflow(uint32_t a, uint32_t b, uint32_t r) {
        return ((a ^ b) & (a ^ r) & 0x80000000) != 0;
    }
    void unknown(uint32_t pc, uint32_t instruction) {
        halted_ = true; unknownPc_ = pc; unknownInstruction_ = instruction;
    }

    Bus& bus_;
    std::array<uint32_t, 32> regs_{};
    std::array<uint32_t, 32> cop0_{};
    std::array<uint32_t, 32> gteData_{};
    std::array<uint32_t, 32> gteControl_{};
    uint32_t hi_ = 0, lo_ = 0;
    uint32_t pc_ = 0xBFC00000, nextPc_ = 0xBFC00004;
    uint32_t loadDelayReg_ = 0, loadDelayValue_ = 0, writtenReg_ = 0;
    int steps_ = 0;
    bool halted_ = false, delaySlot_ = false;
    uint32_t unknownPc_ = 0, unknownInstruction_ = 0;
};

bool loadPsxExe(Bus& bus, Cpu& cpu,
                const std::vector<uint8_t>& data,
                std::string* error = nullptr) {
    auto fail = [error](const char* message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };

    if (error != nullptr) {
        error->clear();
    }

    const size_t headerSize =
        static_cast<size_t>(kPsxExeHeaderSize);

    if (data.size() < headerSize) {
        return fail("EXE demasiado chico");
    }

    const char magic[8] = {'P', 'S', '-', 'X', ' ', 'E', 'X', 'E'};
    for (int i = 0; i < 8; ++i) {
        if (data[static_cast<size_t>(i)] !=
            static_cast<uint8_t>(magic[i])) {
            return fail("No es un PS-X EXE");
        }
    }

    auto readHeader32 = [&data](uint32_t offset) {
        return static_cast<uint32_t>(data[offset]) |
               (static_cast<uint32_t>(data[offset + 1]) << 8) |
               (static_cast<uint32_t>(data[offset + 2]) << 16) |
               (static_cast<uint32_t>(data[offset + 3]) << 24);
    };

    const uint32_t pc = readHeader32(0x10);
    const uint32_t gp = readHeader32(0x14);
    const uint32_t destination = readHeader32(0x18);
    const uint32_t size = readHeader32(0x1C);
    const uint32_t bssAddress = readHeader32(0x28);
    const uint32_t bssSize = readHeader32(0x2C);
    const uint32_t stackBase = readHeader32(0x30);
    const uint32_t stackSize = readHeader32(0x34);

    if (size == 0) {
        return fail("EXE sin programa");
    }

    if (data.size() < headerSize + static_cast<size_t>(size)) {
        return fail("EXE cortado");
    }

    auto ramRangeOk = [](uint32_t address, uint32_t bytes) {
        const uint32_t physical = address & 0x1FFFFFFF;
        if (physical >= 0x00800000) {
            return false;
        }
        const uint32_t offset = physical & 0x001FFFFF;
        return static_cast<uint64_t>(offset) + bytes <= RAM_SIZE;
    };

    if (!ramRangeOk(destination, size)) {
        return fail("Destino fuera de RAM");
    }

    if (bssSize != 0 && !ramRangeOk(bssAddress, bssSize)) {
        return fail("BSS fuera de RAM");
    }

    // El programa empieza despues del header de 0x800 bytes.
    for (uint32_t i = 0; i < size; ++i) {
        bus.write8(destination + i, data[headerSize + i]);
    }

    // BSS arranca en cero.
    for (uint32_t i = 0; i < bssSize; ++i) {
        bus.write8(bssAddress + i, 0);
    }

    for (uint32_t i = 1; i < 32; ++i) {
        cpu.setRegister(i, 0);
    }

    uint32_t stack = stackBase + stackSize;
    if (stack == 0) {
        stack = 0x801FFFF0;
    }

    cpu.setRegister(28, gp);    // GP
    cpu.setRegister(29, stack); // SP
    cpu.setRegister(30, stack); // FP
    cpu.setPc(pc);

    return true;
}


std::string hex32(uint32_t value) {
    std::ostringstream out;
    out << "0x" << std::uppercase << std::hex << std::setw(8)
        << std::setfill('0') << value;
    return out.str();
}

std::string runMegaSistema1Test() {
    struct Check {
        int total = 0, passed = 0;
        std::string firstFailure;
        void expect(const char* name, uint32_t expected, uint32_t obtained) {
            ++total;
            if (expected == obtained) ++passed;
            else if (firstFailure.empty()) {
                std::ostringstream out;
                out << "FALLO: " << name << "\nEsperado: " << hex32(expected)
                    << "\nObtenido: " << hex32(obtained);
                firstFailure = out.str();
            }
        }
    } check;

    constexpr uint32_t I_STAT = 0x1F801070;
    constexpr uint32_t I_MASK = 0x1F801074;
    constexpr uint32_t GP0 = 0x1F801810;
    constexpr uint32_t GP1 = 0x1F801814;
    constexpr uint32_t HANDLER = 0x80000080;
    constexpr uint32_t MAIN = 0x80001000;

    auto addiu = [](uint32_t rt, uint32_t rs, uint32_t imm) {
        return 0x24000000u | (rs << 21) | (rt << 16) | (imm & 0xFFFF);
    };
    auto lui = [](uint32_t rt, uint32_t imm) {
        return 0x3C000000u | (rt << 16) | (imm & 0xFFFF);
    };
    auto sw = [](uint32_t rt, uint32_t offset, uint32_t rs) {
        return 0xAC000000u | (rs << 21) | (rt << 16) | (offset & 0xFFFF);
    };
    auto mfc0 = [](uint32_t rt, uint32_t rd) {
        return 0x40000000u | (rt << 16) | (rd << 11);
    };
    auto jr = [](uint32_t rs) { return (rs << 21) | 0x08u; };

    // Handler: confirma I_STAT, vuelve a EPC con RFE en el delay slot.
    auto installHandler = [&](Bus& bus) {
        bus.write32(HANDLER + 0, lui(26, 0x1F80));
        bus.write32(HANDLER + 4, sw(0, 0x1070, 26));
        bus.write32(HANDLER + 8, mfc0(27, 14));
        bus.write32(HANDLER + 12, 0); // NOP por el load delay
        bus.write32(HANDLER + 16, jr(27));
        bus.write32(HANDLER + 20, 0x42000010); // RFE
    };
    auto runHandler = [](Cpu& cpu) {
        for (int i = 0; i < 6; ++i) cpu.step();
    };

    Bus bus;
    check.expect("I_STAT arranca en cero", 0, bus.read16(I_STAT)); // 1
    check.expect("I_MASK arranca en cero", 0, bus.read16(I_MASK)); // 2
    bus.write16(I_MASK, 0x0001);
    check.expect("I_MASK guarda VBlank", 1, bus.read16(I_MASK)); // 3

    bus.tickCpuCycles(Bus::NTSC_FRAME_CYCLES - 1);
    check.expect("todavia no hay VBlank", 0, bus.read16(I_STAT)); // 4
    check.expect("todavia no hay fotograma", 0, bus.frameCount()); // 5
    bus.tickCpuCycles(1);
    check.expect("VBlank deja aviso", 1, bus.read16(I_STAT)); // 6
    check.expect("un fotograma", 1, bus.frameCount()); // 7
    check.expect("aviso permitido pendiente", 1, bus.irqPending() ? 1 : 0); // 8

    bus.write16(I_STAT, 0xFFFF);
    check.expect("escribir unos no confirma", 1, bus.read16(I_STAT)); // 9
    bus.write16(I_STAT, 0xFFFE);
    check.expect("escribir cero confirma VBlank", 0, bus.read16(I_STAT)); // 10

    bus.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
    check.expect("segundo VBlank", 1, bus.read16(I_STAT)); // 11
    bus.write32(I_STAT, 0);
    check.expect("confirmar con 32 bits", 0, bus.read16(I_STAT)); // 12

    bus.write16(I_MASK, 0);
    bus.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
    check.expect("VBlank avisa igual sin mascara", 1, bus.read16(I_STAT)); // 13
    check.expect("sin mascara no pasa", 0, bus.irqPending() ? 1 : 0); // 14
    bus.write16(I_MASK, 1);
    check.expect("al abrir mascara pasa", 1, bus.irqPending() ? 1 : 0); // 15
    bus.write16(I_STAT, 0);

    // PAL tarda mas: con ciclos NTSC todavia no llega.
    bus.write32(GP1, 0x08000008);
    bus.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
    check.expect("PAL todavia no", 0, bus.read16(I_STAT)); // 16
    bus.tickCpuCycles(Bus::PAL_FRAME_CYCLES - Bus::NTSC_FRAME_CYCLES);
    check.expect("PAL llega despues", 1, bus.read16(I_STAT)); // 17
    bus.write16(I_STAT, 0);
    bus.write32(GP1, 0x08000000);

    // IRQ1 de la GPU conectada al buzon.
    bus.write16(I_MASK, 0x0002);
    bus.write32(GP0, 0x1F000000);
    check.expect("GPUSTAT marca IRQ1", 1, (bus.read32(GP1) >> 24) & 1); // 18
    check.expect("IRQ1 deja aviso bit 1", 2, bus.read16(I_STAT)); // 19
    check.expect("IRQ1 pendiente", 1, bus.irqPending() ? 1 : 0); // 20
    bus.write16(I_STAT, 0xFFFD);
    check.expect("confirmar aviso GPU", 0, bus.read16(I_STAT)); // 21
    bus.write32(GP0, 0x1F000000);
    check.expect("IRQ1 ya subida no repite", 0, bus.read16(I_STAT)); // 22
    bus.write32(GP1, 0x02000000);
    check.expect("GP1 confirma IRQ1", 0, (bus.read32(GP1) >> 24) & 1); // 23
    check.expect("confirmar GPU no inventa aviso", 0, bus.read16(I_STAT)); // 24
    bus.write32(GP0, 0x1F000000);
    check.expect("IRQ1 vuelve a avisar", 2, bus.read16(I_STAT)); // 25
    bus.write32(GP1, 0x02000000);
    check.expect("confirmar GPU no borra buzon", 2, bus.read16(I_STAT)); // 26
    bus.write16(I_STAT, 0);

    // Accesos de 8 y 16 bits, bit alto de SPU.
    bus.raiseInterrupt(9);
    check.expect("aviso SPU en 16 bits", 0x0200, bus.read16(I_STAT)); // 27
    check.expect("aviso SPU byte alto", 2, bus.read8(I_STAT + 1)); // 28
    bus.write8(I_STAT + 1, 0);
    check.expect("confirmar byte alto", 0, bus.read16(I_STAT)); // 29
    bus.write16(I_MASK, 0x07FF);
    check.expect("I_MASK todos los bits", 0x07FF, bus.read16(I_MASK)); // 30
    check.expect("I_MASK leido en 32 bits", 0x07FF, bus.read32(I_MASK)); // 31
    bus.write16(I_MASK, 0);

    // La CPU salta al handler y vuelve.
    {
        Bus b; Cpu cpu(b);
        installHandler(b);
        b.write32(MAIN, addiu(8, 8, 1));
        b.write32(MAIN + 4, addiu(9, 9, 1));
        b.write16(I_MASK, 1);
        cpu.setPc(MAIN);
        cpu.setCop0Register(12, 0x401); // IEc + IM2
        b.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
        cpu.step();
        check.expect("CPU salta al handler", HANDLER, cpu.pc()); // 32
        check.expect("EPC guarda main", MAIN, cpu.cop0(14)); // 33
        check.expect("Cause interrupcion IP2", 0x400, cpu.cop0(13)); // 34
        check.expect("SR se corre al entrar", 0x404, cpu.cop0(12)); // 35
        check.expect("main todavia no corrio", 0, cpu.reg(8)); // 36
        runHandler(cpu);
        check.expect("handler vuelve a main", MAIN, cpu.pc()); // 37
        check.expect("handler confirmo I_STAT", 0, b.read16(I_STAT)); // 38
        check.expect("RFE restaura SR", 0x401, cpu.cop0(12)); // 39
        cpu.step();
        check.expect("main corre despues", 1, cpu.reg(8)); // 40
        check.expect("main sigue normal", MAIN + 4, cpu.pc()); // 41
    }

    // Sin mascara, la CPU no salta.
    {
        Bus b; Cpu cpu(b);
        installHandler(b);
        b.write32(MAIN, addiu(8, 8, 1));
        cpu.setPc(MAIN);
        cpu.setCop0Register(12, 0x401);
        b.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
        cpu.step();
        check.expect("sin mascara main corre", 1, cpu.reg(8)); // 42
        check.expect("sin mascara no salta", MAIN + 4, cpu.pc()); // 43
        check.expect("aviso queda en buzon", 1, b.read16(I_STAT)); // 44
    }

    // Con IEc apagado, la CPU no salta.
    {
        Bus b; Cpu cpu(b);
        installHandler(b);
        b.write32(MAIN, addiu(8, 8, 1));
        b.write16(I_MASK, 1);
        cpu.setPc(MAIN);
        cpu.setCop0Register(12, 0x400); // IM2 sin IEc
        b.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
        cpu.step();
        check.expect("sin IEc main corre", 1, cpu.reg(8)); // 45
    }

    // Con IM2 apagado, Cause igual muestra el cable IP2.
    {
        Bus b; Cpu cpu(b);
        installHandler(b);
        b.write32(MAIN, addiu(8, 8, 1));
        b.write16(I_MASK, 1);
        cpu.setPc(MAIN);
        cpu.setCop0Register(12, 0x001); // IEc sin IM2
        b.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
        cpu.step();
        check.expect("sin IM2 main corre", 1, cpu.reg(8)); // 46
        check.expect("Cause muestra IP2 igual", 0x400, cpu.cop0(13)); // 47
    }

    // Interrupcion por software, Cause IP0.
    {
        Bus b; Cpu cpu(b);
        installHandler(b);
        b.write32(MAIN, addiu(8, 8, 1));
        cpu.setPc(MAIN);
        cpu.setCop0Register(12, 0x101); // IEc + IM0
        cpu.setCop0Register(13, 0x100); // IP0
        cpu.step();
        check.expect("software salta al handler", HANDLER, cpu.pc()); // 48
        check.expect("software guarda EPC", MAIN, cpu.cop0(14)); // 49
    }

    // Interrupcion justo antes del delay slot.
    {
        Bus b; Cpu cpu(b);
        installHandler(b);
        const uint32_t branchPc = 0x80002000;
        b.write32(branchPc, 0x10000001); // BEQ zero, zero, +1
        b.write32(branchPc + 4, addiu(8, 8, 1));
        b.write32(branchPc + 8, addiu(9, 9, 1));
        b.write16(I_MASK, 1);
        cpu.setPc(branchPc);
        cpu.setCop0Register(12, 0x401);
        cpu.step();
        check.expect("branch va al delay slot", branchPc + 4, cpu.pc()); // 50
        b.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
        cpu.step();
        check.expect("delay slot salta al handler", HANDLER, cpu.pc()); // 51
        check.expect("EPC apunta al branch", branchPc, cpu.cop0(14)); // 52
        check.expect("Cause marca delay slot", 0x80000400, cpu.cop0(13)); // 53
        check.expect("delay slot todavia no corrio", 0, cpu.reg(8)); // 54
        runHandler(cpu);
        check.expect("vuelve al branch", branchPc, cpu.pc()); // 55
        cpu.step();
        cpu.step();
        check.expect("delay slot corre una vez", 1, cpu.reg(8)); // 56
        check.expect("despues va al destino", branchPc + 8, cpu.pc()); // 57
        cpu.step();
        check.expect("destino corre", 1, cpu.reg(9)); // 58
    }

    // Interrupcion con una carga en load delay.
    {
        Bus b; Cpu cpu(b);
        installHandler(b);
        b.write32(0x80003000, 0x12345678);
        b.write32(MAIN, 0x8C083000); // LW t0, 0x3000(zero)
        b.write32(MAIN + 4, addiu(9, 9, 1));
        b.write16(I_MASK, 1);
        cpu.setPc(MAIN);
        cpu.setCop0Register(12, 0x401);
        cpu.step();
        check.expect("carga en load delay", 0, cpu.reg(8)); // 59
        b.tickCpuCycles(Bus::NTSC_FRAME_CYCLES);
        cpu.step();
        check.expect("carga llega al interrumpir", 0x12345678, cpu.reg(8)); // 60
        check.expect("EPC despues de la carga", MAIN + 4, cpu.cop0(14)); // 61
        runHandler(cpu);
        check.expect("vuelve despues de la carga", MAIN + 4, cpu.pc()); // 62
        cpu.step();
        check.expect("siguiente instruccion corre", 1, cpu.reg(9)); // 63
        check.expect("carga no se pisa", 0x12345678, cpu.reg(8)); // 64
    }

    // El VBlank llega solo mientras la CPU trabaja.
    {
        Bus b; Cpu cpu(b);
        b.write32(MAIN, addiu(8, 8, 1));
        b.write32(MAIN + 4, 0x08000400); // J MAIN
        b.write32(MAIN + 8, 0); // NOP delay slot
        b.write16(I_MASK, 1);
        cpu.setPc(MAIN);
        cpu.setCop0Register(12, 0);
        b.tickCpuCycles(Bus::NTSC_FRAME_CYCLES - 3);
        cpu.step();
        cpu.step();
        cpu.step();
        check.expect("VBlank llega trabajando", 1, b.read16(I_STAT)); // 65
        check.expect("fotograma trabajando", 1, b.frameCount()); // 66
        check.expect("bucle corrio una vez", 1, cpu.reg(8)); // 67
        check.expect("bucle vuelve a main", MAIN, cpu.pc()); // 68
    }

    check.expect("desconocidos cero", 0, bus.gpu().unknownCount()); // 69

    // Mega sistema 2: los 3 timers.
    constexpr uint32_t T0 = 0x1F801100;
    constexpr uint32_t T1 = 0x1F801110;
    constexpr uint32_t T2 = 0x1F801120;

    {
        Bus t;
        check.expect("timer0 contador cero", 0, t.read16(T0)); // 70
        check.expect("timer0 objetivo cero", 0, t.read16(T0 + 8)); // 71
        check.expect("timer1 contador cero", 0, t.read16(T1)); // 72
        check.expect("timer2 objetivo cero", 0, t.read16(T2 + 8)); // 73
        t.write16(T0, 0x1234);
        check.expect("timer0 guarda contador", 0x1234, t.read16(T0)); // 74
        t.write16(T0 + 8, 0x00FF);
        check.expect("timer0 guarda objetivo", 0x00FF, t.read16(T0 + 8)); // 75
        t.write8(T0 + 1, 0xAB);
        check.expect("timer0 byte alto contador", 0xAB34, t.read16(T0)); // 76
        t.write8(T0 + 8, 0x34);
        check.expect("timer0 byte bajo objetivo", 0x0034, t.read16(T0 + 8)); // 77
        check.expect("timer0 lee byte bajo", 0x34, t.read8(T0)); // 78
        check.expect("timer0 lee byte alto", 0xAB, t.read8(T0 + 1)); // 79
        t.write16(T1, 0xBEEF);
        check.expect("timer1 guarda contador", 0xBEEF, t.read16(T1)); // 80
        t.write16(T2 + 8, 0xCAFE);
        check.expect("timer2 guarda objetivo", 0xCAFE, t.read16(T2 + 8)); // 81
        check.expect("timer registro vacio cero", 0, t.read16(T0 + 0xC)); // 82
    }

    {
        Bus t;
        t.write16(T0 + 4, 0);
        t.write16(T1 + 4, 0);
        t.write16(T2 + 4, 0);
        t.write16(T0, 10);
        t.write16(T1, 10);
        t.write16(T2, 10);
        t.tickCpuCycles(1);
        check.expect("timer0 cuenta sistema", 11, t.read16(T0)); // 83
        check.expect("timer1 cuenta sistema", 11, t.read16(T1)); // 84
        check.expect("timer2 cuenta sistema", 11, t.read16(T2)); // 85
        t.tickCpuCycles(9);
        check.expect("timer0 cuenta nueve mas", 20, t.read16(T0)); // 86
        check.expect("timer1 cuenta nueve mas", 20, t.read16(T1)); // 87
        check.expect("timer2 cuenta nueve mas", 20, t.read16(T2)); // 88
        t.write16(T0, 0xFFFE);
        t.tickCpuCycles(1);
        check.expect("timer0 llega a FFFF", 0xFFFF, t.read16(T0)); // 89
        t.tickCpuCycles(1);
        check.expect("timer0 da la vuelta", 0, t.read16(T0)); // 90
        check.expect("timer0 marca overflow", 0x1400, t.read16(T0 + 4)); // 91
        check.expect("timer0 limpia overflow al leer", 0x0400, t.read16(T0 + 4)); // 92
    }

    {
        Bus t;
        t.write16(T0 + 8, 5);
        t.write16(T0 + 4, 0x0058);
        t.tickCpuCycles(4);
        check.expect("timer0 casi objetivo", 4, t.read16(T0)); // 93
        check.expect("timer0 todavia sin aviso", 0, t.read16(I_STAT)); // 94
        t.tickCpuCycles(1);
        check.expect("timer0 reinicia en objetivo", 0, t.read16(T0)); // 95
        check.expect("timer0 avisa bit 4", 0x0010, t.read16(I_STAT)); // 96
        check.expect("timer0 marca objetivo", 0x0858, t.read16(T0 + 4)); // 97
        check.expect("timer0 limpia objetivo al leer", 0x0458, t.read16(T0 + 4)); // 98
        t.write16(I_STAT, 0xFFEF);
        t.tickCpuCycles(5);
        check.expect("timer0 repite aviso", 0x0010, t.read16(I_STAT)); // 99
        check.expect("timer0 repite reinicio", 0, t.read16(T0)); // 100
    }

    {
        Bus t;
        t.write16(T1 + 8, 3);
        t.write16(T1 + 4, 0x0018);
        t.tickCpuCycles(3);
        check.expect("timer1 avisa bit 5", 0x0020, t.read16(I_STAT)); // 101
        t.write16(I_STAT, 0xFFDF);
        t.tickCpuCycles(3);
        check.expect("timer1 una sola vez no repite", 0, t.read16(I_STAT)); // 102
        check.expect("timer1 igual reinicia", 0, t.read16(T1)); // 103
    }

    {
        Bus t;
        t.write16(T2 + 4, 0x0060);
        t.write16(T2, 0xFFFE);
        t.tickCpuCycles(1);
        check.expect("timer2 llega a FFFF", 0xFFFF, t.read16(T2)); // 104
        check.expect("timer2 todavia sin aviso", 0, t.read16(I_STAT)); // 105
        t.tickCpuCycles(1);
        check.expect("timer2 da la vuelta", 0, t.read16(T2)); // 106
        check.expect("timer2 avisa bit 6", 0x0040, t.read16(I_STAT)); // 107
        check.expect("timer2 marca overflow", 0x1060, t.read16(T2 + 4)); // 108
        check.expect("timer2 limpia overflow al leer", 0x0460, t.read16(T2 + 4)); // 109
    }

    {
        Bus t;
        t.write16(T0 + 8, 2);
        t.write16(T0 + 4, 0x0008);
        t.tickCpuCycles(2);
        check.expect("timer0 reinicia sin aviso", 0, t.read16(T0)); // 110
        check.expect("timer0 sin IRQ no avisa", 0, t.read16(I_STAT)); // 111
        check.expect("timer0 marca objetivo igual", 0x0C08, t.read16(T0 + 4)); // 112
    }

    {
        Bus t;
        t.write16(T0 + 8, 2);
        t.write16(T0 + 4, 0x0050);
        t.tickCpuCycles(2);
        check.expect("timer0 no reinicia si no se pide", 2, t.read16(T0)); // 113
        check.expect("timer0 avisa sin reiniciar", 0x0010, t.read16(I_STAT)); // 114
        t.tickCpuCycles(1);
        check.expect("timer0 sigue despues del objetivo", 3, t.read16(T0)); // 115
    }

    {
        Bus t;
        t.write16(T2 + 4, 0x0200);
        t.tickCpuCycles(7);
        check.expect("timer2 dividido por 8 espera", 0, t.read16(T2)); // 116
        t.tickCpuCycles(1);
        check.expect("timer2 dividido por 8 cuenta", 1, t.read16(T2)); // 117
        t.tickCpuCycles(8);
        check.expect("timer2 dividido por 8 otra vez", 2, t.read16(T2)); // 118
    }

    {
        Bus t;
        t.write16(T0, 123);
        t.write16(T0 + 4, 0);
        check.expect("escribir modo reinicia contador", 0, t.read16(T0)); // 119
        t.write16(T0 + 8, 1);
        t.write16(T0 + 4, 0x0008);
        t.tickCpuCycles(1);
        t.write16(T0 + 4, 0);
        check.expect("escribir modo limpia marcas", 0x0400, t.read16(T0 + 4)); // 120
        t.write16(T0, 77);
        t.write16(T0 + 8, 99);
        check.expect("escribir objetivo no reinicia", 77, t.read16(T0)); // 121
        check.expect("objetivo nuevo guardado", 99, t.read16(T0 + 8)); // 122
    }

    {
        Bus t;
        t.write16(I_MASK, 0x0010);
        t.write16(T0 + 8, 1);
        t.write16(T0 + 4, 0x0058);
        t.tickCpuCycles(1);
        check.expect("timer0 pasa por mascara", 1, t.irqPending() ? 1 : 0); // 123
        check.expect("timer0 aviso en buzon", 0x0010, t.read16(I_STAT)); // 124
        t.write16(I_MASK, 0);
        check.expect("timer0 sin mascara no pasa", 0, t.irqPending() ? 1 : 0); // 125
    }

    {
        Bus t;
        t.write16(T0 + 8, 2);
        t.write16(T1 + 8, 2);
        t.write16(T2 + 8, 2);
        t.write16(T0 + 4, 0x0058);
        t.write16(T1 + 4, 0x0058);
        t.write16(T2 + 4, 0x0058);
        t.tickCpuCycles(2);
        check.expect("tres timers avisan juntos", 0x0070, t.read16(I_STAT)); // 126
        check.expect("tres timers reinician juntos", 0,
                     t.read16(T0) + t.read16(T1) + t.read16(T2)); // 127
    }

    {
        Bus t;
        t.write8(T0 + 4, 0x58);
        t.write8(T0 + 5, 0);
        check.expect("timer modo por bytes", 0x58, t.read8(T0 + 4)); // 128
        t.write32(T1, 0x12345678);
        check.expect("timer contador por 32 bits", 0x5678, t.read16(T1)); // 129
        t.write32(T1 + 8, 0x9ABCDEF0);
        check.expect("timer objetivo por 32 bits", 0xDEF0, t.read16(T1 + 8)); // 130
    }
        // Mega sistema 3: DMA.
        {
            Bus dmaBus;
            Gpu& dmaGpu = dmaBus.gpu();

            check.expect("DMA DPCR reset", 0x07654321,
                         dmaBus.read32(0x1F8010F0));
            check.expect("DMA DICR reset", 0,
                         dmaBus.read32(0x1F8010F4));

            dmaBus.write32(0x1F801080, 0x00012340);
            check.expect("DMA MADR canal 0", 0x00012340,
                         dmaBus.read32(0x1F801080));

            dmaBus.write32(0x1F801084, 0x00020003);
            check.expect("DMA BCR canal 0", 0x00020003,
                         dmaBus.read32(0x1F801084));

            dmaBus.write32(0x1F801088, 0x00000401);
            check.expect("DMA CHCR canal 0", 0x00000401,
                         dmaBus.read32(0x1F801088));

            // Lista enlazada GPU: relleno rojo y fin.
            dmaBus.write32(0x1000, 0x03001010);
            dmaBus.write32(0x1004, 0x020000FF);
            dmaBus.write32(0x1008, 0x00000000);
            dmaBus.write32(0x100C, 0x00010010);
            dmaBus.write32(0x1010, 0x00FFFFFF);

            dmaBus.write32(0x1F8010A0, 0x00001000);
            dmaBus.write32(0x1F8010A4, 0);
            dmaBus.write32(0x1F8010A8, 0x01000401);

            check.expect("DMA deshabilitado no arranca", 1,
                         (dmaGpu.vramPixel(0, 0) == 0 &&
                          (dmaBus.read32(0x1F8010A8) &
                           (1u << 24)) != 0) ? 1 : 0);

            dmaBus.write32(0x1F8010F0, 0x07654B21);

            check.expect("DMA lista enlazada GPU", 0x001F,
                         dmaGpu.vramPixel(0, 0));
            check.expect("DMA start se apaga", 0,
                         dmaBus.read32(0x1F8010A8) & (1u << 24));
            check.expect("DMA lista termina en FFFFFF", 0x00FFFFFF,
                         dmaBus.read32(0x1F8010A0));
            check.expect("DMA sin aviso si DICR no habilita", 0,
                         dmaBus.read32(0x1F8010F4) & (1u << 26));

            // Bloque RAM -> GPU, con aviso DICR e IRQ3.
            dmaBus.write32(0x1F8010F4, 0x00840000);
            dmaBus.write32(0x2000, 0x02FF0000);
            dmaBus.write32(0x2004, 0x00000010);
            dmaBus.write32(0x2008, 0x00010010);
            dmaBus.write32(0x1F8010A0, 0x00002000);
            dmaBus.write32(0x1F8010A4, 0x00010003);
            dmaBus.write32(0x1F8010A8, 0x01000201);

            check.expect("DMA bloque RAM a GPU", 0x7C00,
                         dmaGpu.vramPixel(16, 0));
            check.expect("DMA DICR marca canal 2", 1,
                         (dmaBus.read32(0x1F8010F4) &
                          (1u << 26)) != 0 ? 1 : 0);
            check.expect("DMA levanta IRQ3", 8,
                         dmaBus.read32(0x1F801070) & 8);

            dmaBus.write32(0x1F8010F4, 0x04000000);
            check.expect("DMA DICR confirma aviso", 0,
                         dmaBus.read32(0x1F8010F4) & (1u << 26));

            dmaBus.write32(0x1F801070, ~8u);
            check.expect("DMA IRQ3 se confirma en I_STAT", 0,
                         dmaBus.read32(0x1F801070) & 8);

            // VRAM -> RAM usando GPUREAD.
            dmaBus.write32(0x1F801810, 0xA0000000);
            dmaBus.write32(0x1F801810, 0x00000000);
            dmaBus.write32(0x1F801810, 0x00010002);
            dmaBus.write32(0x1F801810, 0x7C00001F);
            dmaBus.write32(0x1F801810, 0xC0000000);
            dmaBus.write32(0x1F801810, 0x00000000);
            dmaBus.write32(0x1F801810, 0x00010002);

            dmaBus.write32(0x1F8010A0, 0x00003000);
            dmaBus.write32(0x1F8010A4, 0x00010001);
            dmaBus.write32(0x1F8010A8, 0x01000200);

            check.expect("DMA GPU a RAM", 0x7C00001F,
                         dmaBus.read32(0x3000));
            check.expect("DMA MADR avanza", 0x00003004,
                         dmaBus.read32(0x1F8010A0));

            // OTC: tabla de ordenamiento hacia atras.
            dmaBus.write32(0x1F8010F0, 0x0F654B21);
            dmaBus.write32(0x1F8010E0, 0x00004000);
            dmaBus.write32(0x1F8010E4, 4);
            dmaBus.write32(0x1F8010E8, 0x11000002);

            check.expect("DMA OTC primer eslabon", 0x00003FFC,
                         dmaBus.read32(0x4000));
            check.expect("DMA OTC eslabon del medio", 0x00003FF4,
                         dmaBus.read32(0x3FF8));
            check.expect("DMA OTC termina en FFFFFF", 0x00FFFFFF,
                         dmaBus.read32(0x3FF4));
            check.expect("DMA OTC start se apaga", 0,
                         dmaBus.read32(0x1F8010E8) & (1u << 24));

            // Bloque simple: sin gatillo no arranca.
            dmaBus.write32(0x5000, 0x0200FF00);
            dmaBus.write32(0x5004, 0x00000020);
            dmaBus.write32(0x5008, 0x00010010);
            dmaBus.write32(0x1F8010A0, 0x00005000);
            dmaBus.write32(0x1F8010A4, 3);
            dmaBus.write32(0x1F8010A8, 0x01000001);

            check.expect("DMA bloque simple espera gatillo", 1,
                         (dmaGpu.vramPixel(32, 0) == 0 &&
                          (dmaBus.read32(0x1F8010A8) &
                           (1u << 24)) != 0) ? 1 : 0);

            dmaBus.write32(0x1F8010A8, 0x11000001);
            check.expect("DMA bloque simple con gatillo", 0x03E0,
                         dmaGpu.vramPixel(32, 0));

            // Paso hacia atras: lee 6008, 6004 y 6000.
            dmaBus.write32(0x6008, 0x0200FFFF);
            dmaBus.write32(0x6004, 0x00000030);
            dmaBus.write32(0x6000, 0x00010010);
            dmaBus.write32(0x1F8010A0, 0x00006008);
            dmaBus.write32(0x1F8010A4, 0x00010003);
            dmaBus.write32(0x1F8010A8, 0x01000203);

            check.expect("DMA paso hacia atras", 0x03FF,
                         dmaGpu.vramPixel(48, 0));

            // DICR puede forzar IRQ3.
            dmaBus.write32(0x1F8010F4, 0x00008000);
            check.expect("DMA DICR fuerza IRQ3", 8,
                         dmaBus.read32(0x1F801070) & 8);

            dmaBus.write32(0x1F8010F4, 0);
            dmaBus.write32(0x1F801070, ~8u);
            check.expect("DMA fuerza IRQ se apaga", 1,
                         (dmaBus.read32(0x1F8010F4) == 0 &&
                          (dmaBus.read32(0x1F801070) & 8) == 0)
                             ? 1 : 0);

            check.expect("DMA registro sin uso lee cero", 0,
                         dmaBus.read32(0x1F8010AC));
        }

    // Mega EXE 1: loader PS-X EXE.
    {
        Bus exeBus;
        Cpu exeCpu(exeBus);
        std::vector<uint8_t> exe(0x800 + 16, 0);

        const char magic[8] = {'P', 'S', '-', 'X', ' ', 'E', 'X', 'E'};
        for (int i = 0; i < 8; ++i) {
            exe[static_cast<size_t>(i)] =
                static_cast<uint8_t>(magic[i]);
        }

        auto put32 = [&exe](uint32_t offset, uint32_t value) {
            exe[offset] = static_cast<uint8_t>(value);
            exe[offset + 1] = static_cast<uint8_t>(value >> 8);
            exe[offset + 2] = static_cast<uint8_t>(value >> 16);
            exe[offset + 3] = static_cast<uint8_t>(value >> 24);
        };

        put32(0x10, 0x80010000); // PC
        put32(0x14, 0x80018000); // GP
        put32(0x18, 0x80010000); // destino en RAM
        put32(0x1C, 16);         // tamano del programa
        put32(0x28, 0x80010010); // BSS
        put32(0x2C, 8);          // tamano BSS
        put32(0x30, 0x801FF000); // base de pila
        put32(0x34, 0x1000);     // tamano de pila

        put32(0x800, 0x24080007); // ADDIU t0, zero, 7
        put32(0x804, 0x24090009); // ADDIU t1, zero, 9
        put32(0x808, 0);          // NOP
        put32(0x80C, 0);          // NOP

        for (uint32_t i = 0; i < 8; ++i) {
            exeBus.write8(0x80010010 + i, 0xAA);
        }

        std::string exeError;
        check.expect("EXE carga", 1,
                     loadPsxExe(exeBus, exeCpu, exe, &exeError)
                         ? 1 : 0); // 158
        check.expect("EXE PC", 0x80010000, exeCpu.pc()); // 159
        check.expect("EXE GP", 0x80018000, exeCpu.reg(28)); // 160
        check.expect("EXE SP", 0x80200000, exeCpu.reg(29)); // 161
        check.expect("EXE copia programa", 0x24080007,
                     exeBus.read32(0x80010000)); // 162
        check.expect("EXE limpia BSS", 0,
                     exeBus.read32(0x80010010)); // 163
        check.expect("EXE limpia BSS 2", 0,
                     exeBus.read32(0x80010014)); // 164

        exeCpu.step();
        exeCpu.step();
        check.expect("EXE corre t0", 7, exeCpu.reg(8)); // 165
        check.expect("EXE corre t1", 9, exeCpu.reg(9)); // 166

        exe[0] = 'X';
        Bus badBus;
        Cpu badCpu(badBus);
        check.expect("EXE rechaza magia mala", 0,
                     loadPsxExe(badBus, badCpu, exe, &exeError)
                         ? 1 : 0); // 167
    }


    const bool ok = check.passed == check.total;
    std::ostringstream out;
    out << "AlvPS1 Mega EXE 1 test\n";
    out << "Interrupciones, VBlank, timers, DMA y PS-X EXE\n\n";
    out << "Checks: " << check.passed << "/" << check.total << "\n";
    out << "Desconocidos: " << bus.gpu().unknownCount() << "\n\n";
    out << "RESULTADO: " << (ok ? "OK" : "FALLO");
    if (!check.firstFailure.empty()) out << "\n\n" << check.firstFailure;
    return out.str();
}

} // namespace

std::vector<int32_t> makeTestFrame() {
    Bus bus;

    auto gp0 = [&bus](uint32_t word) {
        bus.write32(0x1F801810, word);
    };
    auto gp1 = [&bus](uint32_t word) {
        bus.write32(0x1F801814, word);
    };

    gp1(0x00000000); // reset
    gp1(0x08000001); // 320x240
    gp1(0x05000000); // visible desde VRAM 0,0
    gp1(0x03000000); // pantalla encendida

    gp0(0xE3000000); // area de dibujo desde 0,0
    gp0(0xE403BD3F); // hasta 319,239
    gp0(0xE5000000); // sin desplazamiento

    // Fondo degradado, en franjas de 16 pixeles.
    for (uint32_t i = 0; i < 20; ++i) {
        const uint32_t r = i * 12;
        const uint32_t g = 32;
        const uint32_t b = 255 - i * 10;

        gp0(0x02000000u | (b << 16) | (g << 8) | r);
        gp0(i * 16);
        gp0((240u << 16) | 16u);
    }

    // Triangulo con colores mezclados.
    gp0(0x300000FF); // rojo
    gp0((35u << 16) | 160u);
    gp0(0x0000FF00); // verde
    gp0((175u << 16) | 70u);
    gp0(0x0000FFFF); // amarillo
    gp0((175u << 16) | 250u);

    // Barras de colores abajo.
    const uint32_t bars[8] = {
        0x00FFFFFF, // blanco
        0x0000FFFF, // amarillo
        0x00FFFF00, // cian
        0x0000FF00, // verde
        0x00FF00FF, // magenta
        0x000000FF, // rojo
        0x00FF0000, // azul
        0x00000000  // negro
    };

    for (uint32_t i = 0; i < 8; ++i) {
        gp0(0x60000000u | bars[i]);
        gp0((205u << 16) | (i * 40));
        gp0((35u << 16) | 40u);
    }

    const Gpu& gpu = bus.gpu();
    const uint32_t width = gpu.displayWidth();
    const uint32_t height = gpu.displayHeight();

    std::vector<int32_t> frame;
    frame.reserve(2 + width * height);
    frame.push_back(static_cast<int32_t>(width));
    frame.push_back(static_cast<int32_t>(height));

    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            frame.push_back(
                static_cast<int32_t>(gpu.displayPixel(x, y)));
        }
    }

    return frame;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_alvarostudio_alvps1_MainActivity_stringFromJNI(
        JNIEnv* env,
        jobject /* thiz */) {
    return env->NewStringUTF(runMegaSistema1Test().c_str());
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_alvarostudio_alvps1_MainActivity_frameFromJNI(
        JNIEnv* env,
        jobject /* thiz */) {
    const std::vector<int32_t> frame = makeTestFrame();

    jintArray result =
        env->NewIntArray(static_cast<jsize>(frame.size()));
    if (result == nullptr) {
        return nullptr;
    }

    env->SetIntArrayRegion(
        result,
        0,
        static_cast<jsize>(frame.size()),
        reinterpret_cast<const jint*>(frame.data()));

    return result;
}

// Mega Motor Vivo 1: la CPU corre un programa en RAM,
// espera el VBlank y dibuja un cuadrado que se mueve.
struct LiveEngine {
    static constexpr uint32_t MAIN = 0x80010000;
    static constexpr uint32_t HANDLER = 0x80000080;
    static constexpr uint32_t VBLANK_COUNT = 0x80010200;
    static constexpr uint32_t DRAWN_COUNT = 0x80010204;

    Bus bus;
    Cpu cpu;
    uint32_t waitPc_ = MAIN;

    LiveEngine() : cpu(bus) {
        loadProgram();
    }

    void runFrame() {
        if (cpu.halted()) {
            return;
        }

        const uint32_t drawnBefore = bus.read32(DRAWN_COUNT);

        for (int i = 0; i < 400000 && !cpu.halted(); ++i) {
            // Atajo de espera: si la CPU esta en el bucle
            // esperando el VBlank, adelantamos el reloj.
            if (cpu.pc() == waitPc_ && !bus.irqPending() && bus.read32(VBLANK_COUNT) == cpu.reg(18)) {
                bus.tickCpuCycles(8192);
                continue;
            }

            cpu.step();

            if (bus.read32(DRAWN_COUNT) != drawnBefore) {
                break;
            }
        }
    }

    std::vector<int32_t> framePixels() const {
        const Gpu& gpu = bus.gpu();
        const uint32_t width = gpu.displayWidth();
        const uint32_t height = gpu.displayHeight();

        std::vector<int32_t> frame;
        frame.reserve(2 + width * height);
        frame.push_back(static_cast<int32_t>(width));
        frame.push_back(static_cast<int32_t>(height));

        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                frame.push_back(
                    static_cast<int32_t>(gpu.displayPixel(x, y)));
            }
        }

        return frame;
    }

    std::string info() const {
        std::ostringstream out;
        out << "Motor vivo | frame " << bus.read32(DRAWN_COUNT)
            << " | VBlank " << bus.frameCount()
            << " | x=" << cpu.reg(16)
            << " | PC=" << hex32(cpu.pc())
            << " | pasos=" << cpu.steps();

        if (cpu.halted()) {
            out << " | DESCONOCIDO "
                << hex32(cpu.unknownInstruction())
                << " en " << hex32(cpu.unknownPc());
        }

        return out.str();
    }

private:
    void loadProgram() {
        Bus& busRef = bus;

        constexpr uint32_t rZero = 0;
        constexpr uint32_t rT0 = 8;
        constexpr uint32_t rT1 = 9;
        constexpr uint32_t rS0 = 16; // x del cuadrado
        constexpr uint32_t rS1 = 17; // direccion
        constexpr uint32_t rS2 = 18; // ultimo VBlank visto
        constexpr uint32_t rS3 = 19; // frames dibujados
        constexpr uint32_t rS7 = 23; // base de hardware
        constexpr uint32_t rK0 = 26;
        constexpr uint32_t rK1 = 27;

        auto addiu = [](uint32_t rt, uint32_t rs, int32_t imm) {
            return 0x24000000u | (rs << 21) | (rt << 16) |
                   (static_cast<uint32_t>(imm) & 0xFFFF);
        };
        auto lui = [](uint32_t rt, uint32_t imm) {
            return 0x3C000000u | (rt << 16) | (imm & 0xFFFF);
        };
        auto ori = [](uint32_t rt, uint32_t rs, uint32_t imm) {
            return 0x34000000u | (rs << 21) | (rt << 16) |
                   (imm & 0xFFFF);
        };
        auto sw = [](uint32_t rt, int32_t offset, uint32_t rs) {
            return 0xAC000000u | (rs << 21) | (rt << 16) |
                   (static_cast<uint32_t>(offset) & 0xFFFF);
        };
        auto lw = [](uint32_t rt, int32_t offset, uint32_t rs) {
            return 0x8C000000u | (rs << 21) | (rt << 16) |
                   (static_cast<uint32_t>(offset) & 0xFFFF);
        };
        auto beq = [](uint32_t rs, uint32_t rt, int32_t offset) {
            return 0x10000000u | (rs << 21) | (rt << 16) |
                   (static_cast<uint32_t>(offset) & 0xFFFF);
        };
        auto bne = [](uint32_t rs, uint32_t rt, int32_t offset) {
            return 0x14000000u | (rs << 21) | (rt << 16) |
                   (static_cast<uint32_t>(offset) & 0xFFFF);
        };
        auto jump = [](uint32_t target) {
            return 0x08000000u | ((target >> 2) & 0x03FFFFFF);
        };
        auto jr = [](uint32_t rs) {
            return (rs << 21) | 0x08u;
        };
        auto addu = [](uint32_t rd, uint32_t rs, uint32_t rt) {
            return 0x00000021u | (rs << 21) | (rt << 16) | (rd << 11);
        };
        auto slti = [](uint32_t rt, uint32_t rs, int32_t imm) {
            return 0x28000000u | (rs << 21) | (rt << 16) |
                   (static_cast<uint32_t>(imm) & 0xFFFF);
        };
        auto mtc0 = [](uint32_t rt, uint32_t rd) {
            return 0x40800000u | (rt << 16) | (rd << 11);
        };
        auto mfc0 = [](uint32_t rt, uint32_t rd) {
            return 0x40000000u | (rt << 16) | (rd << 11);
        };
        auto branchOffset = [](uint32_t branchAddr, uint32_t target) {
            return (static_cast<int32_t>(target) -
                    static_cast<int32_t>(branchAddr + 4)) / 4;
        };

        // Handler de interrupcion en 0x80000080.
        // Confirma I_STAT, suma el contador de VBlank y vuelve.
        uint32_t h = HANDLER;
        auto emitH = [&](uint32_t instruction) {
            busRef.write32(h, instruction);
            h += 4;
        };

        emitH(lui(rK0, 0x1F80));
        emitH(sw(rZero, 0x1070, rK0));       // I_STAT = 0
        emitH(lui(rK0, 0x8001));
        emitH(lw(rK1, 0x0200, rK0));         // contador VBlank
        emitH(0);                            // NOP, load delay
        emitH(addiu(rK1, rK1, 1));
        emitH(sw(rK1, 0x0200, rK0));
        emitH(mfc0(rK1, 14));                // EPC
        emitH(0);                            // NOP, load delay
        emitH(jr(rK1));
        emitH(0x42000010);                   // RFE

        // Programa principal.
        uint32_t pc = MAIN;
        auto emit = [&](uint32_t instruction) {
            busRef.write32(pc, instruction);
            pc += 4;
        };
        auto emitGp0 = [&](uint32_t value) {
            emit(lui(rT0, value >> 16));
            emit(ori(rT0, rT0, value & 0xFFFF));
            emit(sw(rT0, 0x1810, rS7));
        };
        auto emitGp1 = [&](uint32_t value) {
            emit(lui(rT0, value >> 16));
            emit(ori(rT0, rT0, value & 0xFFFF));
            emit(sw(rT0, 0x1814, rS7));
        };

        emit(lui(rS7, 0x1F80));              // hardware en 1F80xxxx
        emit(addiu(rT0, rZero, 1));
        emit(sw(rT0, 0x1074, rS7));          // I_MASK: solo VBlank
        emit(lui(rT0, 0));
        emit(ori(rT0, rT0, 0x401));          // IEc + IM2
        emit(mtc0(rT0, 12));                 // SR

        emitGp1(0x00000000);                 // reset GPU
        emitGp1(0x08000001);                 // 320x240
        emitGp1(0x05000000);                 // visible desde 0,0
        emitGp1(0x03000000);                 // pantalla encendida
        emitGp0(0xE3000000);                 // dibujo desde 0,0
        emitGp0(0xE403BD3F);                 // dibujo hasta 319,239
        emitGp0(0xE5000000);                 // sin desplazamiento

        emit(addiu(rS0, rZero, 16));         // x inicial
        emit(addiu(rS1, rZero, 2));          // va a la derecha
        emit(addiu(rS2, rZero, 0));
        emit(addiu(rS3, rZero, 0));

        // Esperar a que el contador de VBlank cambie.
        waitPc_ = pc;
        emit(lui(rT0, 0x8001));
        emit(lw(rT1, 0x0200, rT0));
        emit(0);                             // NOP, load delay
        const uint32_t waitBranch = pc;
        emit(beq(rT1, rS2, branchOffset(waitBranch, waitPc_)));
        emit(0);                             // NOP, delay slot
        emit(addiu(rS2, rT1, 0));

        // Fondo azul oscuro con relleno GP0(02h).
        emitGp0(0x02401810);
        emitGp0(0x00000000);
        emitGp0(0x00F00140);                 // 320x240

        // Piso verde.
        emitGp0(0x6000FF00);
        emitGp0(0x00B40000);                 // x=0, y=180
        emitGp0(0x00080140);                 // 320x8

        // Cuadrado amarillo de 32x32 sobre el piso.
        emitGp0(0x6000DCFF);
        emit(lui(rT1, 0x0094));              // y=148
        emit(addu(rT0, rS0, rT1));           // posicion = x + y
        emit(sw(rT0, 0x1810, rS7));
        emitGp0(0x00200020);                 // 32x32

        // Mover y rebotar en los bordes.
        emit(addu(rS0, rS0, rS1));
        emit(slti(rT0, rS0, 273));
        const uint32_t bneAddr = pc;
        emit(0);                             // se completa abajo
        emit(0);                             // NOP, delay slot
        emit(addiu(rS1, rZero, -2));
        busRef.write32(bneAddr,
                       bne(rT0, rZero, branchOffset(bneAddr, pc)));

        emit(slti(rT0, rS0, 17));
        const uint32_t beqAddr = pc;
        emit(0);                             // se completa abajo
        emit(0);                             // NOP, delay slot
        emit(addiu(rS1, rZero, 2));
        busRef.write32(beqAddr,
                       beq(rT0, rZero, branchOffset(beqAddr, pc)));

        // Avisar a C++ que este frame ya se dibujo.
        emit(addiu(rS3, rS3, 1));
        emit(lui(rT0, 0x8001));
        emit(sw(rS3, 0x0204, rT0));
        emit(jump(waitPc_));
        emit(0);                             // NOP, delay slot

        for (uint32_t i = 1; i < 32; ++i) {
            cpu.setRegister(i, 0);
        }
        cpu.setPc(MAIN);
    }
};

LiveEngine& liveEngine() {
    static LiveEngine engine;
    return engine;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_alvarostudio_alvps1_MainActivity_liveFrameFromJNI(
        JNIEnv* env,
        jobject /* thiz */) {
    LiveEngine& engine = liveEngine();
    engine.runFrame();

    const std::vector<int32_t> frame = engine.framePixels();

    jintArray result =
        env->NewIntArray(static_cast<jsize>(frame.size()));
    if (result == nullptr) {
        return nullptr;
    }

    env->SetIntArrayRegion(
        result,
        0,
        static_cast<jsize>(frame.size()),
        reinterpret_cast<const jint*>(frame.data()));

    return result;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_alvarostudio_alvps1_MainActivity_liveInfoFromJNI(
        JNIEnv* env,
        jobject /* thiz */) {
    return env->NewStringUTF(liveEngine().info().c_str());
}

// Mega EXE 2: puente para cargar un PS-X EXE de verdad
// adentro del motor vivo, reemplazando la demo.
bool loadExeIntoLiveEngine(const std::vector<uint8_t>& data,
                           std::string& error) {
    // Primero se prueba en una maquina temporal.
    // Si el EXE esta mal, la demo queda intacta.
    {
        Bus testBus;
        Cpu testCpu(testBus);
        if (!loadPsxExe(testBus, testCpu, data, &error)) {
            return false;
        }
    }

    LiveEngine& engine = liveEngine();
    Bus& bus = engine.bus;
    Cpu& cpu = engine.cpu;

    // Limpiar RAM y scratchpad de la demo.
    for (uint32_t i = 0; i < RAM_SIZE; ++i) {
        bus.write8(0x80000000u + i, 0);
    }
    for (uint32_t i = 0; i < SCRATCHPAD_SIZE; ++i) {
        bus.write8(0x1F800000u + i, 0);
    }

    // Apagar DMA, timers e interrupciones que queden.
    for (uint32_t channel = 0; channel < 7; ++channel) {
        bus.write32(0x1F801088u + channel * 0x10u, 0);
    }
    bus.write32(0x1F8010F0u, 0x07654321u); // DPCR de reset
    bus.write32(0x1F8010F4u, 0);           // DICR

    for (uint32_t timer = 0; timer < 3; ++timer) {
        const uint32_t base = 0x1F801100u + timer * 0x10u;
        bus.write16(base + 4, 0);          // modo
        bus.write16(base + 8, 0);          // objetivo
        bus.write16(base, 0);              // contador
    }

    bus.write32(0x1F801070u, 0);           // I_STAT
    bus.write32(0x1F801074u, 0);           // I_MASK
    bus.write32(0x1F801814u, 0);           // reset GPU

    cpu.setCop0Register(12, 0x10900000u);  // SR de reset
    cpu.setCop0Register(13, 0);            // Cause

    // El atajo de espera era solo para la demo.
    // Con un EXE de verdad no se usa.
    engine.waitPc_ = 0xFFFFFFFFu;

    return loadPsxExe(bus, cpu, data, &error);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_alvarostudio_alvps1_MainActivity_loadExeFromJNI(
        JNIEnv* env,
        jobject /* thiz */,
        jbyteArray data) {
    if (data == nullptr) {
        return env->NewStringUTF("Error EXE: sin datos");
    }

    const jsize size = env->GetArrayLength(data);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));

    if (size > 0) {
        env->GetByteArrayRegion(
            data,
            0,
            size,
            reinterpret_cast<jbyte*>(bytes.data()));
    }

    std::string error;
    const bool ok = loadExeIntoLiveEngine(bytes, error);
    const std::string message =
        ok ? "EXE cargado OK" : "Error EXE: " + error;

    return env->NewStringUTF(message.c_str());
}

// Mega Pad 1, parte 1: estado de botones que manda Kotlin.
// El SIO lo va a leer desde aca cuando lo enganchemos en el Bus.
static uint16_t g_padButtonsMask = 0;

uint16_t alvPadButtonsMask() {
    return g_padButtonsMask;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_alvarostudio_alvps1_MainActivity_setPadButtonsFromJNI(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jint mask) {
    g_padButtonsMask = static_cast<uint16_t>(mask);
    liveEngine().bus.setPadButtons(g_padButtonsMask);
    return static_cast<jint>(g_padButtonsMask);
}