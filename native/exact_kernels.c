/* SeaFormer stride-8 bilinear class selection and 50:50 BGR overlay. */

typedef unsigned char byte;

static float minf(float a, float b) { return a < b ? a : b; }
static float maxf(float a, float b) { return a > b ? a : b; }
static float margin(float a, float b) {
    return 0.0001f + 0.000001f * maxf(maxf(a, -a), maxf(b, -b));
}

void corner_winners(const float *logits, int points, int classes, byte *ids, byte *certain) {
    for (int i = 0; i < points; ++i) {
        const float *point = logits + i * classes;
        float best = point[0], second = -__FLT_MAX__;
        int winner = 0;
        for (int c = 1; c < classes; ++c) {
            if (point[c] > best) {
                second = best;
                best = point[c];
                winner = c;
            } else {
                second = maxf(second, point[c]);
            }
        }
        ids[i] = (byte)winner;
        certain[i] = best - second > margin(best, second);
    }
}

/* Half-pixel interpolation at a scale of 8. Interior intervals have eight
   output samples; the outer four samples use the nearest edge. */
static void interval(int i, int limit, int *first, int *last, int *low, int *high) {
    *first = i == 0 ? 0 : i * 8 - 4;
    *last = i == limit ? limit * 8 : i * 8 + 4;
    *low = i == 0 ? 0 : i - 1;
    *high = i == limit ? limit - 1 : i;
}

void exact_mask_rows(const float *logits, const byte *ids, const byte *certain,
                     int height, int width, int classes, int first_row, int last_row, byte *mask) {
    const int stride = width * 8;
    for (int ry = first_row; ry < last_row; ++ry) {
        int y0, y1, top, bottom;
        interval(ry, height, &y0, &y1, &top, &bottom);
        for (int rx = 0; rx <= width; ++rx) {
            int x0, x1, left, right;
            interval(rx, width, &x0, &x1, &left, &right);
            const int tl = top * width + left, tr = top * width + right;
            const int bl = bottom * width + left, br = bottom * width + right;
            const byte id = ids[tl];
            if (id == ids[tr] && id == ids[bl] && id == ids[br] &&
                certain[tl] && certain[tr] && certain[bl] && certain[br]) {
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x)
                        mask[y * stride + x] = id;
                continue;
            }

            const float *a = logits + tl * classes, *b = logits + tr * classes;
            const float *c = logits + bl * classes, *d = logits + br * classes;
            /* A current winner at any corner provides a valid lower bound.
               Bilinear weights are nonnegative and sum to one. */
            const int winners[4] = {ids[tl], ids[tr], ids[bl], ids[br]};
            float lower = -__FLT_MAX__;
            for (int k = 0; k < 4; ++k) {
                const int j = winners[k];
                lower = maxf(lower, minf(minf(a[j], b[j]), minf(c[j], d[j])));
            }
            float best[8][8];
            byte labels[8][8];
            for (int y = 0; y < y1 - y0; ++y)
                for (int x = 0; x < x1 - x0; ++x) {
                    best[y][x] = -__FLT_MAX__;
                    labels[y][x] = 0;
                }

            for (int j = 0; j < classes; ++j) {
                const float upper = maxf(maxf(a[j], b[j]), maxf(c[j], d[j]));
                if (upper < lower - margin(upper, lower))
                    continue;
                float upper_row[8], lower_row[8];
                for (int x = 0; x < x1 - x0; ++x) {
                    const float w = left == right ? 0.0f : (2 * x + 1) * 0.0625f;
                    upper_row[x] = (1.0f - w) * a[j] + w * b[j];
                    lower_row[x] = (1.0f - w) * c[j] + w * d[j];
                }
                for (int y = 0; y < y1 - y0; ++y) {
                    const float w = top == bottom ? 0.0f : (2 * y + 1) * 0.0625f;
                    for (int x = 0; x < x1 - x0; ++x) {
                        const float score = (1.0f - w) * upper_row[x] + w * lower_row[x];
                        if (score > best[y][x]) {
                            best[y][x] = score;
                            labels[y][x] = (byte)j;
                        }
                    }
                }
            }
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                    mask[y * stride + x] = labels[y - y0][x - x0];
        }
    }
}

void overlay_half(const byte *image, const byte *mask, const byte *palette, int size, byte *output) {
    for (int i = 0; i < size; ++i) {
        const byte *color = palette + 3 * mask[i];
        for (int channel = 0; channel < 3; ++channel) {
            const int index = 3 * i + channel;
            const int sum = image[index] + color[channel];
            const int half = sum >> 1;
            output[index] = (byte)(half + ((sum & 1) & (half & 1)));
        }
    }
}

void preprocess_lut(const byte *image, const float *lut, int height, int width,
                    int canvas_height, int canvas_width, int y0, int x0, float *output) {
    const int plane = canvas_height * canvas_width;
    for (int y = 0; y < height; ++y) {
        const byte *row = image + y * width * 3;
        float *target = output + (y0 + y) * canvas_width + x0;
        for (int x = 0; x < width; ++x) {
            target[x] = lut[3 * row[3 * x + 2] + 2];
            target[x + plane] = lut[3 * row[3 * x + 1] + 1];
            target[x + 2 * plane] = lut[3 * row[3 * x]];
        }
    }
}
