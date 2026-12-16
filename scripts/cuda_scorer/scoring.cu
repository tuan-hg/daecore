// Compiled offline for the registered Ettin graph. Conversions here are
// model operations: removing a rounding step can change a retrieval tie.
using Half = unsigned short;

__device__ inline float widen(Half x) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(x));
    return result;
}

__device__ inline Half narrow(float x) {
    Half result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}

__device__ inline float rounded(float x) { return widen(narrow(x)); }

__device__ inline Half rotate(const Half* vector, int channel, float cosine, float sine) {
    float other = widen(vector[channel ^ 32]);
    // The exported graph multiplies twice and then adds in float.
    float left = __fmul_rn(widen(vector[channel]), cosine);
    float right = __fmul_rn(channel < 32 ? -other : other, sine);
    return narrow(__fadd_rn(left, right));
}

// Read [batch, token, 3, head, channel]. Write three separate
// [batch, head, token, channel] arrays on the caller's stream.
extern "C" __global__ void positions(const Half* projection, const Half* cosines,
                                    const Half* sines, Half* queries, Half* keys,
                                    Half* values, int width) {
    // Three blocks of 256 lanes cover all 12 heads of one token.
    int row = blockIdx.x / 3;
    int head = (blockIdx.x % 3) * 4 + threadIdx.x / 64;
    int channel = threadIdx.x % 64;
    int token = row % width;
    int out = ((row / width * 12 + head) * width + token) * 64 + channel;
    int angle = token * 64 + channel;
    float c = widen(cosines[angle]), s = widen(sines[angle]);
    const Half* base = projection + row * 2304 + head * 64;
    queries[out] = rotate(base, channel, c, s);
    keys[out] = rotate(base + 768, channel, c, s);
    values[out] = base[1536 + channel];
}

extern "C" __global__ void activation(const Half* projection, Half* result) {
    // Nine blocks of 128 lanes per token.
    int i = blockIdx.x * 128 + threadIdx.x;
    int source = i + (i / 1152) * 1152;
    float x = widen(projection[source]);
    float y = rounded(erff(rounded(x / 1.4140625f)));
    float scale = rounded(rounded(1.0f + y) * 0.5f);
    result[i] = narrow(rounded(x * scale) * widen(projection[source + 1152]));
}

// One warp owns a query row. Combine the local/global key mask with
// normalization without materializing a [batch, 1, width, width] bias.
template<int Slots, bool Long>
__device__ inline void attention(const Half* scores, const long long* mask,
                                 Half* output, int width, int local, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x % 32;
    int query = row % width;
    int keys = row / (width * 12) * width;
    float values[Slots];
    float largest = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int i = 0; i < Slots; ++i) {
        int col = lane + 32 * i;
        float v = -__int_as_float(0x7f800000);
        if (col < width) {
            bool visible = mask[keys + col] && (!local || abs(query - col) <= 64);
            v = rounded(widen(scores[row * width + col]) + (visible ? 0.f : -65504.f));
        }
        values[i] = v;
        largest = fmaxf(largest, v);
    }
    for (int step = 16; step; step /= 2)
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, step));

    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Slots; ++i) {
        float offset = values[i] - largest;
        float weight = expf(Long ? rounded(offset) : offset);
        sum += weight;
        values[i] = Long ? rounded(weight) : weight;
    }
    for (int step = 16; step; step /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, step);
    // The pinned runtime switches to half storage and reciprocal
    // multiplication above 1024 keys for this graph's head count.
    float inverse = 1.f / sum;
    #pragma unroll
    for (int i = 0; i < Slots; ++i) {
        int col = lane + 32 * i;
        if (col < width)
            output[row * width + col] = narrow(Long ? values[i] * inverse : values[i] / sum);
    }
}

extern "C" __global__ void normalize(const Half* scores, const long long* mask,
                                     Half* result, int width, int local, int rows) {
    if (width <= 256) attention<8, false>(scores, mask, result, width, local, rows);
    else if (width <= 512) attention<16, false>(scores, mask, result, width, local, rows);
    else if (width <= 1024) attention<32, false>(scores, mask, result, width, local, rows);
    else attention<37, true>(scores, mask, result, width, local, rows);
}
