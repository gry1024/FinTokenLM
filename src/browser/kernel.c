// Inference counterpart to language/{model,generate,lexicon}.py.
// A worker owns one instance. A separate KV trail per draw is unnecessary:
// each branch starts from 288 and may only read positions <= its current step.
#include "layout.h"

#define api(label) __attribute__((export_name(#label)))
#define expose(name, type, dim)              \
    static type name dim;                    \
    api(name) void *get_##name(void) { return name; }

#define mathfn(f) __attribute__((import_module("env"), import_name(#f))) extern float f
mathfn(expf)(float);
mathfn(logf)(float);
mathfn(log1pf)(float);
mathfn(powf)(float, float);
typedef float vec __attribute__((vector_size(16), aligned(1), may_alias));
typedef unsigned char u8;
typedef unsigned int u32;
enum { T = 288, N = T + 13, D = 64, MAX_SAMPLES = 128 };

expose(shared, float, [S_SIZE])
expose(parameters, float, [P_SIZE])
expose(ids, u8, [N][4])
expose(clock8, float, [N][8])
expose(raw, float, [T][64])
expose(candle, float, [T][64])
expose(noise, float, [MAX_SAMPLES][13][7])
expose(sequence, u8, [MAX_SAMPLES][13][4])
expose(decoded, float, [MAX_SAMPLES][13][3])
expose(theta, float, [5])
expose(nextI, float, [48])
expose(nearest, float, [T][32])
// Before quantization. Kept in worker memory for local word explanations.
expose(posterior, float, [T][66])
api(codebook) float *word_centers(void) { return shared + S_BOOK; }
api(offset) float *prob_center(void) { return shared + S_LEX_CENTER; }
api(factor) float *prob_factor(void) { return shared + S_LEX_FACTOR; }
expose(level, float, [T][2])
static float kv[2][2][N][D];

void *memset(void *p, int n, u32 size) {
    u8 *v = p;
    for (u32 i = 0; i < size; i++) v[i] = n;
    return p;
}
void *memcpy(void *p, const void *q, u32 size) {
    u8 *v = p;
    const u8 *h = q;
    for (u32 i = 0; i < size; i++) v[i] = h[i];
    return p;
}
static inline float dot(const float *a, const float *b, int n) {
    int j = 0;
    vec x = {0}, y = {0}, z = {0}, w = {0};
    for (; j + 15 < n; j += 16) {
        x += *(const vec *)(a+j) * *(const vec *)(b+j);
        y += *(const vec *)(a+j+4) * *(const vec *)(b+j+4);
        z += *(const vec *)(a+j+8) * *(const vec *)(b+j+8);
        w += *(const vec *)(a+j+12) * *(const vec *)(b+j+12);
    }
    x = (x+z)+(y+w);
    float s = (x[0]+x[1]) + (x[2]+x[3]);
    for (; j < n; j++) s += a[j] * b[j];
    return s;
}
static inline void linear(const float *p, const float *a, float *b, int ni, int no, int offset,
                          int bias) {
    for (int i = 0; i < no; i++)
        b[i] = dot(a, p+offset+ni*i, ni) + (bias >= 0 ? p[bias+i] : 0);
}
static inline void norm(const float *h, float *out, int w) {
    float s = 0, v = 0;
    for (int i = 0; i < D; i++) s += h[i];
    float m = s / D;
    for (int i = 0; i < D; i++) v += (h[i]-m)*(h[i]-m);
    float a = 1.f / __builtin_sqrtf(v / D + 1e-5f);
    for (int i = 0; i < D; i++)
        out[i] = parameters[w+D+i]+parameters[w+i]*((h[i]-m)*a);
}
static float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
static void silu(float *v, int n) {
    for (int j = 0; j < n; j++) v[j] *= sigmoid(v[j]);
}
static float gelu(float x) {
    // Abramowitz & Stegun 7.1.26 for erf(|x|/sqrt(2)).
    float y = __builtin_fabsf(x)*0.7071067811865475f;
    float t = 1.f / (1.f + 0.3275911f*y);
    float tail = .5f*t*((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t
                   - .284496736f)*t+.254829592f)*expf(-y*y);
    return x * (x >= 0 ? 1.f-tail : tail);
}
static float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
static float positive(float x, float floor) { return x > floor ? x : floor; }

static float standardize(float x, int m, int sd, int j) {
    float z = (x - shared[m+j]) / shared[sd+j];
    return z > 5 ? 5 : z < -5 ? -5 : z;
}

/* The dispatcher's first stage needs X only. It never asks the word network
 * for a class, and stops before the 66 probability outputs are computed. */
api(continuous) void continuous(void) {
    for (int i = 0; i < T; i++) {
        for (int j = 0; j < 64; j++)
            raw[i][j] = standardize(raw[i][j], S_LEX_XMEAN, S_LEX_XSD, j);
    }
}
api(encode) void encode(void) {
    for (int i = 0; i < T; i++) {
        float h[96], y[48], z[66];
        for (int j = 0; j < 64; j++) {
            raw[i][j] = standardize(raw[i][j], S_LEX_XMEAN, S_LEX_XSD, j);
            candle[i][j] = standardize(candle[i][j], S_LEX_KMEAN, S_LEX_KSD, j);
        }
        linear(shared, raw[i], h, 64, 96, S_LEX_0_WEIGHT, S_LEX_0_BIAS);
        silu(h, 96);
        linear(shared, h, y, 96, 48, S_LEX_3_WEIGHT, S_LEX_3_BIAS);
        silu(y, 48);
        linear(shared, y, z, 48, 66, S_LEX_6_WEIGHT, S_LEX_6_BIAS);
        for (int j = 0; j < 66; j++) {
            posterior[i][j] = sigmoid(z[j]);
            z[j] = (posterior[i][j]-shared[S_LEX_CENTER+j])*shared[S_LEX_FACTOR+j];
        }
        int best = 0;
        for (int w = 0; w < 32; w++) {
            float d = 0;
            for (int j = 0; j < 66; j++) {
                float r = z[j]-shared[S_BOOK+66*w+j];
                d += r*r;
            }
            nearest[i][w] = d;
            if (d < nearest[i][best]) best = w;
        }
        ids[i][3] = best;
    }
}
static void rotate(float *q, int pos) {
    for (int j = 0; j < D; j += 16) {
        for (int d = 0; d < 8; d++) {
            float sn = shared[S_SINE+8*pos+d], cs = shared[S_COSINE+8*pos+d];
            float a = q[j+d], b = q[j+d+8];
            q[j+d] = a*cs-b*sn;
            q[j+d+8] = b*cs+a*sn;
        }
    }
}

static void attention(float *x, int layer, int pos) {
    const int d = layer * (P_BLOCKS_1_A_WEIGHT-P_BLOCKS_0_A_WEIGHT);
    float qkv[192], y[D], z[D], out[D], ff[128];
    norm(x, y, d+P_BLOCKS_0_A_WEIGHT);
    linear(parameters, y, qkv, D, D*3, d+P_BLOCKS_0_QKV_WEIGHT, -1);
    rotate(qkv, pos);
    rotate(qkv+D, pos);
    memcpy(kv[layer][0][pos], qkv+D, D*sizeof(float));
    memcpy(kv[layer][1][pos], qkv+2*D, D*sizeof(float));
    for (int h = 0; h < D; h += 16) {
        float scores[N], top = -1e30f;
        for (int j = 0; j <= pos; j++) {
            float u = .25f * dot(qkv+h, kv[layer][0][j]+h, 16);
            scores[j] = u;
            if (u > top) top = u;
        }
        vec a = {0}, b = {0}, c = {0}, e = {0};
        float den = 0;
        for (int j = 0; j <= pos; j++) {
            float w = expf(scores[j]-top);
            den += w;
            const vec *v = (const vec *)(kv[layer][1][j]+h);
            a += w*v[0];
            b += w*v[1];
            c += w*v[2];
            e += w*v[3];
        }
        vec *v = (vec *)(out+h);
        v[0] = a/den;
        v[1] = b/den;
        v[2] = c/den;
        v[3] = e/den;
    }
    linear(parameters, out, z, D, D, d+P_BLOCKS_0_PROJ_WEIGHT, -1);
    for (int i = 0; i < D; i++) x[i] += z[i];
    norm(x, y, d+P_BLOCKS_0_B_WEIGHT);
    linear(parameters, y, ff, D, 128, d+P_BLOCKS_0_FF_0_WEIGHT, d+P_BLOCKS_0_FF_0_BIAS);
    for (int j = 0; j < 128; j++) ff[j] = gelu(ff[j]);
    linear(parameters, ff, z, 128, D, d+P_BLOCKS_0_FF_3_WEIGHT, d+P_BLOCKS_0_FF_3_BIAS);
    for (int i = 0; i < D; i++) x[i] += z[i];
}

enum { WORD, BASE, RAW, CANDLE, RAW_WORD };
static void step(int arm, int i, float *h) {
    float x[138] = {0}, a[D];
    if (arm == RAW || arm == RAW_WORD) memcpy(x,raw[i],64*sizeof(float));
    if (arm == CANDLE) memcpy(x,candle[i],64*sizeof(float));
    if (arm == RAW_WORD || arm == WORD)
        memcpy(x+64,shared+S_BOOK+ids[i][3]*66,66*sizeof(float));
    memcpy(x+130,clock8[i],8*sizeof(float));
    linear(parameters,x,a,138,D,P_INPUTS_WEIGHT,P_INPUTS_BIAS);
    if (arm == BASE || arm == WORD) {
        int w[3] = {P_PREFIX_0_WEIGHT, P_PREFIX_1_WEIGHT, P_PREFIX_2_WEIGHT};
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < D; k++) a[k] += .33f*parameters[w[j]+ids[i][j]*D+k];
    }
    norm(a,h,P_IN_LAYER_0_WEIGHT);
    for (int layer = 0; layer < 2; layer++) attention(h,layer,i);
    norm(h,h,P_OUT_WEIGHT);
}

static float scale(int arm, int i) {
    double short2 = 0, long2 = 0;
    for (int j = i-71; j <= i; j++) {
        double v = arm <= BASE ? shared[S_AMP+ids[j][0]] : level[j][arm == CANDLE];
        long2 += v*v;
        if (j > i-12) short2 += v*v;
    }
    return powf(positive(short2/12, .0009f), .35f)*powf(positive(long2/72, .0009f), .15f);
}
static void mix(float *p, float u, int hour) {
    p[0] = (hour ? .30f : .50f)*p[0] + logf(u*(hour ? 3.4641016151f : 1.f));
    p[1] = (hour ? .035f : .065f) + (hour ? .18f : .325f)*softplus(p[1]);
    p[2] = p[0] + .06f + .55f*softplus(p[2]);
    p[3] = (hour ? .05f : .1f) + (hour ? .32f : .50f)*softplus(p[3]);
    p[4] = .025f+.65f*sigmoid(p[4]-1.25f);
}
static void intensity(float *h, float u, float *p) {
    float z[6];
    linear(parameters,h,z,D,6,P_I_WEIGHT,P_I_BIAS);
    mix(z,u,0);
    p[0] = sigmoid(z[5]-3.f);
    float prev = 1;
    for (int i = 0; i < 46; i++) {
        float line = shared[S_LINES+i];
        float r = (1-z[4])*sigmoid((z[0]-line)/z[1])+z[4]*sigmoid((z[2]-line)/z[3]);
        p[1+i] = (1-p[0])*(prev-r);
        prev = r;
    }
    p[47] = (1-p[0])*prev;
    float sum = 0;
    for (int i = 0; i < 48; i++) { p[i] = positive(p[i],1e-9f); sum += p[i]; }
    for (int i = 0; i < 48; i++) p[i] /= sum;
}
static int pick(float *p, int n, float u) {
    float v = 0;
    for (int j = 0; j < n; j++) { v += p[j]; if (v >= u) return j; }
    return n-1;
}
static void draw(float *h, const float *noise7, u8 *word, float *value, int pos) {
    float s[D], logits[48], z[D], y[D];
    memcpy(s,h,D*sizeof(float));
    intensity(s,scale(WORD,pos-1),logits);
    word[0] = pick(logits,48,noise7[0]);
    const int cond[3] = {P_COND_0_WEIGHT,P_COND_1_WEIGHT,P_COND_2_WEIGHT};
    const int off[3] = {P_HEADS_0_0_WEIGHT,P_HEADS_1_0_WEIGHT,P_HEADS_2_0_WEIGHT};
    // Each last affine map has a different row count. Its bias follows those
    // rows, so relative offsets from head 0 are not interchangeable.
    const int bias[3] = {P_HEADS_0_3_BIAS,P_HEADS_1_3_BIAS,P_HEADS_2_3_BIAS};
    const int classes[3] = {16,14,32};
    for (int j = 0; j < 3; j++) {
        int d = off[j]-off[0], n = classes[j];
        for (int i = 0; i < D; i++) s[i] += .65f*parameters[cond[j]+D*word[j]+i];
        norm(s,z,off[j]);
        linear(parameters,z,y,D,D,d+P_HEADS_0_1_WEIGHT,d+P_HEADS_0_1_BIAS);
        silu(y,D);
        linear(parameters,y,logits,D,n,d+P_HEADS_0_3_WEIGHT,bias[j]);
        if (j == 0 && word[0] != 0) logits[0] = -1e30f;
        float top = logits[0], total = 0;
        for (int k = 1; k < n; k++) if (logits[k] > top) top = logits[k];
        for (int k = 0; k < n; k++) total += (logits[k] = expf(logits[k]-top));
        word[j+1] = pick(logits,n,noise7[j+1]*total);
        if (j == 1 && word[0] == 0) word[2] = 3;
    }
    value[0] = shared[S_LEX_AMP+64*word[0]+(int)(64*noise7[4])];
    value[1] = value[0] * shared[S_LEX_BODY+64*word[2]+(int)(64*noise7[6])];
    value[2] = shared[S_LEX_TEMPO+64*word[1]+(int)(64*noise7[5])];
}
api(forecast) int forecast(int arm, int draws) {
    if (arm < WORD || arm > RAW_WORD || draws > MAX_SAMPLES || (draws && arm > BASE)) return -1;
    float h[D], z[32];
    for (int i = 0; i < T; i++) step(arm,i,h);
    float anchor = scale(arm,T-1);
    linear(parameters,h,z,D,32,P_HOUR_0_WEIGHT,P_HOUR_0_BIAS);
    silu(z,32);
    linear(parameters,z,theta,32,5,P_HOUR_3_WEIGHT,P_HOUR_3_BIAS);
    mix(theta,anchor,1);
    intensity(h,anchor,nextI);
    for (int i = 0; i < draws; i++) {
        float y[D];
        memcpy(y,h,D*sizeof(float));
        for (int j = 0; j < 13; j++) {
            draw(y,noise[i][j],sequence[i][j],decoded[i][j],T+j);
            if (j == 12) break;
            memcpy(ids[T+j],sequence[i][j],4);
            step(arm,T+j,y);
        }
    }
    return draws;
}
