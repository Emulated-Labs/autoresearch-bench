#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t U8; typedef uint16_t U16; typedef uint32_t U32; typedef uint64_t U64;

#define NMODELS 6
#ifndef TBITS
#define TBITS 24
#endif
#define TSIZE (1u << TBITS)
static const int ORDERS[NMODELS] = {0, 1, 2, 3, 4, 6};

static int squash(int d) {
    static const int t[33] = {1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,
        2047,2549,2994,3348,3607,3785,3901,3975,4024,4050,4068,4079,4085,4089,4092,4093,4094};
    if (d > 2047) return 4095;
    if (d < -2047) return 0;
    int w = d & 127; d = (d >> 7) + 16;
    return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}
static short stretch_t[4096];
static void init_stretch(void) {
    int pi = 0;
    for (int x = -2047; x <= 2047; x++) {
        int v = squash(x);
        for (int i = pi; i <= v; i++) stretch_t[i] = (short)x;
        pi = v + 1;
    }
    for (int i = pi; i < 4096; i++) stretch_t[i] = 2047;
}
#define stretch(p) stretch_t[p]

#ifndef COUNT_LIMIT
#define COUNT_LIMIT 60
#endif
#ifndef LR_SHIFT
#define LR_SHIFT 16
#endif
static int RECIP[1024];
static void init_recip(void) {
    for (int n = 0; n < 1024; n++) RECIP[n] = (int)(65536.0 * 2 / (2 * n + 3));
}

typedef struct {
    U32 *t[NMODELS];
    U32 h[NMODELS];
    U32 idx[NMODELS];
    int st[NMODELS + 1];
    int w[256][NMODELS + 1];
    int c0;
    U64 hist;
    int pr;
    int dot;
} Predictor;

static U32 hash_ctx(U64 hist, int order, int model) {
    U64 h = order == 0 ? 0 : (hist & (order >= 8 ? ~0ull : ((1ull << (8 * order)) - 1)));
    h = (h + (U64)model * 0x9E3779B97F4A7C15ull) * 0xD6E8FEB86659FD93ull;
    return (U32)(h >> 32);
}

static void pred_init(Predictor *p) {
    memset(p, 0, sizeof *p);
    for (int i = 0; i < NMODELS; i++) {
        p->t[i] = malloc(TSIZE * sizeof(U32));
        if (!p->t[i]) { fprintf(stderr, "oom\n"); exit(2); }
        for (U32 j = 0; j < TSIZE; j++) p->t[i][j] = 1u << 31;
        p->h[i] = hash_ctx(0, ORDERS[i], i);
    }
    for (int c = 0; c < 256; c++)
        for (int i = 0; i <= NMODELS; i++) p->w[c][i] = (1 << 14);
    p->c0 = 1;
    p->pr = 2048;
}

static int pred_p(Predictor *p) {
    int dot = 0;
    int *w = p->w[p->c0];
    for (int i = 0; i < NMODELS; i++) {
        p->idx[i] = (p->h[i] + (U32)p->c0 * 0x2F0B3u) & (TSIZE - 1);
        p->st[i] = stretch(p->t[i][p->idx[i]] >> 20);
        dot += w[i] * p->st[i];
    }
    p->st[NMODELS] = 256;
    dot += w[NMODELS] * 256;
    p->dot = dot >> 16;
    p->pr = squash(p->dot);
    return p->pr;
}

static void pred_update(Predictor *p, int y) {
    for (int i = 0; i < NMODELS; i++) {
        U32 *s = &p->t[i][p->idx[i]];
        int n = (int)(*s & 1023), pr = (int)(*s >> 10);
        int target = y ? (1 << 22) - 1 : 0;
        pr += (int)(((int64_t)(target - pr) * RECIP[n]) >> 16);
        if (n < COUNT_LIMIT) n++;
        *s = ((U32)pr << 10) | (U32)n;
    }
    int err = ((y << 12) - p->pr) * 7;
    int *w = p->w[p->c0];
    for (int i = 0; i <= NMODELS; i++) w[i] += (p->st[i] * err + (1 << (LR_SHIFT - 1))) >> LR_SHIFT;
    p->c0 = (p->c0 << 1) | y;
    if (p->c0 >= 256) {
        p->hist = (p->hist << 8) | (U64)(p->c0 & 255);
        p->c0 = 1;
        for (int i = 0; i < NMODELS; i++) p->h[i] = hash_ctx(p->hist, ORDERS[i], i);
    }
}

typedef struct { U32 x1, x2, x; FILE *f; } Coder;

static void enc_bit(Coder *c, Predictor *p, int y) {
    int pr = pred_p(p);
    U32 xmid = c->x1 + (U32)(((U64)(c->x2 - c->x1) * (U32)pr) >> 12);
    if (y) c->x2 = xmid; else c->x1 = xmid + 1;
    pred_update(p, y);
    while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
        putc(c->x2 >> 24, c->f);
        c->x1 <<= 8; c->x2 = (c->x2 << 8) | 255;
    }
}
static int dec_bit(Coder *c, Predictor *p) {
    int pr = pred_p(p);
    U32 xmid = c->x1 + (U32)(((U64)(c->x2 - c->x1) * (U32)pr) >> 12);
    int y = c->x <= xmid;
    if (y) c->x2 = xmid; else c->x1 = xmid + 1;
    pred_update(p, y);
    while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
        c->x1 <<= 8; c->x2 = (c->x2 << 8) | 255;
        int ch = getc(c->f);
        c->x = (c->x << 8) | (ch == EOF ? 255u : (U32)ch);
    }
    return y;
}

static FILE *xopen(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) { perror(path); exit(2); }
    return f;
}

int main(int argc, char **argv) {
    char mode = 0;
    const char *in_path = NULL, *out_path = NULL;
    if (argc == 4 && (argv[1][0] == 'c' || argv[1][0] == 'd')) { mode = argv[1][0]; in_path = argv[2]; out_path = argv[3]; }
    else if (argc == 3) {
        const char *b = strrchr(argv[0], '/'); b = b ? b + 1 : argv[0];
        mode = strncmp(b, "de", 2) == 0 ? 'd' : 'c'; in_path = argv[1]; out_path = argv[2];
    }
    if (!mode) { fprintf(stderr, "usage: compress <in> <out> | decompress <in> <out>\n"); return 2; }
    init_stretch();
    init_recip();
    Predictor *p = malloc(sizeof *p);
    pred_init(p);
    FILE *in = xopen(in_path, "rb"), *out = xopen(out_path, "wb");
    Coder c = {0, 0xffffffffu, 0, NULL};

    if (mode == 'c') {
        fseek(in, 0, SEEK_END); U64 n = (U64)ftell(in); fseek(in, 0, SEEK_SET);
        for (int i = 7; i >= 0; i--) putc((int)(n >> (8 * i)) & 255, out);
        c.f = out;
        int ch;
        while ((ch = getc(in)) != EOF)
            for (int i = 7; i >= 0; i--) enc_bit(&c, p, (ch >> i) & 1);
        putc(c.x1 >> 24, out);
    } else {
        U64 n = 0;
        for (int i = 0; i < 8; i++) { int ch = getc(in); if (ch == EOF) { fprintf(stderr, "bad header\n"); return 1; } n = (n << 8) | (U64)ch; }
        c.f = in;
        for (int i = 0; i < 4; i++) { int ch = getc(in); c.x = (c.x << 8) | (ch == EOF ? 255u : (U32)ch); }
        for (U64 k = 0; k < n; k++) {
            int ch = 0;
            for (int i = 0; i < 8; i++) ch = (ch << 1) | dec_bit(&c, p);
            putc(ch, out);
        }
    }
    fclose(in); fclose(out);
    return 0;
}
