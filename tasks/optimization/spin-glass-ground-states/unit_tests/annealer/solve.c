/* A plain simulated annealer, measured in README.md and not given to the agent. Each of 8
 * threads anneals from random spins with Metropolis single-spin flips while beta rises linearly
 * from 0.1 to 3, then descends greedily to a local minimum. A thread doubles its number of
 * sweeps for each new anneal while the time left allows, and the lowest energy of all threads is
 * printed. It stops starting anneals at 85 percent of the call's seconds. */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define THREADS 8

static int size, sites;
static double start, seconds;
static int (*neighbour)[6], (*bond)[6];
static signed char *best;
static long best_energy = 1L << 40;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static uint64_t next_random(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *state = x;
}

static int field(const signed char *spin, int i)
{
    int h = 0;
    for (int k = 0; k < 6; k++)
        h += bond[i][k] * spin[neighbour[i][k]];
    return h;
}

static void *anneal(void *arg)
{
    uint64_t state = 0x9E3779B97F4A7C15ULL * (uint64_t)((long)arg + 1) ^ (uint64_t)(now() * 1e9);
    signed char *spin = malloc(sites);
    long sweeps = 64;
    double stop = 0.85 * seconds;
    for (;;) {
        double began = now();
        for (int i = 0; i < sites; i++)
            spin[i] = (next_random(&state) >> 32) & 1 ? 1 : -1;
        for (long k = 0; k < sweeps; k++) {
            double beta = 0.1 + 2.9 * k / (sweeps - 1);
            /* Acceptance of a flip that raises the energy by 4, 8 or 12. */
            uint64_t accept[4];
            for (int d = 1; d < 4; d++)
                accept[d] = (uint64_t)(exp(-beta * 4 * d) * 18446744073709551615.0);
            for (int i = 0; i < sites; i++) {
                int rise = 2 * spin[i] * field(spin, i);
                if (rise <= 0 || next_random(&state) < accept[rise / 4])
                    spin[i] = -spin[i];
            }
        }
        for (int changed = 1; changed;) {
            changed = 0;
            for (int i = 0; i < sites; i++)
                if (spin[i] * field(spin, i) < 0) {
                    spin[i] = -spin[i];
                    changed = 1;
                }
        }
        long energy = 0;
        for (int i = 0; i < sites; i++)
            for (int d = 0; d < 3; d++)
                energy -= bond[i][2 * d] * spin[i] * spin[neighbour[i][2 * d]];
        pthread_mutex_lock(&lock);
        if (energy < best_energy) {
            best_energy = energy;
            memcpy(best, spin, sites);
        }
        pthread_mutex_unlock(&lock);
        double took = now() - began, left = stop - (now() - start);
        if (left > 2.2 * took)
            sweeps *= 2;
        else if (left < took)
            break;
    }
    return NULL;
}

int main(void)
{
    start = now();
    if (scanf("%d %lf", &size, &seconds) != 2)
        return 1;
    sites = size * size * size;
    int *coupling = malloc(3 * sites * sizeof *coupling);
    for (int k = 0; k < 3 * sites; k++)
        if (scanf("%d", &coupling[k]) != 1)
            return 1;
    neighbour = malloc(sites * sizeof *neighbour);
    bond = malloc(sites * sizeof *bond);
    for (int z = 0; z < size; z++)
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++) {
                int i = x + size * (y + size * z);
                int up[3] = {(x + 1) % size + size * (y + size * z),
                             x + size * ((y + 1) % size + size * z),
                             x + size * (y + size * ((z + 1) % size))};
                int down[3] = {(x + size - 1) % size + size * (y + size * z),
                               x + size * ((y + size - 1) % size + size * z),
                               x + size * (y + size * ((z + size - 1) % size))};
                for (int d = 0; d < 3; d++) {
                    neighbour[i][2 * d] = up[d];
                    bond[i][2 * d] = coupling[d * sites + i];
                    neighbour[i][2 * d + 1] = down[d];
                    bond[i][2 * d + 1] = coupling[d * sites + down[d]];
                }
            }
    best = malloc(sites);
    pthread_t thread[THREADS];
    for (long t = 0; t < THREADS; t++)
        pthread_create(&thread[t], NULL, anneal, (void *)t);
    for (int t = 0; t < THREADS; t++)
        pthread_join(thread[t], NULL);
    for (int i = 0; i < sites; i++)
        printf("%d\n", best[i]);
    return 0;
}
