/* A simple solver: random spins, then single-spin flips that lower the energy until none is
 * left (a local minimum), repeated from new random spins for half of the time it has. It prints
 * the lowest-energy spins it found. Reads an instance on standard input (see benchmark/instances.py). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

int main(void)
{
    double start = now(), seconds;
    int size;
    if (scanf("%d %lf", &size, &seconds) != 2)
        return 1;
    int sites = size * size * size;
    int *coupling = malloc(3 * sites * sizeof *coupling);
    for (int k = 0; k < 3 * sites; k++)
        if (scanf("%d", &coupling[k]) != 1)
            return 1;

    /* The six neighbours of each site and the coupling to each. */
    int (*neighbour)[6] = malloc(sites * sizeof *neighbour);
    int (*bond)[6] = malloc(sites * sizeof *bond);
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

    signed char *spin = malloc(sites), *best = malloc(sites);
    long best_energy = 1L << 40;
    uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(start * 1e9);
    do {
        for (int i = 0; i < sites; i++)
            spin[i] = (next_random(&state) >> 32) & 1 ? 1 : -1;
        int changed = 1;
        while (changed) {
            changed = 0;
            for (int i = 0; i < sites; i++) {
                int field = 0;
                for (int k = 0; k < 6; k++)
                    field += bond[i][k] * spin[neighbour[i][k]];
                if (spin[i] * field < 0) {
                    spin[i] = -spin[i];
                    changed = 1;
                }
            }
        }
        long energy = 0;
        for (int i = 0; i < sites; i++)
            for (int d = 0; d < 3; d++)
                energy -= bond[i][2 * d] * spin[i] * spin[neighbour[i][2 * d]];
        if (energy < best_energy) {
            best_energy = energy;
            memcpy(best, spin, sites);
        }
    } while (now() - start < 0.5 * seconds);

    for (int i = 0; i < sites; i++)
        printf("%d\n", best[i]);
    return 0;
}
