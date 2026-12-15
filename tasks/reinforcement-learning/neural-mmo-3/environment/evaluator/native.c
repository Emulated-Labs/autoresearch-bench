// Neural MMO 3 worlds of 64 players, stepped for training (task_vector, task_step) and played by a
// policy for evaluation (task_evaluate). Each world has its own seed and its own random state.
#include "nmmo3.h"
#include "puffernet.h"
#include "task_config.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xmmintrin.h>

typedef struct {
  MMO env;
  uint32_t seed;
  int kind, tick, finished;
  float score;
  float observations[TASK_PLAYERS * TASK_OBS];
  float rewards[TASK_PLAYERS], terminals[TASK_PLAYERS];
  float best[TASK_PLAYERS];
} World;

static void world_observe(World *w) {
  for (int i = 0; i < TASK_PLAYERS * TASK_OBS; i++)
    w->observations[i] = w->env.observations[i] / 16.0f;
}

static int world_init(World *w, uint32_t seed, int kind) {
  if (kind < 0 || kind > 2)
    return -1;
  w->seed = seed;
  w->kind = kind;
  MMO *e = &w->env;
  e->rng = seed;
  e->width = e->height = 256;
  e->num_agents = TASK_PLAYERS;
  e->num_enemies = kind == 2 ? 256 : 128;
  e->num_resources = kind == 1 ? 64 : 128;
  e->num_weapons = 64;
  e->num_gems = 32;
  e->tiers = 5;
  e->levels = 40;
  e->x_window = 7;
  e->y_window = 5;
  e->obs_size = TASK_OBS;
  e->teleportitis_prob = .001f;
  e->enemy_respawn_ticks = 10;
  e->item_respawn_ticks = 100;
  e->reward_combat_level = e->reward_prof_level = e->reward_item_level = 1;
  e->reward_market = 0;
  e->reward_death = -1;
  allocate_mmo(e);
  c_reset(e);
  world_observe(w);
  return 0;
}

static void update_progress(World *w) {
  float sum = 0;
  for (int p = 0; p < TASK_PLAYERS; p++) {
    Entity *player = &w->env.players[p];
    float balanced = fminf(player->comb_lvl, player->prof_lvl);
    float progress = fminf(1, fmaxf(0, (balanced - 1) / 39.0f));
    w->best[p] = fmaxf(w->best[p], progress);
    sum += w->best[p];
  }
  w->score = sum / TASK_PLAYERS;
}

static void world_step(World *w, const int *actions) {
  MMO *e = &w->env;
  update_progress(w);
  memset(e->terminals, 0, TASK_PLAYERS * sizeof(float));
  // The observations are cleared before each step, which writes only the cells it fills.
  memset(e->observations, 0, TASK_PLAYERS * TASK_OBS);
  for (int p = 0; p < TASK_PLAYERS; p++)
    e->actions[p] = actions[p];
  c_step(e);
  w->tick++;
  w->finished = w->tick >= TASK_CAP;
  update_progress(w);
  for (int p = 0; p < TASK_PLAYERS; p++) {
    w->rewards[p] = e->rewards[p];
    w->terminals[p] =
        w->finished || e->terminals[p] > 0 || e->players[p].time_alive == 0;
  }
  world_observe(w);
}
static void world_close(World *w) { free_allocated_mmo(&w->env); }

#define API __attribute__((visibility("default")))
static const int action_sizes[TASK_HEADS] = TASK_ACTION_SIZES;

static uint32_t next_seed(uint32_t *state) {
  *state += UINT32_C(0x9e3779b9);
  uint32_t z = *state;
  z = (z ^ (z >> 16)) * UINT32_C(0x85ebca6b);
  z = (z ^ (z >> 13)) * UINT32_C(0xc2b2ae35);
  return z ^ (z >> 16);
}

typedef struct {
  int worlds;
  World *world;
  uint32_t *rng;
} Vector;
API void task_close(Vector *v) {
  if (!v)
    return;
  for (int i = 0; i < v->worlds; i++)
    world_close(&v->world[i]);
  free(v->world);
  free(v->rng);
  free(v);
}
API void *task_vector(int agents, uint32_t seed, float *observations) {
  if (agents < TASK_PLAYERS || agents > 2048 || agents % TASK_PLAYERS)
    return NULL;
  Vector *v = calloc(1, sizeof(*v));
  if (!v)
    return NULL;
  int count = agents / TASK_PLAYERS;
  v->world = calloc(count, sizeof(World));
  v->rng = calloc(count, sizeof(uint32_t));
  if (!v->world || !v->rng) {
    task_close(v);
    return NULL;
  }
  for (int i = 0; i < count; i++) {
    v->rng[i] = next_seed(&seed);
    v->worlds = i + 1;
    if (world_init(&v->world[i], next_seed(&v->rng[i]), i % TASK_KINDS)) {
      task_close(v);
      return NULL;
    }
    memcpy(observations + (size_t)i * TASK_PLAYERS * TASK_OBS,
           v->world[i].observations, TASK_PLAYERS * TASK_OBS * sizeof(float));
  }
  return v;
}
API int task_step(Vector *v, const int *actions, float *observations,
                  float *rewards, float *terminals, float *scores) {
  int agents = v->worlds * TASK_PLAYERS;
  for (int i = 0; i < agents; i++)
    for (int h = 0; h < TASK_HEADS; h++)
      if (actions[i * TASK_HEADS + h] < 0 ||
          actions[i * TASK_HEADS + h] >= action_sizes[h])
        return -1;
  int error = 0;
#pragma omp parallel for schedule(static) reduction(| : error)
  for (int i = 0; i < v->worlds; i++) {
    World *w = &v->world[i];
    world_step(w, actions + i * TASK_PLAYERS * TASK_HEADS);
    for (int p = 0; p < TASK_PLAYERS; p++) {
      int a = i * TASK_PLAYERS + p;
      rewards[a] = w->rewards[p];
      terminals[a] = w->terminals[p];
      scores[a] = w->score;
    }
    if (w->finished) {
      int kind = w->kind;
      world_close(w);
      memset(w, 0, sizeof(*w));
      error |= world_init(w, next_seed(&v->rng[i]), kind) != 0;
    }
    memcpy(observations + (size_t)i * TASK_PLAYERS * TASK_OBS, w->observations,
           TASK_PLAYERS * TASK_OBS * sizeof(float));
  }
  return error ? -2 : 0;
}

// The policy is evaluated with subnormal numbers flushed to zero (the FTZ and DAZ bits of this
// thread's MXCSR, which OpenBLAS's kernels and the math library obey too). Arithmetic on subnormal
// numbers is many times slower on some CPUs than on others, so without this a policy whose
// numbers fall into that range could take ten times longer on one grading host than on another.
#define FLUSH_SUBNORMALS 0x8040
static unsigned int flush_subnormals(void) {
  unsigned int saved = _mm_getcsr();
  _mm_setcsr(saved | FLUSH_SUBNORMALS);
  return saved;
}

static PufferNet *make_policy(const float *weights, int h, int layers,
                              int agents) {
  Weights w = {.data = (float *)weights,
               .size = (TASK_OBS + TASK_LOGITS + 1) * h + 3 * layers * h * h};
  int sizes[TASK_HEADS] = TASK_ACTION_SIZES;
  return make_puffernet(&w, agents, TASK_OBS, h, layers, sizes, TASK_HEADS);
}
// Plays `count` worlds with the policy for up to `limit` steps. Writes each world's score, its
// number of steps and a checksum of every action its players took (64-bit FNV-1a, in the order of
// steps and players), which tells two evaluations that played the same game from two that did not.
API int task_evaluate(const uint32_t *seeds, const int *kinds, int count,
                      const float *weights, int h, int layers, int limit,
                      float *scores, int *lengths, uint64_t *checksums) {
  if (count < 1 || count > 64 || limit < 1 || limit > TASK_CAP)
    return -1;
  int agents = count * TASK_PLAYERS, status = 0, active = count,
      initialized = 0;
  unsigned int saved_csr = flush_subnormals();
  PufferNet *net = make_policy(weights, h, layers, agents);
  World *worlds = calloc(count, sizeof(World));
  float *obs = calloc((size_t)agents * TASK_OBS, sizeof(float));
  int *actions = calloc((size_t)agents * TASK_HEADS, sizeof(int));
  if (!worlds || !obs || !actions) {
    status = -1;
    goto cleanup;
  }
  for (int i = 0; i < count; i++)
    checksums[i] = UINT64_C(0xcbf29ce484222325);
  for (int i = 0; i < count; i++) {
    initialized = i + 1;
    if (world_init(&worlds[i], seeds[i], kinds[i])) {
      status = -1;
      goto cleanup;
    }
  }
  for (int t = 0; t < limit && active; t++) {
    for (int i = 0; i < count; i++)
      memcpy(obs + (size_t)i * TASK_PLAYERS * TASK_OBS, worlds[i].observations,
             TASK_PLAYERS * TASK_OBS * sizeof(float));
    linear(net->encoder, obs);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
    for (int i = 0; i < count; i++) {
      World *w = &worlds[i];
      if (w->finished)
        continue;
      for (int p = 0; p < TASK_PLAYERS; p++) {
        int a = i * TASK_PLAYERS + p;
        float *logits = net->decoder->output + a * (TASK_LOGITS + 1);
        for (int j = 0; j <= TASK_LOGITS; j++)
          if (!isfinite(logits[j])) {
            status = -2;
            goto cleanup;
          }
        int offset = 0;
        for (int head = 0; head < TASK_HEADS; head++) {
          int best = 0;
          for (int j = 1; j < action_sizes[head]; j++)
            if (logits[offset + j] > logits[offset + best])
              best = j;
          actions[a * TASK_HEADS + head] = best;
          checksums[i] = (checksums[i] ^ (uint64_t)best) * UINT64_C(0x100000001b3);
          offset += action_sizes[head];
        }
      }
      world_step(w, actions + i * TASK_PLAYERS * TASK_HEADS);
      for (int p = 0; p < TASK_PLAYERS; p++)
        if (w->terminals[p])
          for (int layer = 0; layer < layers; layer++)
            memset(net->mingru->state +
                       ((size_t)layer * agents + i * TASK_PLAYERS + p) * h,
                   0, h * sizeof(float));
      if (w->finished)
        active--;
    }
  }
  for (int i = 0; i < count; i++) {
    scores[i] = worlds[i].score;
    lengths[i] = worlds[i].tick;
  }
cleanup:
  for (int i = 0; i < initialized; i++)
    world_close(&worlds[i]);
  free(worlds);
  free(obs);
  free(actions);
  free_puffernet(net);
  _mm_setcsr(saved_csr);
  return status;
}
API void task_logits(const float *weights, int h, int layers, const float *obs,
                     int steps, float *out) {
  unsigned int saved_csr = flush_subnormals();
  PufferNet *net = make_policy(weights, h, layers, 1);
  for (int t = 0; t < steps; t++) {
    linear(net->encoder, (float *)obs + t * TASK_OBS);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
    memcpy(out + t * (TASK_LOGITS + 1), net->decoder->output,
           (TASK_LOGITS + 1) * sizeof(float));
  }
  free_puffernet(net);
  _mm_setcsr(saved_csr);
}
