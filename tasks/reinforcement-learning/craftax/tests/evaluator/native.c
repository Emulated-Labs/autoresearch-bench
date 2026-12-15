// Full Craftax worlds and the policy network in C, for training (task_vector, task_step) and for the
// evaluation a grade runs (task_evaluate). An episode ends before PufferLib's own auto-reset, so the
// final achievements belong to the world that was played, terminal actions included.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xmmintrin.h>
#define CRAFTAX_ENABLE_ENV_IMPL
#include "craftax.h"
#include "puffernet.h"
#include "step_crafting.h"
#include "step_spawn_mobs.h"
#include "step_update_mobs.h"
#include "task_config.h"

typedef struct {
  Craftax env;
  uint32_t seed;
  int kind, tick, finished;
  float score;
  float observations[TASK_OBS];
  float rewards[1], terminals[1];
} World;

static void world_observe(World *w) {
  craftax_encode_native_observation(w->env.state, w->observations);
  // Normalize categorical magnitudes without discarding any observation.
  for (int cell = 0; cell < 99; cell++) {
    w->observations[cell * 8] /= 37.0f;
    w->observations[cell * 8 + 1] /= 5.0f;
    for (int ch = 3; ch < 8; ch++)
      w->observations[cell * 8 + ch] /= 8.0f;
  }
}

static float world_score(World *w) {
  float earned = 0, total = 0;
  for (int i = 0; i < CRAFTAX_NUM_ACHIEVEMENTS; i++) {
    float weight = CRAFTAX_ACHIEVEMENT_REWARD_MAP[i];
    total += weight;
    earned += weight * w->env.state->achievements[i];
  }
  return earned / total;
}

static pthread_once_t template_once = PTHREAD_ONCE_INIT;
static int world_init(World *w, uint32_t seed, int kind) {
  if (kind != 0)
    return -1;
  w->seed = seed;
  w->kind = kind;
  w->env.seed = seed;
  pthread_once(&template_once, craftax_wg_init_cell_templates);
  c_init(&w->env);
  if (!w->env.state)
    return -1;
  world_observe(w);
  return 0;
}

static void world_step(World *w, const int *actions) {
  float before = world_score(w);
  CraftaxThreefryKey step_key, step_rng, reset_key;
  craftax_threefry_split(w->env.rng_key, &w->env.rng_key, &step_key);
  craftax_threefry_split(step_key, &step_rng, &reset_key);
  float reward =
      craftax_gameplay_step_native(w->env.state, actions[0], step_rng);
  w->tick++;
  w->finished =
      craftax_is_game_over_native(w->env.state) || w->tick >= TASK_CAP;
  w->score = world_score(w);
  w->rewards[0] = reward;
  w->terminals[0] = w->finished;
  // State achievements are monotonic in this single life.
  if (w->score + 1e-6f < before)
    abort();
  world_observe(w);
}

static void world_close(World *w) { c_close(&w->env); }

// The library's interface, called through ctypes from runtime.py and the starter.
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

// Subnormal floats are read and written as zero while the network runs (DAZ and FTZ), in the
// calling thread only, and the game itself runs with the thread's own setting, as it does in
// training. Arithmetic on subnormals is many times slower, and a network made of tiny weights
// would otherwise slow the evaluation by more than fifteen times. A weight or a product below
// FLT_MIN counts as zero.
#define FLUSH_SUBNORMALS 0x8040
static PufferNet *make_policy(const float *weights, int h, int layers,
                              int agents) {
  Weights w = {.data = (float *)weights,
               .size = (TASK_OBS + TASK_LOGITS + 1) * h + 3 * layers * h * h};
  int sizes[TASK_HEADS] = TASK_ACTION_SIZES;
  return make_puffernet(&w, agents, TASK_OBS, h, layers, sizes, TASK_HEADS);
}
API int task_evaluate(const uint32_t *seeds, const int *kinds, int count,
                      const float *weights, int h, int layers, int limit,
                      float *scores, int *lengths) {
  if (count < 1 || count > 64 || limit < 1 || limit > TASK_CAP)
    return -1;
  int agents = count * TASK_PLAYERS, status = 0, active = count,
      initialized = 0;
  unsigned int csr = _mm_getcsr();
  PufferNet *net = make_policy(weights, h, layers, agents);
  World *worlds = calloc(count, sizeof(World));
  float *obs = calloc((size_t)agents * TASK_OBS, sizeof(float));
  int *actions = calloc((size_t)agents * TASK_HEADS, sizeof(int));
  if (!worlds || !obs || !actions) {
    status = -1;
    goto cleanup;
  }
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
    _mm_setcsr(csr | FLUSH_SUBNORMALS);
    linear(net->encoder, obs);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
    _mm_setcsr(csr);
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
  _mm_setcsr(csr);
  return status;
}
API void task_logits(const float *weights, int h, int layers, const float *obs,
                     int steps, float *out) {
  unsigned int csr = _mm_getcsr();
  _mm_setcsr(csr | FLUSH_SUBNORMALS);
  PufferNet *net = make_policy(weights, h, layers, 1);
  for (int t = 0; t < steps; t++) {
    linear(net->encoder, (float *)obs + t * TASK_OBS);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
    memcpy(out + t * (TASK_LOGITS + 1), net->decoder->output,
           (TASK_LOGITS + 1) * sizeof(float));
  }
  free_puffernet(net);
  _mm_setcsr(csr);
}
