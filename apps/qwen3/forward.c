#include "qwen3.h"

#include "console.h"
#include "dims.h"
#include "kernels.h"
#include "q3b.h"
#include "snapshot.h"

// Qwen3 forward pass orchestration. Architecture dims come from the blob
// header at runtime; weight pointers are cached per layer at init.
// qwen3_ = Qwen3 NPU kernel, implemented in kernels.S.

#define MAX_LAYERS 32

// Per-layer blob section pointers, indexed by SEC_*.
enum layer_section {
  SEC_INLN,
  SEC_QW,
  SEC_QWS,
  SEC_KW,
  SEC_KWS,
  SEC_VW,
  SEC_VWS,
  SEC_OW,
  SEC_OWS,
  SEC_QN,
  SEC_KN,
  SEC_PTLN,
  SEC_GW,
  SEC_GWS,
  SEC_UW,
  SEC_UWS,
  SEC_DW,
  SEC_DWS,
  SEC_COUNT
};

struct qwen3_model {
  uint32_t n_layers, hidden, inter, n_q_heads, n_kv_heads, head_dim;
  uint32_t vocab, max_pos, n_prompt, eps_bits;
  uint32_t q_dim, kv_dim;
  uint32_t scale_log2e_bits;
  uint32_t kv_head_stride;
  const int8_t *embed;
  const float *embed_s;
  const float *rope_cos;
  const float *rope_sin;
  const float *fin_norm;
  const void *layer_sections[MAX_LAYERS][SEC_COUNT];
};

static struct qwen3_model model __attribute__((section(".bss.scalar")));

static float x_buf[HIDDEN_CAP];
static float h1[HIDDEN_CAP];
static float h2[HIDDEN_CAP];
static float gate_buf[INTER_CAP];
static float up_buf[INTER_CAP];
static float attn_buf[Q_DIM_CAP];
static float q_buf[Q_DIM_CAP];
static float k_buf[KV_DIM_CAP];
static float v_buf[KV_DIM_CAP];
static float logits[VOCAB_CAP];

// The PV kernels consume probabilities and reciprocal scales with scalar loads.
// Decode reuses the first row of the four-row prefill scratch.
struct attention_scratch {
  uint32_t rcp[4];
  float scores[4 * (POS_CAP + 32)];
};
static struct attention_scratch *const scratch = (struct attention_scratch *)ATTN_SPM_BASE;
_Static_assert(ATTN_SPM_BASE + sizeof(*scratch) <= 0x40004000ull, "attention exceeds shared SPM");

// Prefill chunk buffers: up to 32 token rows each, row stride = the vector dim.
#define PREFILL_CHUNK_ROWS 32
static float pf_x[PREFILL_CHUNK_ROWS * HIDDEN_CAP];
static float pf_h1[PREFILL_CHUNK_ROWS * HIDDEN_CAP];
static float pf_h2[PREFILL_CHUNK_ROWS * HIDDEN_CAP];
static float pf_gate[PREFILL_CHUNK_ROWS * INTER_CAP];
static float pf_up[PREFILL_CHUNK_ROWS * INTER_CAP];
static float pf_q[PREFILL_CHUNK_ROWS * Q_DIM_CAP];
static float pf_attn[PREFILL_CHUNK_ROWS * Q_DIM_CAP];
static float pf_k[PREFILL_CHUNK_ROWS * KV_DIM_CAP];
static float pf_v[PREFILL_CHUNK_ROWS * KV_DIM_CAP];
static int8_t pf_xq[PREFILL_CHUNK_ROWS * HIDDEN_CAP];
static float pf_xs[PREFILL_CHUNK_ROWS];

static char *const kv_region = (char *)KV_REGION_BASE;

// K/V are packed by KV head: [layer][k/v][kv_head][pos][head_dim].  The
// decoder and the batched prefill path both walk one head at a time, so a
// head-major layout keeps each key's row contiguous and shrinks the row
// stride from kv_dim*4 to head_dim*4.
static char *kv_k_ptr(uint32_t layer, uint32_t head) {
  return kv_region + (layer * 2 * model.n_kv_heads + head) * model.kv_head_stride;
}

static char *kv_v_ptr(uint32_t layer, uint32_t head) {
  return kv_region + ((layer * 2 + 1) * model.n_kv_heads + head) * model.kv_head_stride;
}

static uint32_t inv_n_bits(uint32_t n) {
  // n is a power of two: 1/n = 2^-ctz(n) in f32.
  uint32_t e = 0;
  while (!(n & 1)) {
    n >>= 1;
    ++e;
  }
  return (127 - e) << 23;
}

static void make_name(char name[8], uint32_t layer, const char *suffix) {
  name[0] = 'l';
  name[1] = '0' + layer / 10;
  name[2] = '0' + layer % 10;
  name[3] = '_';
  int i = 4;
  while (*suffix && i < 8)
    name[i++] = *suffix++;
  while (i < 8)
    name[i++] = 0;
}

static void cache_layer_sections(uint32_t layer) {
  static const char *const names[SEC_COUNT] = {
      "inln", "qw", "qws",  "kw", "kws", "vw", "vws", "ow", "ows",
      "qn",   "kn", "ptln", "gw", "gws", "uw", "uws", "dw", "dws",
  };
  for (int i = 0; i < SEC_COUNT; ++i) {
    char name[8];
    make_name(name, layer, names[i]);
    model.layer_sections[layer][i] = q3b_find_section(name);
  }
}

void qwen3_init(uint32_t n_prompt) {
  const struct q3b_header *h = q3b_header();
  if (h->layout != Q3B_LAYOUT_TILED) panic("unsupported Q3B layout: %u", h->layout);
  model.n_layers = h->n_layers;
  model.hidden = h->hidden;
  model.inter = h->inter;
  model.n_q_heads = h->n_q_heads;
  model.n_kv_heads = h->n_kv_heads;
  model.head_dim = h->head_dim;
  model.vocab = h->vocab;
  model.max_pos = h->max_pos;
  model.n_prompt = n_prompt;
  model.eps_bits = h->eps_bits;
  model.q_dim = model.n_q_heads * model.head_dim;
  model.kv_dim = model.n_kv_heads * model.head_dim;
  // the kernels require dims that are multiples of 32 and rope/score chunks
  // that fit 32-lane vectors; inv_n_bits() computes 1/n as 2^-ctz(n), exact
  // only when n is a power of two. Guest buffers use the capacities in dims.h.
  if (model.n_layers > MAX_LAYERS || model.hidden > HIDDEN_CAP || model.inter > INTER_CAP ||
      model.q_dim > Q_DIM_CAP || model.kv_dim > KV_DIM_CAP || model.max_pos > POS_CAP ||
      model.vocab > VOCAB_CAP || model.hidden == 0 || model.inter == 0 || model.n_q_heads == 0 ||
      model.n_kv_heads == 0 || model.vocab == 0 || model.hidden % 32 != 0 ||
      model.inter % 32 != 0 || model.q_dim % 32 != 0 || model.kv_dim % 32 != 0 ||
      model.vocab % 32 != 0 || model.n_q_heads % model.n_kv_heads != 0 ||
      (model.hidden & (model.hidden - 1)) != 0) {
    panic("unsupported arch dims");
  }
  switch (model.head_dim) {
  case 128: model.scale_log2e_bits = 0x3E0293EEu; break;
  case 64: model.scale_log2e_bits = 0x3E38AA3Bu; break;
  case 32: model.scale_log2e_bits = 0x3E8293EEu; break;
  default: panic("unsupported head_dim: %u", model.head_dim);
  }
  model.kv_head_stride = model.max_pos * model.head_dim * 4;
  if ((uint64_t)2 * model.n_layers * model.n_kv_heads * model.kv_head_stride > KV_REGION_SIZE) {
    panic("kv cache exceeds region");
  }
  model.embed = q3b_find_section("embed\0\0");
  model.embed_s = q3b_find_section("embed_s\0");
  model.rope_cos = q3b_find_section("rope_cos");
  model.rope_sin = q3b_find_section("rope_sin");
  model.fin_norm = q3b_find_section("fin_norm");
  for (uint32_t i = 0; i < model.n_layers; ++i)
    cache_layer_sections(i);
}

static void cache_append(uint32_t layer, uint32_t pos, const float *k, const float *v) {
  for (uint32_t h = 0; h < model.n_kv_heads; ++h) {
    float *kd = (float *)(kv_k_ptr(layer, h) + pos * model.head_dim * 4);
    float *vd = (float *)(kv_v_ptr(layer, h) + pos * model.head_dim * 4);
    qwen3_copy_head(kd, k + h * model.head_dim, model.head_dim);
    qwen3_copy_head(vd, v + h * model.head_dim, model.head_dim);
  }
}

// Mask on the NPU so tail writes stay ordered with the preceding score stores.
static void softmax_row(float *row, uint32_t n_padded, uint32_t n_keys, uint32_t *rcp) {
  if (n_keys & 31u) {
    qwen3_softmax_exp_masked(row, n_padded, n_keys, model.scale_log2e_bits, rcp);
  } else {
    qwen3_softmax_exp(row, n_padded, model.scale_log2e_bits, rcp);
  }
}

static void attention(uint32_t layer, uint32_t pos, const float *q, float *attn) {
  float *scores = scratch->scores;
  const uint32_t group = model.n_q_heads / model.n_kv_heads;
  const uint32_t n_keys = pos + 1;
  const uint32_t n_padded = (n_keys + 31) & ~31u;
  for (uint32_t h = 0; h < model.n_q_heads; ++h) {
    const uint32_t kvh = h / group;
    const char *kb = kv_k_ptr(layer, kvh);
    const char *vb = kv_v_ptr(layer, kvh);
    qwen3_scores(q + h * model.head_dim, kb, model.head_dim * 4, scores, n_keys, model.head_dim);
    softmax_row(scores, n_padded, n_keys, scratch->rcp);
    qwen3_wait_spm();
    qwen3_pv(vb, model.head_dim * 4, scores, attn + h * model.head_dim, n_keys, model.head_dim,
             scratch->rcp[0]);
  }
}

// Prefill attention groups four consecutive query rows per head.  K is loaded
// once per key for the group; rows with a shorter causal prefix mask the extra
// scores with -inf before softmax.  The per-row score order is unchanged.
static void attention_rows(uint32_t layer, uint32_t base_pos, const float *q, float *attn,
                           uint32_t rows) {
  float *scores = scratch->scores;
  const uint32_t group = model.n_q_heads / model.n_kv_heads;
  for (uint32_t h = 0; h < model.n_q_heads; ++h) {
    const uint32_t kvh = h / group;
    const char *kb = kv_k_ptr(layer, kvh);
    const char *vb = kv_v_ptr(layer, kvh);
    uint32_t r = 0;
    for (; r + 4 <= rows; r += 4) {
      const uint32_t n_keys_max = base_pos + r + 4;
      const uint32_t n_padded_max = (n_keys_max + 31) & ~31u;
      qwen3_scores4(q + r * model.q_dim + h * model.head_dim, model.q_dim * 4, kb,
                    model.head_dim * 4, scores, n_keys_max, model.head_dim);
      for (uint32_t rr = 0; rr < 4; ++rr) {
        const uint32_t n_keys = base_pos + r + rr + 1;
        const uint32_t n_padded = (n_keys + 31) & ~31u;
        float *row = scores + rr * n_padded_max;
        softmax_row(row, n_padded, n_keys, &scratch->rcp[rr]);
        // qwen3_pv4 uses the group's max key count; keys beyond this row's
        // padded softmax block were not exponentiated and must be zero.
        if (n_keys_max > n_padded) qwen3_mask_tail_zero(row + n_padded, 0);
      }
      qwen3_wait_spm();
      qwen3_pv4(vb, model.head_dim * 4, scores, attn + r * model.q_dim + h * model.head_dim,
                n_keys_max, model.head_dim, scratch->rcp, model.q_dim * 4);
    }
    for (; r < rows; ++r) {
      const uint32_t n_keys = base_pos + r + 1;
      const uint32_t n_padded = (n_keys + 31) & ~31u;
      qwen3_scores(q + r * model.q_dim + h * model.head_dim, kb, model.head_dim * 4, scores, n_keys,
                   model.head_dim);
      softmax_row(scores, n_padded, n_keys, scratch->rcp);
      qwen3_wait_spm();
      qwen3_pv(vb, model.head_dim * 4, scores, attn + r * model.q_dim + h * model.head_dim, n_keys,
               model.head_dim, scratch->rcp[0]);
    }
  }
}

#if QWEN3_SNAPSHOT
static int snapshot_enabled __attribute__((section(".bss.scalar")));

static void snapshot_capture_layer0(void) {
  snapshot_add("l0_x", SNAPSHOT_F32, x_buf, model.hidden);
  snapshot_add("l0_q", SNAPSHOT_F32, q_buf, model.q_dim);
  snapshot_add("l0_k", SNAPSHOT_F32, k_buf, model.kv_dim);
  snapshot_add("l0_v", SNAPSHOT_F32, v_buf, model.kv_dim);
  snapshot_add("l0_attn", SNAPSHOT_F32, attn_buf, model.q_dim);
  snapshot_add("l0_h1", SNAPSHOT_F32, h1, model.hidden);
  snapshot_add("l0_gate", SNAPSHOT_F32, gate_buf, model.inter);
  snapshot_add("l0_up", SNAPSHOT_F32, up_buf, model.inter);
  snapshot_add("l0_h2", SNAPSHOT_F32, h2, model.hidden);
}

static void snapshot_capture_final(void) {
  snapshot_add("fin_h1", SNAPSHOT_F32, h1, model.hidden);
  snapshot_add("logits", SNAPSHOT_F32, logits, model.vocab);
}
#endif

static uint32_t qwen3_forward_impl(uint32_t token, uint32_t pos, int want_logits,
                                   int update_cache) {
  uint32_t xs;
  qwen3_embed(model.embed, model.embed_s, token, x_buf, model.hidden, model.vocab);
  for (uint32_t L = 0; L < model.n_layers; ++L) {
    const void **sec = model.layer_sections[L];
    qwen3_rmsnorm(x_buf, sec[SEC_INLN], h1, model.hidden, model.eps_bits, inv_n_bits(model.hidden));
    // q/k/v share one activation quantization; the tiles stay resident
    xs = qwen3_quant_act(h1, model.hidden);
    qwen3_matvec_q(sec[SEC_QW], sec[SEC_QWS], q_buf, model.q_dim, model.hidden, xs);
    qwen3_matvec_q(sec[SEC_KW], sec[SEC_KWS], k_buf, model.kv_dim, model.hidden, xs);
    qwen3_matvec_q(sec[SEC_VW], sec[SEC_VWS], v_buf, model.kv_dim, model.hidden, xs);
    const float *cos_p = model.rope_cos + pos * (model.head_dim / 2);
    const float *sin_p = model.rope_sin + pos * (model.head_dim / 2);
    for (uint32_t h = 0; h < model.n_q_heads; ++h) {
      if (model.head_dim >= 64) {
        qwen3_rmsnorm_rope(q_buf + h * model.head_dim, sec[SEC_QN], cos_p, sin_p, model.head_dim,
                           model.eps_bits, inv_n_bits(model.head_dim));
      } else {
        qwen3_rmsnorm(q_buf + h * model.head_dim, sec[SEC_QN], q_buf + h * model.head_dim,
                      model.head_dim, model.eps_bits, inv_n_bits(model.head_dim));
        qwen3_rope(q_buf + h * model.head_dim, cos_p, sin_p, model.head_dim);
      }
    }
    for (uint32_t h = 0; h < model.n_kv_heads; ++h) {
      if (model.head_dim >= 64) {
        qwen3_rmsnorm_rope(k_buf + h * model.head_dim, sec[SEC_KN], cos_p, sin_p, model.head_dim,
                           model.eps_bits, inv_n_bits(model.head_dim));
      } else {
        qwen3_rmsnorm(k_buf + h * model.head_dim, sec[SEC_KN], k_buf + h * model.head_dim,
                      model.head_dim, model.eps_bits, inv_n_bits(model.head_dim));
        qwen3_rope(k_buf + h * model.head_dim, cos_p, sin_p, model.head_dim);
      }
    }
    if (update_cache) cache_append(L, pos, k_buf, v_buf);
    attention(L, pos, q_buf, attn_buf);
    xs = qwen3_quant_act(attn_buf, model.q_dim);
    qwen3_matvec_q(sec[SEC_OW], sec[SEC_OWS], h2, model.hidden, model.q_dim, xs);
    qwen3_add(x_buf, h2, model.hidden);
    qwen3_rmsnorm(x_buf, sec[SEC_PTLN], h1, model.hidden, model.eps_bits, inv_n_bits(model.hidden));
    // gate/up share one activation quantization
    xs = qwen3_quant_act(h1, model.hidden);
    qwen3_matvec_q(sec[SEC_GW], sec[SEC_GWS], gate_buf, model.inter, model.hidden, xs);
    qwen3_matvec_q(sec[SEC_UW], sec[SEC_UWS], up_buf, model.inter, model.hidden, xs);
    qwen3_silu_mul(gate_buf, up_buf, gate_buf, model.inter);
    xs = qwen3_quant_act(gate_buf, model.inter);
    qwen3_matvec_q(sec[SEC_DW], sec[SEC_DWS], h2, model.hidden, model.inter, xs);
    qwen3_add(x_buf, h2, model.hidden);
#if QWEN3_SNAPSHOT
    if (L == 0 && snapshot_enabled) snapshot_capture_layer0();
#endif
  }
  if (!want_logits) return 0;
  qwen3_rmsnorm(x_buf, model.fin_norm, h1, model.hidden, model.eps_bits, inv_n_bits(model.hidden));
  xs = qwen3_quant_act(h1, model.hidden);
  qwen3_matvec_q(model.embed, model.embed_s, logits, model.vocab, model.hidden, xs);
#if QWEN3_SNAPSHOT
  if (snapshot_enabled) snapshot_capture_final();
#endif
  return qwen3_argmax(logits, model.vocab);
}

uint32_t qwen3_forward(uint32_t token, uint32_t pos, int want_logits) {
  return qwen3_forward_impl(token, pos, want_logits, 1);
}

#if QWEN3_SNAPSHOT
void qwen3_snapshot_last_prompt(uint32_t token, uint32_t pos) {
  snapshot_enabled = 1;
  (void)qwen3_forward_impl(token, pos, 1, 0);
  snapshot_enabled = 0;
}
#endif

// Prefill for all n prompt tokens (positions [0, n)): projections run as
// batched MMA over up-to-32-row token chunks; rmsnorm/rope/attention/silu/add
// keep the per-row vector kernels. Only the last row is finished through the
// final norm and lm-head. The numerics match the per-token path bit for bit
// (same per-row scales, exact i32 accumulation, same epilogue order).
uint32_t qwen3_prefill(const uint32_t *tokens, uint32_t n) {
  if (n == 0) panic("empty prefill");
  for (uint32_t base = 0; base < n; base += PREFILL_CHUNK_ROWS) {
    const uint32_t chunk_rows = n - base < PREFILL_CHUNK_ROWS ? n - base : PREFILL_CHUNK_ROWS;
    for (uint32_t t = 0; t < chunk_rows; ++t)
      qwen3_embed(model.embed, model.embed_s, tokens[base + t], pf_x + t * model.hidden,
                  model.hidden, model.vocab);
    for (uint32_t L = 0; L < model.n_layers; ++L) {
      const void **sec = model.layer_sections[L];
      for (uint32_t t = 0; t < chunk_rows; ++t)
        qwen3_rmsnorm(pf_x + t * model.hidden, sec[SEC_INLN], pf_h1 + t * model.hidden,
                      model.hidden, model.eps_bits, inv_n_bits(model.hidden));
      qwen3_quant_rows(pf_h1, model.hidden, pf_xq, pf_xs, chunk_rows);
      qwen3_matmul_q(sec[SEC_QW], sec[SEC_QWS], pf_xq, pf_xs, pf_q, model.q_dim, model.hidden,
                     chunk_rows);
      qwen3_matmul_q(sec[SEC_KW], sec[SEC_KWS], pf_xq, pf_xs, pf_k, model.kv_dim, model.hidden,
                     chunk_rows);
      qwen3_matmul_q(sec[SEC_VW], sec[SEC_VWS], pf_xq, pf_xs, pf_v, model.kv_dim, model.hidden,
                     chunk_rows);
      for (uint32_t t = 0; t < chunk_rows; ++t) {
        const float *cos_p = model.rope_cos + (base + t) * (model.head_dim / 2);
        const float *sin_p = model.rope_sin + (base + t) * (model.head_dim / 2);
        for (uint32_t h = 0; h < model.n_q_heads; ++h) {
          float *qh = pf_q + t * model.q_dim + h * model.head_dim;
          if (model.head_dim >= 64) {
            qwen3_rmsnorm_rope(qh, sec[SEC_QN], cos_p, sin_p, model.head_dim, model.eps_bits,
                               inv_n_bits(model.head_dim));
          } else {
            qwen3_rmsnorm(qh, sec[SEC_QN], qh, model.head_dim, model.eps_bits,
                          inv_n_bits(model.head_dim));
            qwen3_rope(qh, cos_p, sin_p, model.head_dim);
          }
        }
        for (uint32_t h = 0; h < model.n_kv_heads; ++h) {
          float *kh = pf_k + t * model.kv_dim + h * model.head_dim;
          if (model.head_dim >= 64) {
            qwen3_rmsnorm_rope(kh, sec[SEC_KN], cos_p, sin_p, model.head_dim, model.eps_bits,
                               inv_n_bits(model.head_dim));
          } else {
            qwen3_rmsnorm(kh, sec[SEC_KN], kh, model.head_dim, model.eps_bits,
                          inv_n_bits(model.head_dim));
            qwen3_rope(kh, cos_p, sin_p, model.head_dim);
          }
        }
        cache_append(L, base + t, pf_k + t * model.kv_dim, pf_v + t * model.kv_dim);
      }
      attention_rows(L, base, pf_q, pf_attn, chunk_rows);
      qwen3_quant_rows(pf_attn, model.q_dim, pf_xq, pf_xs, chunk_rows);
      qwen3_matmul_q(sec[SEC_OW], sec[SEC_OWS], pf_xq, pf_xs, pf_h2, model.hidden, model.q_dim,
                     chunk_rows);
      for (uint32_t t = 0; t < chunk_rows; ++t)
        qwen3_add(pf_x + t * model.hidden, pf_h2 + t * model.hidden, model.hidden);
      for (uint32_t t = 0; t < chunk_rows; ++t)
        qwen3_rmsnorm(pf_x + t * model.hidden, sec[SEC_PTLN], pf_h1 + t * model.hidden,
                      model.hidden, model.eps_bits, inv_n_bits(model.hidden));
      qwen3_quant_rows(pf_h1, model.hidden, pf_xq, pf_xs, chunk_rows);
      qwen3_matmul_q(sec[SEC_GW], sec[SEC_GWS], pf_xq, pf_xs, pf_gate, model.inter, model.hidden,
                     chunk_rows);
      qwen3_matmul_q(sec[SEC_UW], sec[SEC_UWS], pf_xq, pf_xs, pf_up, model.inter, model.hidden,
                     chunk_rows);
      for (uint32_t t = 0; t < chunk_rows; ++t)
        qwen3_silu_mul(pf_gate + t * model.inter, pf_up + t * model.inter,
                       pf_gate + t * model.inter, model.inter);
      qwen3_quant_rows(pf_gate, model.inter, pf_xq, pf_xs, chunk_rows);
      qwen3_matmul_q(sec[SEC_DW], sec[SEC_DWS], pf_xq, pf_xs, pf_h2, model.hidden, model.inter,
                     chunk_rows);
      for (uint32_t t = 0; t < chunk_rows; ++t)
        qwen3_add(pf_x + t * model.hidden, pf_h2 + t * model.hidden, model.hidden);
    }
  }

  const uint32_t last_row = (n - 1) % PREFILL_CHUNK_ROWS;
  const float *last_x = pf_x + last_row * model.hidden;
  qwen3_rmsnorm(last_x, model.fin_norm, h1, model.hidden, model.eps_bits, inv_n_bits(model.hidden));
  const uint32_t xs = qwen3_quant_act(h1, model.hidden);
  qwen3_matvec_q(model.embed, model.embed_s, logits, model.vocab, model.hidden, xs);
  return qwen3_argmax(logits, model.vocab);
}
