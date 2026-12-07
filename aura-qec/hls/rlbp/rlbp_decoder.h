// RL-BP decoder kernel for Vitis HLS.
//
// Normalised min-sum belief propagation on the detector error model with
//   * zero-syndrome fast path (0 iterations),
//   * convergence early exit (leave at the first iteration whose hard
//     decision explains the syndrome),
//   * a reinforcement-learned halting policy (HALT_TABLE lookup) that hands
//     hopeless shots to the OSD fallback early.
//
//   * OSD-0 fallback in hardware for halted / budget-exhausted shots.
//
// Port of aura.decoding.bp.MinSumBP + aura.decoding.policy.QHaltingPolicy +
// aura.decoding.osd.osd0. One shot per call; the kernel returns the final
// logical prediction.
#ifndef RLBP_DECODER_H
#define RLBP_DECODER_H

// BB-72 has 2,232 variables: the packed hard-decision word is wider than ap_int's default 1024-bit limit
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 4096
#endif
#include <ap_int.h>
#include "rlbp_graph.h"

typedef ap_uint<RLBP_NUM_CHECKS> syn_t;   // bit c = detection event on check c
typedef ap_uint<RLBP_NUM_VARS> vbits_t;   // bit v = error mechanism v

// ---- LLR arithmetic --------------------------------------------------------
// Default: float  -> bit-exact against the Python golden model.
// -DRLBP_FIXED    -> ap_fixed (much cheaper on the FPGA; compare LER, not bits).
#ifdef RLBP_FIXED
#include <ap_fixed.h>
// Width/integer bits are overridable (-DRLBP_LLR_W=.. -DRLBP_LLR_I=..). Saturation
// is required (sums of LLRs must not wrap); truncation instead of rounding saves
// an adder per operation.
// Default 10 bits: range +-32, step 1/16. On surface:3 every width from 16 down
// to 8 bits gave the same LER (within 0.2%) on the golden vectors.
#ifndef RLBP_LLR_W
#define RLBP_LLR_W 10
#endif
#ifndef RLBP_LLR_I
#define RLBP_LLR_I 6
#endif
#ifndef RLBP_LLR_Q
#define RLBP_LLR_Q AP_TRN
#endif
typedef ap_fixed<RLBP_LLR_W, RLBP_LLR_I, RLBP_LLR_Q, AP_SAT> llr_t;
#define RLBP_LLR_INF llr_t(4096.0)                // saturates to the largest value
#else
typedef float llr_t;
#define RLBP_LLR_INF __builtin_huge_valf()
#endif

// OSD input (aura.decoding.MinSumBP posterior_avg): 1 = posterior of the last BP
// iteration, 2 = mean of the last two iterations (cancels the period-2 oscillation
// of BP on BB codes; costs one extra LLR register per variable).
#ifndef RLBP_POST_AVG
#define RLBP_POST_AVG 1
#endif

// Oscillation-aware memory (aura.decoding.MinSumBP memory_table, OAM-BP). RLBP_MEM = 1 when
// the exported graph carries a 16-entry memory table: each variable's prior becomes
//   lam_j(t) = (1 - g) PRIOR_j + g * tot_j(t-1),  g = MEM_TABLE[state_j],
//   state = (min(flips in last 4 iterations, 3) * 2 + hard decision) * 2 + (t > RLBP_MEM_SPLIT).
// Cost per variable: one LLR register, a 4-bit flip history, a 16-entry ROM lookup, 2 multiplies.
#ifndef RLBP_MEM
#define RLBP_MEM 0
#endif
// OAM pair (RLBP_PAIR = 1, needs RLBP_MEM = 1): a second core with the check-aware 48-entry
// table RLBP_MEM2_TABLE_INIT runs in lockstep; the lower-weight converged solution is output.
#ifndef RLBP_PAIR
#define RLBP_PAIR 0
#endif
// OAM trio (RLBP_TRIO = 1, needs RLBP_PAIR = 1): a third core with a second 16-entry table
// RLBP_MEM3_TABLE_INIT (trained for diversity on the pair's failures) joins the lockstep loop.
#ifndef RLBP_TRIO
#define RLBP_TRIO 0
#endif
#define RLBP_NCORES (RLBP_TRIO ? 3 : 2)
#ifdef RLBP_FIXED
typedef ap_fixed<12, 2, AP_TRN, AP_SAT> mem_t;   // memory strengths in [-0.25, 0.7], step 1/1024
#else
typedef float mem_t;
#endif

// exit reasons (same codes as aura.decoding.bp)
enum {
    EXIT_TRIVIAL   = 0,   // empty syndrome
    EXIT_CONVERGED = 1,   // hard decision explains the syndrome
    EXIT_HALTED    = 2,   // RL policy stopped BP -> OSD
    EXIT_MAX_ITER  = 3    // budget exhausted (WCET) -> OSD
};

// Top-level function (synthesised). All ports are scalars / packed words.
//   syndrome      detection events, bit c = check c
//   hard          BP hard decision at exit, bit v = variable v
//   obs_bp        logical prediction of the BP hard decision (bit k = observable k)
//   obs           final logical prediction (= obs_bp, or OSD-0 when BP did not converge)
//   iterations    BP iterations spent
//   exit_reason   EXIT_*; OSD-0 ran iff HALTED or MAX_ITER
// -DRLBP_AXI puts every port and the block control on one AXI4-Lite slave.
void rlbp_decode(syn_t syndrome,
                 vbits_t *hard,
                 unsigned int *obs_bp,
                 unsigned int *obs,
                 unsigned char *iterations,
                 unsigned char *exit_reason);

// Policy state encoding (shared with the testbench for unit checks).
unsigned short rlbp_state(int t, int unsat, int unsat0, int stall);

#endif
