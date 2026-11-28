#pragma once

// The summed down's separate rows of a prompt's MoE block held as FP16, half the memory (GGML_CUDA_MOE_DOWN_ROWS16=0: F32):
// each value rounded once before the weighted sum of its token's rows. Against the F32 rows, 8 chunks of 4096 tokens,
// the mean KLD is that of a second F32 run (EN 0.0169 against 0.0175, FR 0.0244 / 0.0241, code 0.0037 / 0.0038), and a
// 66 782-token prompt reads at 3371 t/s against 3330 (RX 7900 XT, half the bytes written then read back)
bool ggml_cuda_moe_f16_rows16();
