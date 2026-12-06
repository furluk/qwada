# Two-pass block scores

[简体中文](../zh/precision/two-pass.md)

The prompt path's block selection on Ada, part of [Ada execution and validation](ada.md).

The block scores grow with the context, so from 32K tokens of context the selection takes the two-pass scorer ported from Strata.
`qsa_two_pass_parity --bench` (256 queries a call) on sm_89, against the 3xTF32 scorer: 0.95x at 32K, 1.58x at 128K and 1.68x at 256K tokens of context.

With `--exp qsa_two_pass_check=1`, prompts of 64K, 128K and 240K tokens compared 4.14 million queries with the 3xTF32 scorer.
No query selected other cells, the 336 million blocks scored again matched bit for bit, and every kept single-pass score lay inside its bound (at most 0.18 of it).

Windows Release development ABBA runs used the setup of the [prompt measurements](ada.md#fused-prompt-experts-with-q5_0-down) with a -550 MiB reserve at **450 W**.
Each session read two fresh real-text prompts per length, each followed by 16 greedy tokens; a cell is the mean of four reads.

| Prompt tokens | Read with 3xTF32 scores, ms | Read with two-pass scores, ms |
|---:|---:|---:|
| 32,768 | 5,618 | 5,574 |
| 65,536 | 9,363 | 9,281 |
| 131,072 | 18,765 | 18,301 |
| 245,760 | 37,368 | 35,479 |

The greedy tokens after every prompt were identical in all sessions and in the build before the change.
Shorter contexts keep the 3xTF32 scorer, and decode does not use this path.

A settled query's top-k reads only its short list instead of its whole row: the candidates whose bound reaches the lower end of the cut-off window (`qsa_two_pass.hpp`), 500 to 700 blocks on real prompts.
The threshold and the cells are the row's by construction; `--exp qsa_two_pass_check=1` on 64K and 250K prompts compared 2.5 million queries with no difference, and the greedy tokens after both were identical to the build before.
`qsa_two_pass_parity --bench`: the top-k of a 256-query call takes 26 µs instead of 157 µs at 256K tokens of context.
Development ABBA at **450 W** with `--max-context 1048576`, two reads per build and length:

| Prompt tokens | Read with the row top-k, tok/s | Read with the short lists, tok/s |
|---:|---:|---:|
| 255,454 | 12,847 | 13,345 |
| 511,593 | 10,998 | 11,874 |
| 1,001,442 | 8,107 | 9,737 |

Pass 1 multiplies FP16 operands (m16n8k16, FP32 accumulation) instead of TF32: each norm in the bound covers both the FP16 and the TF32 split, and a value past FP16's range leaves its block without a bound, so its query is scored again in full (`qsa_two_pass.hpp`).
`--exp qsa_two_pass_check=1` on 64K and 250K prompts compared 2.5 million queries with no difference, every kept score inside its bound (at most 0.17 of it), and the greedy tokens after both were identical to the build before.
`qsa_two_pass_parity --bench` at 256K tokens of context: pass 1 takes 137 µs instead of 276 µs, a 256-query call 321 µs instead of 460 µs.
Development ABBA at **450 W** as above:

| Prompt tokens | Read with TF32 pass 1, tok/s | Read with FP16 pass 1, tok/s |
|---:|---:|---:|
| 255,454 | 13,402 | 13,806 |
| 511,593 | 11,874 | 12,592 |
| 1,001,442 | 9,700 | 10,743 |

From 192K tokens of context, pass 1 lists the candidates itself.
A sample of the blocks (every 32nd, at most 5,120) is scored first and gives each query its threshold F; pass 1 then keeps the blocks whose bound reaches F, and the selection reads that list instead of the whole row.
The sample scores are the row's, so F, the candidates and the cells are unchanged (`qsa_two_pass.hpp`); below 192K the test costs pass 1 more than the list saves.
`--exp qsa_two_pass_check=1` on 64K and 250K prompts compared 2.5 million queries with no difference and counted the same candidates and blocks scored again as the build before; the greedy tokens after both were identical.
`qsa_two_pass_parity --bench`, a 256-query call: 295 µs instead of 323 µs at 256K tokens of context, 528 µs instead of 644 µs at 512K and 935 µs instead of 1,178 µs at 1M.
Development ABBA at **450 W** as above:

| Prompt tokens | Read with the row scan, tok/s | Read with listed candidates, tok/s |
|---:|---:|---:|
| 255,454 | 13,794 | 13,831 |
| 511,593 | 12,614 | 12,855 |
| 1,001,442 | 10,750 | 11,336 |

The key norms are taken in FP32 instead of double, every square, sum and root still rounded up, so each stays an upper bound.
`qsa_two_pass_parity --bench`: the norms over 256K tokens of context take 18 µs instead of 225 µs, over 1M 139 µs instead of 911 µs.
They are taken once per layer and prompt chunk, so a long read's 32K-token chunks hide the difference (the reads above moved by under 0.5% in a development ABBA at **450 W**); a short prompt after a long context takes them over the whole context for a few calls.
The bounds grow by a few parts per million: `--exp qsa_two_pass_check=1` on 64K and 250K prompts scored 30 more of 226 million blocks again, with no difference in any query's ids, and the greedy tokens after both were identical.
