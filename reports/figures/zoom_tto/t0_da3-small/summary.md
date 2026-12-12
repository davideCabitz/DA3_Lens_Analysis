# Gate T0, enhancement #9 zoom_tto [official + test-time optimisation], DA3-Small, ETH3D + HiRoom, +zoom protocol v2
config sha256 7060a515a7c5 (frozen)

| Gate | Test vs reference | Estimate [CI] | Rule | Decision |
|---|---|---|---|---|
| a | real vs level1, grad ratio | 1.814 [1.592, 2.112] (n=41) | ratio_at_most 0.95 | **FAIL** |
| b | real vs virtual, grad ratio | 0.9873 [0.9822, 0.9918] (n=41) | below 1 | **PASS** |
| c | order real < virtual < level1 (grad) | real 0.003058, virtual 0.003097, level1 0.001686 | point estimates | **does not hold** |
| d | real vs level1, abs_rel diff | 0.003417 [0.002448, 0.00456] (n=41) | at_most 0.005 | **PASS** |

**T0 = FAIL**

Level 1 identical in the real and the virtual run (must be 0): {'scenes': 41, 'max_abs_diff': 0.0}

Scene means of grad (own pairs) by dataset:

```
{
 "eth3d": {
  "real": 0.0013374100955433068,
  "virtual": 0.0013557604914797852,
  "level1": 0.0006080400169742241
 },
 "hiroom": {
  "real": 0.003688582999166204,
  "virtual": 0.003735633890658323,
  "level1": 0.002081159810693927
 }
}
```