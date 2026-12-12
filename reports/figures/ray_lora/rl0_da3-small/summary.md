# Gate RL0, enhancement #8 ray_lora [official + LoRA], DA3-Small, synthetic validation scenes
config sha256 6fbe003e0afa (frozen), groups 300

| Gate | Test vs reference | Estimate [CI] | Rule | Decision |
|---|---|---|---|---|
| a | real vs wide, grad ratio | 0.969 [0.9145, 1.008] (n=7) | ratio_at_most 0.95 | **INCONCLUSIVE** |
| b | real vs virtual, grad ratio | 0.9902 [0.9815, 0.9959] (n=7) | below 1 | **PASS** |
| c | order real < virtual < wide (grad) | real 0.0267, virtual 0.02697, wide 0.02756 | point estimates | **holds** |
| d | real vs wide, l1 diff | -0.01236 [-0.02294, -0.00195] (n=7) | at_most 0.005 | **PASS** |
| e | real vs wide, wide_l1 diff | -0.01312 [-0.0223, -0.004957] (n=7) | at_most 0.005 | **PASS** |

**RL0 = INCONCLUSIVE**

C0 (zero-training check, descriptive):

* joint_c0/joint grad ratio: 0.9964 [0.9784, 1.005] (7 scenes)
* joint_c0/joint l1 diff: -0.526 [-0.6044, -0.4361] (7 scenes)
* joint_c0/wide grad ratio: 0.9748 [0.9611, 0.992] (7 scenes)
* joint_c0/wide l1 diff: 0.2831 [0.2542, 0.3103] (7 scenes)
* joint/wide grad ratio: 0.9783 [0.9608, 1.008] (7 scenes)
* joint/wide l1 diff: 0.8091 [0.7118, 0.8879] (7 scenes)

Scene means per arm:

| arm | grad | l1 (zoom view) | wide_l1 |
|---|---|---|---|
| wide | 0.02603 | 0.1013 | 0.09424 |
| joint | 0.02492 | 0.9407 | 0.1006 |
| joint_c0 | 0.02474 | 0.4508 | 0.1011 |
| real | 0.0238 | 0.09327 | 0.08372 |
| virtual | 0.02402 | 0.09462 | 0.08391 |
| real_on_virtual | 0.02405 | 0.1016 | 0.08367 |
| virtual_on_real | 0.02394 | 0.1014 | 0.08404 |