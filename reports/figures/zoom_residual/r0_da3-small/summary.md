# Gate R0, enhancement #7 zoom_residual [official + trained head], DA3-Small, synthetic val scenes
config sha256 6cf4ed4e8a35 (frozen), groups 300

* R0a: real vs wide grad ratio 1.0355 [1.0297, 1.0437] (7 scenes) -> FAIL
* R0b: real vs virtual grad ratio 1.0016 [0.9991, 1.0032] (7 scenes) -> INCONCLUSIVE
* R0d: real vs wide l1 diff -0.0048 [-0.0064, -0.0033] (7 scenes) -> PASS
* R0c: order real < virtual < wide: False ({"real": 0.018042212953226364, "virtual": 0.01801326470645292, "wide": 0.01742372454534854})
* **R0 = FAIL**

Descriptive (scene means of grad / l1):

```
{
 "all": {
  "real": {
   "grad": 0.018042212953226364,
   "l1": 0.12467644590173976
  },
  "wide": {
   "grad": 0.01742372454534854,
   "l1": 0.12946743068751226
  },
  "virtual": {
   "grad": 0.01801326470645292,
   "l1": 0.1251775648600447
  },
  "real_on_virtual": {
   "grad": 0.017971026642753574,
   "l1": 0.12489572204920742
  },
  "virtual_on_real": {
   "grad": 0.018079830186066015,
   "l1": 0.12497903414797935
  }
 },
 "zoom_2_3": {
  "real": 0.021141025393978836,
  "wide": 0.02052247890553669,
  "virtual": 0.021164228021632973,
  "real_on_virtual": 0.021122107255665705,
  "virtual_on_real": 0.02116194806129528
 },
 "zoom_3_5": {
  "real": 0.015173937829228597,
  "wide": 0.014558446832462662,
  "virtual": 0.015097587853566954,
  "real_on_virtual": 0.015055362203986828,
  "virtual_on_real": 0.015226333236326944
 },
 "source_tartanair": {
  "real": 0.018710634629281846,
  "wide": 0.01808261910388267,
  "virtual": 0.018687682310213016,
  "real_on_virtual": 0.018645112605507084,
  "virtual_on_real": 0.018753892884861196
 },
 "source_vkitti2": {
  "real": 0.014031682896893471,
  "wide": 0.013470357194143747,
  "virtual": 0.013966759083892352,
  "real_on_virtual": 0.013926510866232483,
  "virtual_on_real": 0.01403545399329492
 },
 "delta_abs": {
  "real": 0.02385598369097958,
  "wide": 0.0,
  "virtual": 0.023114331709221007,
  "real_on_virtual": 0.021716202384171386,
  "virtual_on_real": 0.024788008808003116
 },
 "native_over_wide": 2.142857142857143
}
```