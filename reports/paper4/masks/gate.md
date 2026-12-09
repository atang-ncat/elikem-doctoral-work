# Correspondence gate (all scans)

Scans: 1417; checked slices: 7085; not available: 0.
r (named slice vs cached image, inside head): min 0.9782, 1% 0.9853, 5% 0.9868, median 0.9892.
Named slice beats every alternative (k +- 1, 2; other repeats at k): 7085/7085 slices, 1417/1417 scans.
Best alternative r: median 0.9613, max 0.9916.

Slices with r below 0.98 (the threshold proposed in the second check), inspected: 7, from 2 subjects; identity margin (r named - best alternative) min 0.132.

  subject  session  repeat  slice  r_named  r_best_alternative best_alternative
OAS1_0173        1       1    100 0.979722            0.758906          repeat4
OAS1_0173        1       2    100 0.979913            0.774927          repeat4
OAS1_0173        1       3    100 0.979859            0.779433          repeat4
OAS1_0173        1       4    100 0.979286            0.768366          repeat3
OAS1_0174        1       1    100 0.978167            0.846090          repeat2
OAS1_0174        1       2    100 0.978666            0.818001          slice-1
OAS1_0174        1       3    100 0.978822            0.827857          repeat4

Rule used by --stage build: the named slice wins every comparison and r >= 0.97 (a floor below the observed range; identity, not absolute r, is the test, because a near-identical repeat scan can reach r 0.992).

