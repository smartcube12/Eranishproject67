# ERAN vs alpha-beta-CROWN on mnist_relu_3_50

98 correctly classified MNIST test images (2 misclassified images dropped), eps = 0.01, 0.02, 0.03, 0.04, 392 queries in total.
Times are analysis time per query in seconds, without tool startup.

## Results per method and epsilon

| method | eps | verified | falsified | unknown/timeout | mean time (s) | median time (s) |
|---|---|---|---|---|---|---|
| deepzono | 0.01 | 95 | 0 | 3 | 0.43 | 0.42 |
| deepzono | 0.02 | 79 | 0 | 19 | 0.43 | 0.42 |
| deepzono | 0.03 | 37 | 0 | 61 | 0.43 | 0.43 |
| deepzono | 0.04 | 15 | 0 | 83 | 0.44 | 0.44 |
| deeppoly | 0.01 | 95 | 0 | 3 | 0.06 | 0.06 |
| deeppoly | 0.02 | 82 | 0 | 16 | 0.07 | 0.06 |
| deeppoly | 0.03 | 43 | 0 | 55 | 0.08 | 0.08 |
| deeppoly | 0.04 | 18 | 0 | 80 | 0.09 | 0.09 |
| refinezono | 0.01 | 95 | 0 | 3 | 0.76 | 0.75 |
| refinezono | 0.02 | 79 | 0 | 19 | 1.10 | 1.06 |
| refinezono | 0.03 | 37 | 0 | 61 | 1.58 | 1.60 |
| refinezono | 0.04 | 15 | 0 | 83 | 2.12 | 2.11 |
| abcrown | 0.01 | 96 | 2 | 0 | 0.42 | 0.41 |
| abcrown | 0.02 | 91 | 7 | 0 | 0.58 | 0.42 |
| abcrown | 0.03 | 85 | 13 | 0 | 2.44 | 0.45 |
| abcrown | 0.04 | 63 | 31 | 4 | 4.53 | 0.49 |

## Totals over all queries

4 queries got no answer from any method. The last column leaves them out.

| strategy | answered (verified + falsified) | total time (s) | time without unanswered queries (s) |
|---|---|---|---|
| only deepzono | 226 / 392 | 169.84 | 168.05 |
| only deeppoly | 238 / 392 | 29.28 | 28.90 |
| only refinezono | 226 / 392 | 545.89 | 533.75 |
| only abcrown | 388 / 392 | 781.80 | 558.72 |
| deeppoly, then abcrown if unknown | 388 / 392 | 710.19 | 486.73 |
| perfect selector (fastest answering method per query) | 388 / 392 | 472.51 | 472.13 |

## Fastest method per query (selector labels)

| eps | deepzono | deeppoly | refinezono | abcrown | none |
|---|---|---|---|---|---|
| 0.01 | 0 | 95 | 0 | 3 | 0 |
| 0.02 | 0 | 82 | 0 | 16 | 0 |
| 0.03 | 0 | 43 | 0 | 55 | 0 |
| 0.04 | 0 | 18 | 0 | 76 | 4 |

alpha-beta-CROWN answered 150 queries where DeepPoly returned unknown (97 verified, 53 falsified).

