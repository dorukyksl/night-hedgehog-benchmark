**Stop only for hedgehogs (cats, rabbits, rats and possums count as idle stops)**

| method | missed, new sites | idle stops reached | missed, unseen project | idle stops reached |
|---|---|---|---|---|
| CLIP, not trained on this task | 73 % (63 to 81) | 6.1 % | 35 % (28 to 43) | 27 % |
| MegaDetector (any animal) | 100 % (100 to 100) | 6.4 % | 100 % (100 to 100) | 12 % |
| small network, fine-tuned | 28 % (21 to 35) | 2.9 % | 23 % (17 to 30) | 10 % |
| small network, int8 | 29 % (22 to 36) | 3.7 % | 23 % (17 to 30) | 14 % |

**Stop for any animal (only empty pictures count as idle stops)**

| method | missed, new sites | idle stops reached | missed, unseen project | idle stops reached |
|---|---|---|---|---|
| CLIP, not trained on this task | 61 % (51 to 71) | 6.3 % | 24 % (17 to 31) | no empty pictures |
| MegaDetector (any animal) | 13 % (9.1 to 18) | 7.8 % | 24 % (19 to 29) | no empty pictures |
| small network, fine-tuned | 19 % (13 to 25) | 7.5 % | 13 % (7.8 to 19) | no empty pictures |
| small network, int8 | 20 % (14 to 26) | 6.7 % | 15 % (9.4 to 21) | no empty pictures |
