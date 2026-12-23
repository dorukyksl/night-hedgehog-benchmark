**Stop only for hedgehogs (cats, rabbits, rats and possums count as idle stops)**

| method | missed, new sites | idle stops reached | missed, unseen project | idle stops reached |
|---|---|---|---|---|
| CLIP, not trained on this task | 74 % (65 to 82) | 6.4 % | 34 % (27 to 42) | 23 % |
| MegaDetector (any animal) | 100 % (100 to 100) | 5.6 % | 100 % (99 to 100) | 12 % |
| small network, fine-tuned | 17 % (11 to 21) | 5.6 % | 14 % (11 to 18) | 9.8 % |
| small network, int8 | 16 % (11 to 21) | 6.6 % | 12 % (8.1 to 16) | 12 % |

**Stop for any animal (only empty pictures count as idle stops)**

| method | missed, new sites | idle stops reached | missed, unseen project | idle stops reached |
|---|---|---|---|---|
| CLIP, not trained on this task | 64 % (54 to 73) | 9.6 % | 22 % (16 to 29) | no empty pictures |
| MegaDetector (any animal) | 14 % (9.5 to 17) | 6.8 % | 23 % (18 to 28) | no empty pictures |
| small network, fine-tuned | 15 % (9.6 to 20) | 5.2 % | 10 % (6.7 to 14) | no empty pictures |
| small network, int8 | 14 % (9.0 to 19) | 6.8 % | 7.9 % (5.0 to 12) | no empty pictures |
