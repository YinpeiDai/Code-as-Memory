# RAX and ASPIRE baselines vs CaM: results

Status: placeholders. CaM columns are the published results; `—` marks
baseline cells not yet run. Cells are successful/total held-out episodes. Every
method uses Opus 5.5 (high effort), the same assigned demonstrations, the same
simulator-attempt budget and the same held-out episodes; see [plan.md](plan.md).

## Overall

| Benchmark | Setting | CaM | RAX | ASPIRE |
|---|---|---:|---:|---:|
| RMBench | 50 demos only | 998/1,000 (99.80%) * | — | — |
| RoboMME | 25 demos only | 795/800 (99.38%) | — | — |
| MIKASA VLA suite | up to 250 demos only | 197/250 (78.8%) | — | — |
| MIKASA VLA suite | 50 demos + 50 interactions | 250/250 (100%) | — | — |
| RoboMemArena | 50 demos only | 1,179/1,300 (90.69%) | — | — |
| RoboMemArena | 50 demos + 50 interactions | 1,271/1,300 (97.77%) | — | — |

\* Documented November 11 re-evaluation (`docs/results/rmbench.md`); original
records count 1,000/1,000 and the project README cites 994/1,000. Resolve before
publication.

## Development cost (Opus 5.5 API, USD)

| Benchmark | Setting | CaM | RAX | ASPIRE |
|---|---|---:|---:|---:|
| RMBench | 50 demos only | $22.72 | — | — |
| RoboMME | 25 demos only | $29.44 | — | — |
| MIKASA VLA suite | up to 250 demos only | $20.01 | — | — |
| MIKASA VLA suite | 50 demos + 50 interactions | $33.81 | — | — |
| RoboMemArena | 50 demos only | $77.85 | — | — |
| RoboMemArena | 50 demos + 50 interactions | $278.57 | — | — |

Baseline rows will also report simulator attempts used, simulator steps and
development wall clock per task; evaluation API cost is zero for all methods.

## RMBench, 50 demos only (100 episodes/task)

| Task | CaM | RAX | ASPIRE |
|---|---:|---:|---:|
| `battery_try` | 100/100 | — | — |
| `blocks_ranking_try` | 100/100 | — | — |
| `cover_blocks` | 100/100 | — | — |
| `observe_and_pickup` | 98/100 | — | — |
| `place_block_mat` | 100/100 | — | — |
| `press_button` | 100/100 | — | — |
| `put_back_block` | 100/100 | — | — |
| `rearrange_blocks` | 100/100 | — | — |
| `swap_T` | 100/100 | — | — |
| `swap_blocks` | 100/100 | — | — |
| **Total** | **998/1,000** | — | — |

## RoboMME, 25 demos only (50 episodes/task)

| Task | CaM | RAX | ASPIRE |
|---|---:|---:|---:|
| `BinFill` | 50/50 | — | — |
| `ButtonUnmask` | 50/50 | — | — |
| `ButtonUnmaskSwap` | 50/50 | — | — |
| `InsertPeg` | 50/50 | — | — |
| `MoveCube` | 50/50 | — | — |
| `PatternLock` | 50/50 | — | — |
| `PickHighlight` | 50/50 | — | — |
| `PickXtimes` | 50/50 | — | — |
| `RouteStick` | 50/50 | — | — |
| `StopCube` | 47/50 | — | — |
| `SwingXtimes` | 50/50 | — | — |
| `VideoPlaceButton` | 50/50 | — | — |
| `VideoPlaceOrder` | 48/50 | — | — |
| `VideoRepick` | 50/50 | — | — |
| `VideoUnmask` | 50/50 | — | — |
| `VideoUnmaskSwap` | 50/50 | — | — |
| **Total** | **795/800** | — | — |

## MIKASA VLA suite (50 episodes/task)

| Task | Demos (D250) | CaM D250 | RAX D250 | ASPIRE D250 | CaM D50+I50 | RAX D50+I50 | ASPIRE D50+I50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ShellGameTouch-VLA-v0` | 237 | 50/50 | — | — | 50/50 | — | — |
| `InterceptMedium-VLA-v0` | 56 | 30/50 | — | — | 50/50 | — | — |
| `RememberColor3-VLA-v0` | 250 | 50/50 | — | — | 50/50 | — | — |
| `RememberColor5-VLA-v0` | 250 | 49/50 | — | — | 50/50 | — | — |
| `RememberColor9-VLA-v0` | 246 | 18/50 | — | — | 50/50 | — | — |
| **Total** | 1,039 | **197/250** | — | — | **250/250** | — | — |

D250: up to 250 demos/task, demo-only. D50+I50: 50 demos + 50 interactions/task.

## RoboMemArena (50 episodes/task)

TSR is the success count; CSR is the native completed-stage percentage.

| Task | CaM D50 | CSR | RAX D50 | CSR | ASPIRE D50 | CSR | CaM D50+I50 | CSR | RAX D50+I50 | CSR | ASPIRE D50+I50 | CSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T01_CookiesTomatoBasket` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T02_ButterPopcornBasket` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T03_CreamPuddingBasket` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T04_ButterNonEmptyDrawer` † | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T05_ButterEmptyDrawer` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T06_PourSauceCookiesTwice` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T07_PourSauceFrypanTwice` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T08_ChocolateFrypanPourSauceTwice` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T09_ButterFrypanPourSauceTwice` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T10_PourWineMugTwice` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T11_CookiesTopButterMiddle` | 36/50 | 86.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T12_CookiesChocolateMiddleDrawer` | 38/50 | 92.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T13_CookiesButterMiddleDrawer` | 41/50 | 94.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T14_CookiesChocolateDrawers` | 43/50 | 94.40% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T15_ButterFrypanPourMilkTwice` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T16_PourMilkMugTwice` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T17_ButterChocolateMiddleDrawer` | 37/50 | 91.33% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T18_ChocolateButterCabinet` | 48/50 | 96.00% | — | — | — | — | 48/50 | 96.00% | — | — | — | — |
| `T19_SauceMilkJuiceCabinet` | 20/50 | 51.33% | — | — | — | — | 25/50 | 60.00% | — | — | — | — |
| `T20_CookiesChocolateMicrowave` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T21_ButterChocolateMicrowave` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T22_PourSauceCookiesMicrowave` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T23_CreamPopcornMicrowave` | 41/50 | 88.67% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T24_CookiesPopcornMicrowave` | 50/50 | 100.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| `T25_ButterCreamPlate` | 42/50 | 84.00% | — | — | — | — | 48/50 | 96.00% | — | — | — | — |
| `T26_ChocolateCreamPlate` | 33/50 | 75.00% | — | — | — | — | 50/50 | 100.00% | — | — | — | — |
| **Total** | **1,179/1,300** | **94.34%** | — | — | — | — | **1,271/1,300** | **98.15%** | — | — | — | — |

† T04 uses 32 demos and 32 interactions in every method.

## Sources

CaM: `docs/results.md`, `docs/results/{rmbench,robomme,mikasa_robo,robomemarena}.md`
at `a1e94c2`. Baselines: `/data/daiyp/CaM_baselines/runs/<campaign>/<method>/<benchmark>/<setting>/evaluation/`.
