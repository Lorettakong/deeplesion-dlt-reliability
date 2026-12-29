# DeepLesion/DLT Longitudinal Trajectory Validation

## Inputs

- DLT matched lesion pairs loaded: 7776
- Graph nodes: 6005
- Graph edges: 7776
- Connected components / candidate lesion tracks: 2117

## Follow-up Length Counts

| Criterion | Number of candidate trajectories |
|---|---:|
| length >= 3 | 811 |
| length = 4 | 195 |
| length >= 4 | 400 |
| length >= 5 | 205 |
| length >= 8 | 43 |

## Exact Length Distribution

2:1306, 3:411, 4:195, 5:78, 6:54, 7:30, 8:13, 9:12, 10:6, 11:3, 12:1, 14:2, 16:1, 17:2, 20:2, 21:1

## Interpretation

If length >= 5 contains dozens to hundreds of trajectories, DeepLesion/DLT can be used as the main real multi-follow-up dataset. If the count is small, keep NLSTt as the main real sparse dataset and use DeepLesion/DLT as an auxiliary validation cohort.
