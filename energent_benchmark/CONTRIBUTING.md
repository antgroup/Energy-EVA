# Contributing to Energent Benchmark

Describe the affected cases, the proposed change, and its effect on scores
or denominators. Include a representative case for changes to the dataset
or scoring policy.

Keep historical results under their original dataset and scoring versions.
Exclude credentials, raw conversations, and private trading records from
commits.

## Release scope

The [data license](./DATA_LICENSE) specifies which V2 materials are covered
by CC BY 4.0. Build release candidates from those files and any separately
cleared materials. Check for sensitive content and third-party rights before
distribution. Keep historical raw records and private inputs out of release
packages.

Record each edition's release decision in its results manifest. The
`access` field defines the audience, `dataLicense` identifies the data
license, and `formalLeaderboardEligible` records the project's decision on
official inclusion. Keep the original scoring decisions and measurement
records intact when changing release status.

The V1 snapshot is preserved for provenance. Its archived case scores
reproduce the seven displayed rows. The bundled scorer gives different
totals for the six single-agent systems. Case 003 also differs between their
recorded inputs and the bundled suite. Preserve the original results and
identify the applicable case set and scoring revision before any reanalysis.

## Validation

Recompute the case scores and rankings using the [evaluation guide](./index_v2/evaluation/README.md).
Check the results against the report and explain any differences.
