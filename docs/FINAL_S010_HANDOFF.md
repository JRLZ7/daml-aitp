# Final choice: S010

Keep `submissions/final/E047_MaxViT_XL_uncertainty_S010.csv` as the selected
recipe. Development accuracy is 982/1,066 (92.1201%). Spencer reported 91.71%
official test accuracy; that leaderboard result has not been independently
checked here. No new Kaggle submission was made by this work.

The final checks did not justify a replacement:

| Check | Validation correct |
| --- | ---: |
| S010 development reference | 982 |
| 20% V2 / 80% S010 | 974 |
| 50% V2 / 50% S010 | 969 |
| Fitting-selected V2 linear SVM, by itself | 957 |
| Existing V2 linear head, by itself | 964 |

The ensemble comparisons use the same committed 1,066 validation IDs. Historical
validation results do not become new validation scores for all-data refitted
models. Repeated validation selection remains a limitation.

## Verify the selected prediction file

With the course CSV manifests and Spencer's privately shared member archive:

```bash
python scripts/verify_s010_scores.py --members /path/to/member_probabilities.npz --data-dir /path/to/course-data
```

The data directory must contain `classes.csv`, `test.csv`, and
`sample_submission.csv`. Choose a new `--output-dir` if the default exists.
This command was executed on the supplied real files and reproduced all 1,340
selected labels. It requires no images, weights, GPU, or test labels.

| Artifact | SHA-256 |
| --- | --- |
| Original S009 seven-member probability archive | `4f398abe2f5318e6655ff588c110ca85ce3daf66b4ba6d4c73bbe6f48508758c` |
| Original Windows S010 CSV, CRLF endings | `242144a0db85a723205c7b7f729770bc692b92e4e3bac5b3a6d544dc0133f2cb` |
| Git S010 CSV, LF endings | `019ef87ec469b2874870386461aaf194b1004ca4ad02e554f4a23621f12a3d24` |

Both CSV variants have identical IDs, order, and labels. The verifier writes
`S010_reconstructed_exact.csv` with the original Windows bytes under its ignored
output directory. Existing committed CSVs are preserved.

## Finish the required code submission

Submit the frozen repository snapshot and README through Gradescope, with the
repository URL and exact submitted commit. Include the exact selected CSV and
its actual checksum, Kaggle submission ID or timestamp, team name and members,
experiment summary, AI disclosure, and actual member contributions.

Spencer must provide the final classifier weights and supporting pinned encoders
or an instructor-accessible private link, with checksums. The model assets for
the first five members, ConvNeXt V2 Large and MaxViT XL are referenced by the
F001/F002/F003 records and the S007/S008/S009/S010 lineage. Include the saved E062
uncertainty rule and the exact training/inference code and environments. Use the
recorded training-machine environment; the Mac verification environment is not
a claim about Spencer's Windows setup.

The supplied probability archive proves cached-score reconstruction. It does
**not** replace the trained weights and runnable image inference required by the
competition. Those private weights are not present on this Mac, so a complete
Gradescope asset package has not been verified here. Exclude competition images
and credentials from the package.

Codex implemented and ran the final classifier/blend checks, score replay, and
reproducibility cleanup under Jason's direction. No model weights or predictions
were changed by the final test cleanup.
