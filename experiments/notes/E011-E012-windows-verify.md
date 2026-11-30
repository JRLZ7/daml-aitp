# Windows notebook verification for E011 and E012

Codex is executing Spencer's ResNet-18 recipes at Jason's request on Windows CPU, using seed 42 and the committed split. E011 compares the adapted notebook 03 with the historical transfer run. E012 resumes its verified checkpoint for notebook 04. The hypothesis is that both workflows can train and reload their checkpoints with the team's shared data interface. Select by validation accuracy with macro F1 as the tie-breaker, including the starting checkpoint for E012. Hardware, software and fitting row order may affect the scores. See D012. Local output parent and INDOOR18_RUN_ID are E011-E012-windows-verify.

## Measured results

- E011-windows-transfer reached 697/1,066 (65.38%). 1066/1,066 predicted labels matched the corresponding archived run. Checkpoint SHA-256: aaad4e21fa3459eb0090a555890316e774c980a9fa8946c8d12ccbcc9fc8531d.
- E012-windows-finetune reached 727/1,066 (68.20%). 1066/1,066 predicted labels matched the corresponding archived run. Checkpoint SHA-256: 9d4f35b69f838d564db219d857081c37cf2917286279171301f182d812693cbc.

Both notebooks executed through their last cell, including their checkpoint reloads. The original CSV archive is intact. These are reruns on the same split. The frozen ResNet-50 remains the reference. Full artifacts and package versions are in the ignored local output directory. Training time is left blank in the registry because the notebooks measured individual stages rather than total wall time.
