# E085 Higher-resolution ConvNeXt close-call view

D-E085. Reuse the frozen ConvNeXt V2 Large model and its existing 288-pixel
SVM recipe. Score a controlled larger view on eligible close calls. Spencer
requested continued improvement and Codex implements and evaluates the run.

The larger ConvNeXt view was extracted for 37 fitting images. None of the
four rules changed a fitting label, so E077 was retained and its 983/1,066
validation result was reproduced. [Fitting results](../metrics/E085-high-resolution-close-vote-v1/selection.json)
