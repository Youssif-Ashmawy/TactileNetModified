Goal
----
This document describes how the 29 lines in test.jsonl were populated so that evaluation can be reproduced.


Source for prompt templates
---------------------------
The instruct-tuned-sd model’s prompt templates were taken from / aligned with:
/home/student/khan/projects_ak/data/tactile_dataset/metadata.jsonl


Section definitions
-------------------
Lines 1–5: 5 Examples excluded from training, prompts adapted to the baseline model's template.

Lines 6–17: 12 new examples directly from training (unchanged)

Note: From the results of lines 1–17, the 6 strongest-performing examples were selected using interpretation-based criteria

Lines 18–23: Light prompt variations on the selected strong examples

Lines 24–29: Reference-image variations with the prompt held constant on the selected strong examples


Summary
-------
test.jsonl was structured so that (1) adapted exclusion examples, (2) unchanged training examples, (3) targeted prompt variations ,and (4) targeted reference variations can be evaluated separately and transparently.
