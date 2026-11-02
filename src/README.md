# Source

Shared code for all three papers.

First module to add: a subject-level OASIS JPEG dataset.

- Parse `OAS1_####` from filenames.
- Stratified split by subject and class.
- Write frozen `train.txt` / `val.txt` / `test.txt` of subject ids.
- At evaluation, aggregate slice logits to one label per subject.

Training scripts come after those split files exist and are committed.
