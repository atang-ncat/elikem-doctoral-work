# Extraction of explanation maps from Paper 2's 100 studies

Plan section 7b. Descriptive, no hypothesis. Paper 2's files are not changed.

- `maps_extraction.csv`: one row per study, coded on 2026-12-16 by one
  extractor (this project's assistant session).
- `second_reader_sheet.csv`: 20 studies drawn at random with a fixed seed,
  blank, for the second reader, who should not look at the first file.
- `src/paper4_extraction.py` makes the sheet and the tables in
  `reports/paper4/extraction/`, and the agreement once the sheet is filled.

How it was read: the text of each PDF (reference list removed) was searched
for terms on explanation methods, visualisation, interpretability, leakage
and confounding, and the passages found were read in context. Papers were
not read from start to end, and figures were judged from captions and text,
not from the images. This is less than the plan's "each full text is read
again" and is listed as a deviation.

Columns:

- `maps_shown`: y = the paper shows where in the brain its model's decision
  or representation comes from (voxel map or region map or ranking);
  claimed = an explanation method is named as used or planned but no map was
  found; n = neither. Feature-map pictures, t-SNE plots and importance of
  hand-made features are n.
- `map_evaluation`: qualitative (compared with known anatomy in words);
  region-quantitative (numbers per brain region); perturbation (effect of
  removing or changing the input on the output or the map); sanity check;
  reader study; none. Several may apply.
- `leakage_discussed`: overlap of people or scans between training and test
  is named as a problem, or as something the split avoids.
- `other_shortcut_discussed`: a non-disease signal (age, scanner, skull,
  background, spurious features) is named as something a model might use.
- `uncertain`: y = a second reading is advised.
