# Data

Images are not stored in git.

The Drive copy is local at `../drive-folder/TestAT/Data/` with four class
folders. Filenames look like `OAS1_0268_MR1_mpr-3_127.jpg`.

**Do not train from a random image split.** Parse `OAS1_####` as the subject
id, keep all slices and `mpr` repeats of that id in one split, and join public
OASIS-1 age/CDR on that id.

When the copy finishes, write an inventory (subjects per class, slices per
subject) into `processed/` and commit the inventory table, not the JPEGs.
