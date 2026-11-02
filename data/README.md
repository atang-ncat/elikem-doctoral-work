# Data

Images are not stored in git.

The Drive copy is local at `../drive-folder/TestAT/Data/` with four class
folders. Filenames look like `OAS1_0268_MR1_mpr-3_127.jpg`.

**Do not train from a random image split, and do not freeze a single
70/15/15 split.** Parse `OAS1_####`, write grouped fold files, and join
public OASIS-1 age, CDR, nWBV, and eTIV. Exclude MMSE from baselines.

When the copy finishes, commit the inventory table and its hash, not the
JPEGs. OASIS-1 volumes are free at oasis-brains.org.
