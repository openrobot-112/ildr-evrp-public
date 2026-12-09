# Instance subset

9 instances, taken from the full set by hashing the instance id and keeping the first
3 per dataset. Sorting by hash means the sample is not curated: anyone can re-run the
selection and get the same files.

`MANIFEST.json` has the id, source, summary, sha256 and file name of every instance. The
"source" field says whether the instance came from the licensed data or from the bundled
demo source.

The complete instance set and the per-decision logs are not part of this subset; they are
available on reasonable request for non-commercial research.
