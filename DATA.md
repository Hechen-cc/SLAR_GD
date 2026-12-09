# Data sources and scope

The repository includes the complete frozen training/evaluation inputs and fixed external cohort as normal files under data/processed/, data/raw/ and data/validation/. Exact file paths and original SHA-256 hashes are listed in reproducibility/essential_inputs.json.

- DisGeNET-derived association benchmark: 8,947 genes, 13,074 diseases, 130,820 known associations and the original official CV10 split.
- Aligned literature vectors and statement counts: frozen LORE-derived inputs. Source publication: https://doi.org/10.1093/bib/bbaf070 ; public source data: https://doi.org/10.5281/zenodo.14607639 . PCA is fitted within the appropriate training design.
- Fixed auxiliary views: retained because the shared feature-generation interface reads them. GO/PPI/HPO features are not passed to the final classifier.
- External cohort: the fixed 150-pair ClinVar association set and supervised-background exclusion inputs.

Publication result summaries and compact comparison fold metrics are in the repository. Full per-query scores, pretrained weights, complete candidate rankings, STRING downloads, and case-resource web snapshots are not included in this repository. Case reconstruction may require obtaining the original resource versions separately. Third-party data retain their provider's terms; complete COSMIC source files are not redistributed here.
