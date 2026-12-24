# Dataset Analysis

## Source

Official repository: https://github.com/Sanvitha174/Mars-Shot-X-Dataset-

Branch inspected: `main`
Commit inspected: `35877710cd66c2dfb1cf577fdd0c3b4a61b1d083`

The repository was cloned locally and contains a `Training/` directory only.

## Verified structure

- Total files: 5,712
- Formats: 5,712 `.jpg` files
- All checked images passed Pillow verification
- Classes:
  - glioma: 1,321
  - meningioma: 1,339
  - notumor: 1,595
  - pituitary: 1,457

## Image properties

The images are mixed RGB, grayscale and a few alternate Pillow modes. Dimensions vary widely; the most common size is 512 x 512 with 3,955 images.

## Duplicates and corruption

- Exact SHA-256 duplicate groups: 148
- Duplicate occurrences beyond the first copy: 191
- Cross-class duplicate groups: 0
- Corrupted or unreadable images: 0

The training pipeline removes exact duplicates while retaining the first copy.

Verified split sizes after deduplication: train 3,863, validation 829, test 829.
Cross-split exact-file overlap: 0 between train/validation, 0 between train/test, and 0 between validation/test.

## Splits and identifiers

- No existing train/validation/test split was found.
- No patient identifiers or scan identifiers were exposed.
- No segmentation masks were found.
- No slice ordering metadata was found.

The model therefore uses a reproducible stratified image-level 70/15/15 split (seed 42). This is a limitation because it cannot guarantee patient-level separation.

## Model task

The verified labels support multiclass four-category brain MRI classification. It is not possible to infer segmentation masks or lesion boundaries from this repository.
