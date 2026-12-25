# Source checklist

Use this before adding any source.

## Required questions

1. Is the image actually from the claimed source?
2. Does the source page expose creator, licence, and date?
3. Is the licence compatible with research use and redistribution?
4. Does the source allow automated collection?
5. Can we cite the source in a paper?
6. Is the image URL stable, or does it need a dedicated API?
7. Is the source regionally and culturally identifiable?
8. Does it contain more than decorative generic patterns?

## Recommended sources

- Wikimedia Commons categories for Kolam/Rangoli/Pookalam/Muggu.
- Openverse search for openly licensed images.
- Europeana for museum and heritage imagery.
- Kaggle datasets with a clear dataset-level licence.
- Hugging Face datasets with a clear dataset card.
- Institutional archives that expose stable metadata.

## Avoid by default

- Pinterest boards.
- Instagram profiles.
- Facebook pages.
- Personal artist pages without explicit reuse permission.
- Search engine image results.
- Any source whose images cannot be traced to a stable page.

## Metadata minimum

Each collected image must have:

- `source`
- `source_type`
- `original_url`
- `source_page`
- `licence`
- `attribution`
- `artist`
- `title`
- `region`
- `art_form`
- `download_date`
- `sha256`
- `file_path`
- `width`
- `height`
- `format`
- `bytes`

If a field is genuinely unknown, write `"unknown"` rather than inventing a value.
