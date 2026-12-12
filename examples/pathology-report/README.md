# One TCGA-LGG report and its generated summary

Compare the [source PDF](source-report.pdf) with [one generated summary](summary.md).
The report and the slide were matched by the TCGA participant barcode. The
summary is the first stored variant (`_0`) from the training input CSV, with
surrounding whitespace trimmed. It has not been rewritten for this example.

| Finding | Source report | Generated summary |
| --- | --- | --- |
| Diagnosis | Anaplastic astrocytoma, grade III | Same diagnosis and grade |
| Cellularity | Markedly hypercellular | Hypercellular, without the degree |
| Mitotic count | 11 mitoses in 10 high-power fields | Same count and denominator |
| Microvascular proliferation and necrosis | Neither seen | Both negative findings retained |
| Oligodendroglial differentiation | No definite differentiation seen | The qualifier “definite” is retained |

This comparison covers one report and one variant. The five [prompt templates](prompts.json)
are listed in the order supplied to the summarization pipeline. The model
samples one of the five stored variants
when loading a slide.

The source is an [open-access TCGA-LGG pathology report from the NCI Genomic Data Commons](https://portal.gdc.cancer.gov/files/1e263952-6a34-4615-ba55-c89545699335).
The included copy preserves the page as displayed and removes document metadata.
The [original GDC download](https://api.gdc.cancer.gov/data/1e263952-6a34-4615-ba55-c89545699335)
has MD5 `10fdc21e33fea861e1c4eca9d387dffe`.

Data provided by The Cancer Genome Atlas (TCGA) Research Network.
