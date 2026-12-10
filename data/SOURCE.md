# Data source (raw files stay out of git)

- **Dataset:** UCI Machine Learning Repository, record 350, "Default of Credit Card Clients". Approved by Divit 2026-12-11
  (ChatGPT's shortlist pick, `docs/dataset_shortlist.md`).
- **Record page:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (read 2026-12-11: licence, citation,
  30,000 instances, 23 features, creator I-Cheng Yeh).
- **Download:** https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip, 2026-12-11, no sign-in.
  - `data/raw/uci350.zip`: 5,539,494 bytes, SHA-256 `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602`
  - unpacked to `data/raw/uci350/default of credit card clients.xls` (one file, 5,539,328 bytes, archive dated 2023-05-22),
    SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`
- **Citation:** Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the record page; see `data/LICENSE_source.txt`.
- **Changes we make:** columns renamed, the two-row header flattened, undocumented codes kept as their own categories,
  ID dropped from features, protected attributes used only for the fairness audit. Only aggregates are published.
- **Not yet checked:** row and label counts against the shortlist (Phase 2 reconciliation, once the venv has `xlrd`).
