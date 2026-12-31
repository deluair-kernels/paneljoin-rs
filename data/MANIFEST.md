# FF49 daily industry returns

The input is the public [Kenneth R. French Data Library, 49 Industry Portfolios, daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html) extract staged at `/tmp/sota-data/ff49_daily_2000_2026.csv`. This snapshot covers 2000-01-03 through 2026-10-30 inclusive. Returns are already in decimal units. The staging file does not identify a download date or weighting variant. The checksum identifies this vintage independently of upstream revisions.

| Representation | Data rows | Columns | SHA-256 |
|---|---:|---:|---|
| Staged wide CSV | 6,748 | 50 | b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951 |
| [ff49.csv.gz](ff49.csv.gz) | 330,652 | 5 | c91dc1f74a742e4f33ef3b409e4a9694fb2d6c495b24ccbc0150487be26cd241 |
| Decompressed CSV | 330,652 | 5 | 507fdf36e24209dab6a9d4fdb0e4dc2f053f3bd8f9a2be4e75414a6e2ff393f7 |

Run `python3 scripts/extract.py [source.csv]` at the repository root. The script checks the source digest and writes each original return token once, in industry then date order. Compare the decompressed digest across gzip versions. Fields are one-based industry index, original YYYYMMDD date, signed calendar day since 1970-01-01, year and return. No missing cells or imputed days.

Industry indices 1 through 49 follow the original header order.

Agric, Food, Soda, Beer, Smoke, Toys, Fun, Books, Hshld, Clths, Hlth, MedEq, Drugs, Chems, Rubbr, Txtls, BldMt, Cnstr, Steel, FabPr, Mach, ElcEq, Autos, Aero, Ships, Guns, Gold, Mines, Coal, Oil, Util, Telcm, PerSv, BusSv, Hardw, Softw, Chips, LabEq, Paper, Boxes, Trans, Whlsl, Rtail, Meals, Banks, Insur, RlEst, Fin, Other
