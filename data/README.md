# Carbon fiber data

Place the eight original workbooks in this directory (unchanged):

```
Carbon 20 mm Results.xlsx
Carbon 30 mm Results.xlsx
Carbon 40 mm Results.xlsx
Carbon 45 mm Results.xlsx
Carbon 50 mm Results.xlsx
Carbon 60 mm Results.xlsx
Carbon 65 mm Results.xlsx
Carbon 80 mm Results.xlsx
```

The loader uses the fifth Excel row as the header (`header=4`), selects
specimens matching `T\d+_S\d+`, and converts `Max stress [MPa]` to GPa.
The original Excel files were not among the supplied code attachments, so
no raw measurements are bundled here. Do not substitute simulated data
for the report experiments.
