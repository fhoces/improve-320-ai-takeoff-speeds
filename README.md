# Improvement of "What a compute-centric framework says about AI takeoff speeds" (Tom Davidson)

Report of 27 June 2023, in three parts with a summary page.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: the model of the report, written as
new Python code from the report and its posted inputs, with its nine scenarios and its random draws of the inputs. The main number does not come
out: the median time from AI that could do 20 percent of cognitive tasks to AI that could do all of them is 3.4 years here and 2.9 in the report.
Everything is in `improved/`. It holds none of the author's materials and no input file.

## Where to get the original materials

- **The report**: https://coefficientgiving.org/?p=14504 (summary page, with links to the three parts).
- **The results page**, with the values of the inputs, their rank correlations and the printed results: https://takeoffspeeds.com/reports.html.
  Save it as `improved/inputs/reports.html`.
- **Four public spreadsheets** that the report links. Their addresses, the file names that the code expects, and the dates and hashes of the copies
  used are in `improved/inputs/SOURCES.tsv`. Download each one as .xlsx. The old spreadsheet version of the model is not needed to run the code.
- **The program used for the report**: the report says to ask Epoch for it. This work was done without it (section 2 of the report here).

No licence is stated for the page and the spreadsheets, so no copy of them is here.

## Running

Python 3.11 with numpy 1.26.4, scipy 1.13.1 and openpyxl 3.1. From `improved/`, with the files in `inputs/`:

    python3 code/run_all.py inputs        # all results and checks, about six minutes on three cores
    python3 code/diagnostics.py inputs    # two diagnostics written after the result was known, about two minutes

The results go to `out/`. The rules, written before the code, are in `log/frozen.txt`.
