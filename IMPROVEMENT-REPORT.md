# Improvement report: years from partly to fully capable AI in a compute-centric model

| | |
|---|---|
| Study | What a compute-centric framework says about AI takeoff speeds |
| Author | Tom Davidson, 2023 |
| Version used | Report of 27 June 2023, summary page and Parts 1 to 3, https://coefficientgiving.org/?p=14504 , with the results page https://takeoffspeeds.com/reports.html |
| Census score before | 4 of 7: code not published. The report posts its input sheets and an old spreadsheet version of the model, and says to ask Epoch for the code of the Monte Carlo runs |
| Census score after | 5 of 7: code written by the census project runs from the posted inputs, and the main number does not come out; mark "our code" |
| Date | 25 December 2026 |
| Done by | Claude Opus 5.6 (search, code, checks, report, and a second check by a separate agent), under the census project's improvement protocol |
| Cost | 5.83 dollars at API list prices: 3.38 for the searches, the code and its checks and 2.45 for the second check and this repository |

## 1. Summary
The report gives a median of 2.9 years from AI that could readily do 20 percent of cognitive tasks to AI that could do all of them. This work writes the model from the report, with no code of the author or of Epoch. The model gives the years of the nine printed scenarios
closely, but the median over 50,000 random draws of the inputs is 3.4 years and not 2.9.

## 2. What the author published
- The report, with the equations in words, links to its input sheets, and an old spreadsheet version of the model.
- The site takeoffspeeds.com, with the model as a web page. Its results page prints the values of all inputs, their rank correlations, nine scenarios and the results of the Monte Carlo runs.
- Epoch, which programmed the model for the author, has a public repository, https://github.com/epoch-research/ftm. The census does not count it as the author's material, since the report does not name it. It was not opened for this work, so that the
  code here is an independent version. Notes of an earlier reading, which quote a few lines of it, had been seen (see `log/frozen.txt`).

## 3. What was improved
- **The model** (`code/model.py`). It covers 100 cognitive tasks, the growth of spending on computing, of hardware and of software, and the automation of goods production and of research, in steps of 0.1 years from 2022 to 2100.
- **The random draws of the inputs** (`code/sample.py`), with the printed ranges, rank correlations and distribution of requirements, and with the rule that draws again when too much would be automated in 2022.
- **The reading of the inputs** (`code/load.py`). No value of the report is typed in the code.
- **Checks** (`code/run_all.py`), and two diagnostics of the second check, written after the result was seen (`code/diagnostics.py`).

## 4. How it was checked
The target, the match rule and the choices were written down before any code existed (`log/frozen.txt`). One reading of the rule for drawing again was changed before any number of years
from the draws was seen. The report prints what the rule does to the median gap in training requirements (3.3 or about 3.5 orders of magnitude, in place of 4). The first reading gave 3.74. Of two others that were tried, 3.59 and 3.42, the one with 3.42 was taken,
which also uses the trade-off that the report ties to the rule. Both readings are reported, and both miss.

| Check | Ours | Report | Result |
|---|---|---|---|
| Median years from 20 to 100 percent of tasks (main) | 3.4 | 2.9 | falls short |
| The same, with the first reading of the rule for drawing again | 3.6 | 2.9 | falls short |
| The same, with the second (earlier) distribution of requirements | 2.5 | 1.7 | falls short |
| Year of 100 percent, median | 2042.6 | 2043.3 | 0.7 years earlier |
| Years from 20 to 100 percent, quantiles 0.8, 0.9 and 0.99 | 7.9, 12.4, 28.2 | 7.6, 12.5, 28.0 | near |
| Years from 20 to 100 percent, quantiles 0.1 and 0.2 | 1.0, 1.5 | 0.8, 1.2 | ours are longer |
| Nine scenarios, years from 20 to 100 percent, within 4 percent or one step | 7 of 9 | 9 | 2 fall short |
| Best-guess scenario | 5.3 years, 100 percent in 2044.2 | 5.0 years, 2044.2 | duration falls short |

The simulation error of our median is 0.05, and that of a median of 10,000 runs, the number in the report, is about 0.1. So the gap of 0.5 is not chance.

Four wrong versions were run. Three move our median clearly: no draws of the gap in requirements (3.8), no trade-off between the computing power for training and for use (3.9), and AI that does no work in the model (10.1). The fourth, rank correlations read in
raw values, gives 3.3, which is within two simulation errors of ours for one batch, so this test does not tell the two readings apart.

**Second check.** A separate agent wrote the model a second time from the same frozen text, before it opened this code. Its median is 3.5 with an error of 0.06 (10,000 draws), its second Monte Carlo run gives 2.5, and its best-guess scenario takes 5.3 years and ends in
2044.2. So the gap to the report does not come from a slip in one program. The main numbers did not change in the check.

Two diagnostics were added after the result was known (`out/diagnostics.txt`). They change nothing in the main result.

- **The trade-off alone.** Part 2 (p. 49 and 50) prints the year of 100 percent for three strengths of the trade-off, with and without a cap, for two requirements. Our model gives the same year in 11 of 12 cases. The other one is 2042 against 2044.
- **The draws.** The results page prints quantiles of the sampled inputs. Ours are near for the inputs that are plain numbers. They are not near for some inputs that are fractions or ratios, above all the gap in runtime requirements (median 2.4 against 1.07) and the cap on the trade-off
  (20 percent quantile 4.1 against 1.0). The text says that all inputs are
  drawn log-uniform. The parameter sheet marks these two and some others as fractions. Draws on the log-odds scale for the marked inputs come close to the printed quantiles (median 1.07, 20 percent quantile 1.0). With them the median is 3.4 in place of 3.5 in the same
  batch, and 2.3 in place of 2.5 in the second Monte Carlo run. So this does not close the gap.

## 5. What it does not do
- It does not give the printed median, and it does not find the reason. The random draws, the trade-off and the scenarios without it were each compared with printed numbers, and none of them explains the gap. The long half of the distribution is near, and the short half is not.
- It does not show an error of the author. The program behind the printed numbers may hold details that the report does not describe.
- It does not judge the inputs, which are the author's own estimates.

## 6. Choices the report does not state
The full list is in `out/choices.tsv`, with the effect of each on the median. Those that matter:

- **The rule for drawing again.** The summary page says how much may be automated in 2022, and not how that is computed. We use training requirements with the full trade-off (3.4). With training and use together it is 3.6.
- **The direction of the rank correlations.** The page prints them without a direction. We read them from conservative to aggressive, which is the only direction that agrees with the text of Part 2.
- **The scale of the draws.** The text says log-uniform, and we follow it. The printed quantiles of the sampled inputs point to another scale for some inputs (section 4).
- **The joint draw.** The report does not say how it turns rank correlations into draws. We use a normal copula.

## 7. How to get the data
All inputs are public. The addresses, dates and hashes are in `inputs/SOURCES.tsv`: the results page and four spreadsheets that the report links. The spreadsheets may ask a script for a sign-in and open in a browser. No licence is stated, so none is copied here.

## 8. How to run it
Python 3.11 with numpy 1.26.4, scipy 1.13.1 and openpyxl 3.1. From the folder `improved/`, with the files in `inputs/`:

    python3 code/run_all.py inputs

It takes about six minutes on three processor cores. The diagnostics are a second command, `python3 code/diagnostics.py inputs`, of about two minutes.

## 9. Files
There is no folder with files of the author.

- `code/run_all.py`: all runs and checks. It uses `model.py`, `sample.py`, `load.py` and `choices.tsv`.
- `code/diagnostics.py`: the two diagnostics of the second check.
- `inputs/SOURCES.tsv`: the inputs and where they come from.
- `log/frozen.txt`: the target, the match rule and the choices, with dated additions.
- `out/`: `checks.txt`, `choices.tsv`, `scenarios.tsv` (nine scenarios) and `quantiles.tsv` (the distribution), beside the printed values, and `diagnostics.txt`.
