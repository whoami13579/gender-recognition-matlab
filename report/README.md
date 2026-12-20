# Final written report (LaTeX)

[Project home](../README.md)

This directory holds the Traditional Chinese LaTeX source for the final written report. The course requires the report to follow the National Chung Cheng University (CCU) thesis format (「書面報告應依照國立中正大學學位論文格式撰寫」). The report is complete: every number, table and chart comes from experiment runs at commit `e77193c` (2026-12-20). The main run produced the cross-validation, final-model and retrospective results; the supplementary PCA-dimension and loss-function experiments in [`experiments/`](experiments/README.md) reuse its folds. The official course test set was not available, so its section states that status.

本目錄為期末書面報告的 LaTeX 原始檔，依國立中正大學學位論文格式規範調整為課程報告格式，已填入 2026-12-20 以程式版本 `e77193c` 完成的實驗結果。報告分為兩個版本：

| 版本 | 檔案 | 內容 |
|---|---|---|
| 公開版 | [`final-report-public.pdf`](final-report-public.pdf)（納入版本控制） | 不含組別、組員姓名與學號 |
| 繳交版 | `build/main.pdf`（Git 忽略，只留在本機） | 讀取 `config/metadata.local.tex` 的組別、姓名與學號 |

快速開始：將 `config/metadata.local.example.tex` 複製為 `config/metadata.local.tex` 並填入姓名與學號，再於 `report/` 執行 `.\build.ps1`（Windows，使用 Docker，不需安裝 TeX）或 `latexmk main.tex`（已安裝 TeX）。

## Build

The report compiles with XeLaTeX and biber through latexmk. From this directory:

```sh
latexmk main.tex          # submission edition: build/main.pdf
latexmk main-public.tex   # public edition: build/main-public.pdf
latexmk -C                # removes build/ output
```

`latexmkrc` selects XeLaTeX (`$pdf_mode = 5`), biber, and the `build/` output directory. Builds stop on the first LaTeX error. `main-public.tex` defines `\ReportPublic` and inputs `main.tex`, which then skips `config/metadata.local.tex`. The public edition therefore never contains the personal details, even when the local file exists.

### Windows with Docker (no TeX installation)

From `report/` in PowerShell, with Docker Desktop running:

```powershell
.\build.ps1           # both editions
.\build.ps1 -Public   # public edition only
```

On first use the script builds the `ccu-report-tex:local` image from `tools/Dockerfile` (Debian 13, TeX Live 2025). It mounts the Windows regulation fonts read-only and copies the public edition to `final-report-public.pdf`.

### Windows with a local TeX installation

1. Install [TeX Live](https://tug.org/texlive/) (recommended: it includes latexmk, biber and Perl) or MiKTeX. MiKTeX installs missing packages on demand, and its latexmk needs a Perl interpreter such as Strawberry Perl.
2. Windows ships the regulation fonts: 標楷體 (DFKai-SB, `kaiu.ttf`) and Times New Roman.
3. In PowerShell from the repository root, run `cd report; latexmk main.tex`.

### Linux and WSL

Tested on Debian 13 with TeX Live 2025 and biber 2.20. Recent Ubuntu releases provide the same packages:

```sh
sudo apt install texlive-xetex texlive-lang-chinese texlive-lang-cjk \
  texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended \
  texlive-bibtex-extra biber latexmk \
  fonts-arphic-ukai fonts-noto-cjk fonts-texgyre
cd report && latexmk
```

Without the Windows fonts, the build falls back to AR PL UKai TW (楷書) and TeX Gyre Termes (a Times clone). Under WSL you can use the installed Windows fonts instead. Add a `<dir>/mnt/c/Windows/Fonts</dir>` entry inside the `<fontconfig>` element of `~/.config/fontconfig/fonts.conf`, then run `fc-cache -f`. Check the license before copying fonts to another machine.

### Fonts

`ccureport.sty` picks the first installed font from each list and writes the choice to `build/main.log` as `ccureport: CJK font = …` and `ccureport: Latin font = …`.

| Role | Search order |
|---|---|
| Chinese | `\ReportCJKFont` if defined, DFKai-SB (標楷體), TW-Kai (全字庫正楷體), AR PL UKai TW, Noto Serif CJK TC |
| Latin | `\ReportLatinFont` if defined, Times New Roman, TeX Gyre Termes, then Latin Modern with a warning |

To force a font, uncomment the matching `\newcommand` line in `main.tex`. Bold and slanted Chinese text uses xeCJK's synthetic styles because 標楷體 has only one weight. Mathematics uses the Computer Modern fonts.

## Layout

```text
report/
  main.tex                 document order and mode switch (submission edition)
  main-public.tex          public edition wrapper (\ReportPublic)
  final-report-public.pdf  built public edition
  build.ps1                Docker build of both editions on Windows
  tools/Dockerfile         TeX environment for build.ps1
  ccureport.sty            CCU layout, fonts, helpers
  latexmkrc                XeLaTeX + biber, output in build/
  config/metadata.tex      public cover fields
  config/metadata.local.example.tex   template for the git-ignored personal details
  frontmatter/             cover, abstracts, optional acknowledgements
  chapters/                chapters 1–5
  appendices/              A reproduction steps, B LDA code, C MLP update-rule derivation
  code/fitLDA.m            copy of src/features/lda/fitLDA.m listed in appendix B
  experiments/             supplementary PCA-dimension and loss-function scripts with aggregate results (§4.6–4.7)
  figures/                 TikZ flowchart and figures exported from MATLAB
  tables/                  table sources
  references.bib           bibliography (biblatex)
```

## Writing workflow

- **Modes.** `\usepackage[submission]{ccureport}` (now the default in `main.tex`) hides the notes and stops the build at any remaining `\Placeholder`. It also turns an abstract longer than one page into an error. Switch to `[review]` while editing to see the blue 撰寫提示 notes and red 【待填：…】 placeholders, which are logged as warnings.
- **Personal details.** Keep names, student IDs and the team number out of the public repository. Copy `config/metadata.local.example.tex` to `config/metadata.local.tex`, which is git-ignored, and replace each `\FillBlank` with one `\Member{姓名}{學號}` line per team member. Fill `\RolePCABayes`, `\RoleLDABayes`, `\RolePCAMLP` and `\RoleLDAMLP` with the names for the team-role table (Section 1.3); the public edition shows （公開版不列出） instead. A `\FillBlank` left in place prints an empty line for handwriting. Only the submission edition (`main.tex`) loads the local file.
- **Results.** Take every number, chart and table from verified experiment artifacts. Name the run that each one comes from. Never present retrospective validation or general evaluation as the official independent test. That test uses the reserved course holdout of 50 images per class. If it has not been run, state its status instead of reporting results.
- **Figures.** Export charts from MATLAB with `run_demo` option **13**, then copy the PDFs to `figures/`. `\FigureOrPlaceholder{file.pdf}{description}` includes `figures/file.pdf` when it exists and draws a labelled placeholder otherwise. Do not add face images, private metadata or restricted course files.
- **Citations.** Add sources to `references.bib` and cite them with `\parencite{key}` or `\textcite{key}`. biblatex-apa formats the references in APA 7 style. Add only sources the team has consulted, and check each DOI.
- **Cross-references.** Label with the `chap:`, `sec:`, `fig:`, `tab:`, `eq:` and `app:` prefixes. Write `第\ref{chap:methodology}章`, `圖\ref{fig:pipeline}`, `表\ref{tab:cv-results}` and `式\eqref{eq:pca-projection}` without `~`. xeCJK spaces Chinese and Latin text automatically.
- **Code listings.** Docker builds mount only `report/`, so appendix B lists `code/fitLDA.m`, a copy of `src/features/lda/fitLDA.m` at commit `e77193c`. If the source file changes, copy it again and update the `linerange` values in `appendices/b_lda_code.tex`.
- **Sources under figures and tables.** Put `\FigureSource{…}` directly below any figure or table adapted from the literature.

## CCU format requirements

The regulation exists in Chinese (國立中正大學學位論文格式規範, 90 年 01 月修訂) and in an English translation. The two differ in places. This scaffold follows the Chinese text and records each difference below. [Regulation PDF](https://colmgt.ccu.edu.tw/var/file/22/1022/img/1115/16.IMF-ThesisRegulation.pdf)

| Requirement | Source | Implementation |
|---|---|---|
| A4 paper, 210 mm × 297 mm | 二.7 | `geometry` with `a4paper`. Verified PDF page size 595.28 × 841.89 pt. |
| Margins: top 2.5 cm, bottom 2.5 cm, left 3 cm, right 2 cm | 二.8 | Default `zhmargins`. The English translation gives 3 cm on both sides; select it with the `enmargins` option. Measured text block: left 3.00 cm, right 2.00 cm. |
| Page number at the bottom centre, 1.5 cm above the bottom edge | 二.8 | `plain` page style with `footskip = 1cm`, so the page-number baseline sits 1.5 cm above the edge. The number is centred under the text block, so with unequal margins it sits 0.5 cm right of the page centre. There are no running heads. |
| Pages before the text use i, ii, iii…; the text through the appendix uses 1, 2, 3… | 二.10 | `\frontmatter` and `\mainmatter`. References and appendices keep Arabic numbering. The cover has no page number. |
| Order: abstracts (Chinese, English), acknowledgements, contents, list of tables, list of figures, text, references, appendix | 一 | Implemented in `main.tex`. Acknowledgements are optional. The English translation puts acknowledgements first and figures before tables. |
| Cover: university (Chinese and English), department, degree, title (Chinese and English), author, advisor, year and month | 二.2; EN 2.1 | `frontmatter/cover.tex` with fields in `config/metadata.tex`. The course name and report type replace the degree, and the course instructor replaces the advisor. The team number, names and student IDs come from the git-ignored local file and appear only in the submission edition. |
| Abstract: purpose, method, procedure and conclusion; 500–1000 characters, one page each; 5–7 keywords | 二.6; EN 6, 7 | Writing notes and keyword lines. Each abstract is checked for a one-page limit: a warning in review mode and an error in submission mode. |
| Chinese 標楷體 or 細明體 at 12 pt with 1.5 line spacing; English Times New Roman at 12 pt with double spacing | EN 11.2 | 12 pt with DFKai-SB and Times New Roman, or the fallbacks above. Body `\baselineskip` = 21.75 pt (1.5 × the 14.5 pt LaTeX single spacing for 12 pt). The English abstract is double spaced. Floats and footnotes stay single spaced. |
| Black text, no alterations | EN 11.3 | `hyperref` with `hidelinks`. Coloured notes and placeholders appear only in review mode. |
| Horizontal, left-to-right Chinese text; original foreign terms in parentheses | 二.9 | Writing convention, for example 主成分分析（principal component analysis, PCA）. |
| Source given directly below each figure or table taken from the literature | EN 13 | `\FigureSource{…}`, shown under table 3.1. |
| References in one consistent style, such as APA | EN 14 | biblatex-apa (APA 7) through biber, titled 參考文獻 and listed in the contents. |
| Contents list chapters, sections, references and appendices | EN 8 | ctex chapter numbering (第一章, 1.1) and appendices (附錄 A). The abstracts and both lists also appear in the contents. |
| Double-sided printing; single-sided allowed up to 80 pages | EN 11.4 | `oneside, openany`: each chapter starts on a new page with no blank pages inserted. |

Not applicable to a course report, so omitted: the spine (書背), the oral defence verification letter (口試委員會審定書), the authorization letter (授權書), the back cover, the cover paper weight and colour, binding, and the National Central Library abstract upload. Add any of them if the instructor requires it.

### To confirm with the instructor

- Which margin variant applies (the Chinese right margin of 2 cm or the English 3 cm).
- Whether APA is acceptable or another citation style is required.
- Whether a title page, acknowledgements or a printed copy is required.
- Whether the free fallback fonts are acceptable when 標楷體 or Times New Roman is unavailable.
- Chapter structure. The course handout asks for introduction, methods, results and conclusion. This scaffold splits methods into chapter 2 (theory) and chapter 3 (methodology), as the issue requested.

## Checks before submitting

1. Build with `[submission]`. `latexmk` must exit with status 0.
2. Search `build/main.log` for `undefined`, `Missing character` and `exceeds one page`. None should appear.
3. Run `pdffonts build/main.pdf`. Every font should show `emb yes`.
4. Inspect the PDF for clipping, overfull lines and correct cover details.
