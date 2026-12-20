# TeX environment for building the report on a machine without TeX.
# Used by report/build.ps1; the image is tagged ccu-report-tex:local.
FROM debian:trixie-slim
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    texlive-xetex texlive-lang-chinese texlive-lang-cjk texlive-latex-recommended \
    texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra biber latexmk \
    fonts-texgyre fonts-noto-cjk fonts-arphic-ukai fontconfig poppler-utils \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
