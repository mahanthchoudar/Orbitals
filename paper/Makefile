# Build the Orbitals paper. TinyTeX is installed per-user on macOS;
# override TINYTEX if your LaTeX lives elsewhere.
TINYTEX ?= $(HOME)/Library/TinyTeX/bin/universal-darwin
LATEX   := PATH="$(TINYTEX):$$PATH" pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX  := PATH="$(TINYTEX):$$PATH" bibtex

MAIN    := main
FIGS    := $(wildcard figures/*.pdf)
DATA    := data/plot_cost.csv data/stages.csv

.PHONY: all clean figures data

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex refs.bib $(FIGS)
	$(LATEX) $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(LATEX) $(MAIN).tex
	$(LATEX) $(MAIN).tex
	@echo "built $(MAIN).pdf"

# Recompile every standalone figure from its TikZ source.
figures:
	cd figures && for f in *.tex; do \
	  PATH="$(TINYTEX):$$PATH" pdflatex -interaction=nonstopmode -halt-on-error "$$f" || exit 1; \
	done
	cd figures && rm -f *.aux *.log

# Re-run the timing campaign (writes data/*.csv and measurements.json).
data:
	python3 experiments/measure.py

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).toc $(MAIN).pdf
	cd figures && rm -f *.aux *.log
