PDF = main.pdf

.PHONY: pdf supplement all clean

# Main text (condensed, the submission) and the supplementary material are separate documents.
pdf:
	@if command -v latexmk >/dev/null 2>&1; then latexmk -pdf main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then tectonic main.tex; \
	else echo "Neither latexmk nor tectonic found" >&2; exit 1; fi

supplement:
	@if command -v latexmk >/dev/null 2>&1; then latexmk -pdf supplement.tex; \
	elif command -v tectonic >/dev/null 2>&1; then tectonic supplement.tex; \
	else echo "Neither latexmk nor tectonic found" >&2; exit 1; fi

all: pdf supplement

clean:
	-latexmk -C 2>/dev/null
	rm -f *.aux *.log *.bbl *.blg *.out *.fls *.fdb_latexmk *.synctex.gz main.pdf supplement.pdf
