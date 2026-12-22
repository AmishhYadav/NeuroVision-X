PDF = main.pdf

.PHONY: pdf supplement extended all clean

# main.tex + supplement.tex are the submission (JBHI: at most 14 pages together); extended.tex is the
# full-length report archived with the code.
pdf:
	@if command -v latexmk >/dev/null 2>&1; then latexmk -pdf main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then tectonic main.tex; \
	else echo "Neither latexmk nor tectonic found" >&2; exit 1; fi

supplement:
	@if command -v latexmk >/dev/null 2>&1; then latexmk -pdf supplement.tex; \
	elif command -v tectonic >/dev/null 2>&1; then tectonic supplement.tex; \
	else echo "Neither latexmk nor tectonic found" >&2; exit 1; fi

extended:
	@if command -v latexmk >/dev/null 2>&1; then latexmk -pdf extended.tex; \
	elif command -v tectonic >/dev/null 2>&1; then tectonic extended.tex; \
	else echo "Neither latexmk nor tectonic found" >&2; exit 1; fi

all: pdf supplement extended

clean:
	-latexmk -C 2>/dev/null
	rm -f *.aux *.log *.bbl *.blg *.out *.fls *.fdb_latexmk *.synctex.gz main.pdf supplement.pdf extended.pdf
