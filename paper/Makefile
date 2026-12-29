.PHONY: all clean

all: litorch_paper.pdf

litorch_paper.pdf: litorch_paper.tex
	pdflatex -interaction=nonstopmode -halt-on-error litorch_paper.tex
	pdflatex -interaction=nonstopmode -halt-on-error litorch_paper.tex

clean:
	rm -f litorch_paper.aux litorch_paper.log litorch_paper.out litorch_paper.toc litorch_paper.pdf
