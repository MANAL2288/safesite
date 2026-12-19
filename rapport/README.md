# Rapport LaTeX SafeSite

Compiler : `latexmk -pdf main.tex` (ou Overleaf : importer le zip).

- `main.tex` assemble les sections ; ne l'éditer que pour ajouter une section.
- `sections/` : un fichier par section. Le premier commentaire indique le responsable.
- `preamble.tex` : paquets et macros communs (`\best{}` met en gras la meilleure valeur, `\todo{}` marque ce qui reste à faire).
- `figures/` : mettre ses figures ici (PDF de préférence) ; `\includegraphics{nom}` suffit.
- Chercher `À FAIRE` dans le PDF ou `grep -r todo sections/` pour voir ce qui manque.
- Budget : 10 pages au plus au total.

Règles : chacun édite seulement ses fichiers ; une phrase par ligne facilite les fusions Git.
