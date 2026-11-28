RAPPORT LDAPKG 0.2.0 — SOURCE LATEX
Version du rapport : 28 novembre 2026

CONTENU
report.tex : source principale en français.
results/*.tex : tableaux numériques intégrés par \input.
figures/axes_data2.pdf : figure vectorielle intégrée au rapport.
Les autres CSV, figures et sessionInfo.txt permettent de consulter les calculs.
compute_results.R : script de reproduction à exécuter dans le projet ldapkg.

COMPILER LE RAPPORT
Décompresser toute l'archive dans un même dossier en conservant results/ et
figures/. Ouvrir report.tex dans un éditeur LaTeX (par exemple TeXstudio)
ou déposer l'ensemble du dossier dans un projet Overleaf.
Choisir pdfLaTeX comme compilateur. Exécuter deux fois la compilation.

Commandes depuis le dossier contenant report.tex :
  pdflatex -interaction=nonstopmode -halt-on-error report.tex
  pdflatex -interaction=nonstopmode -halt-on-error report.tex

Le PDF final contient 13 pages : 12 pages de présentation, couverture et
sommaire compris, puis 1 page de bibliographie. Aucun calcul R n'est nécessaire
pour compiler les sources fournies : les tableaux et figures sont déjà inclus.

RECALCULER LES RESULTATS (FACULTATIF POUR LA COMPILATION)
Conserver ce dossier sous le nom report/ à la racine des sources de ldapkg.
Depuis le projet ouvert dans RStudio, avec R6 et pkgload installés :
  source("report/compute_results.R")

Le script charge les sources locales par pkgload::load_all et recrée les tables,
CSV, figures et informations de session. Il ne modifie pas les fonctions du
package. Les graines sont fixées ; les temps dépendent de la machine et de sa
charge. Après recalcul, compiler de nouveau report.tex deux fois.
LDAPKG_R_LIBRARY peut indiquer une bibliothèque R supplémentaire si nécessaire.

L'ancienne version du rapport est conservée séparément dans report_initial.tex
et report_initial.pdf, dans le projet original ; elle n'est pas incluse dans
cette archive. Les sources du package et son archive 0.2.0 sont inchangées.
